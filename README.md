# Denoise

**English** · [Čeština](README.cs.md)

Local AI photo denoising for Linux (and, experimentally, Windows) with an NVIDIA GPU. Drop in photos or whole folders, the app runs them through a model and saves the results next to the originals in their own folder. Nothing is sent to the internet.

The interface is in English, French, Czech, Russian and Ukrainian. The app asks for the language on first start; you can change it later in the settings.

![Main window: before/after comparison on top, photo queue below](docs/screenshot-main.png)

<sub>Screenshots: a synthetic test chart with simulated noise (ISO 12800); regenerate them with `tools/screenshots.py`.</sub>

## Features

- **JPG, PNG, TIFF and RAW** (ARW, DNG, NEF, CR2, CR3). JPG stays JPG with its EXIF and colour profile; RAW and TIFF are saved as 16-bit TIFF.
- **Batches of hundreds of photos**: whole folders including subfolders, a queue with a time estimate, stop at any time. Originals are never overwritten (`photo_denoise.jpg`, `photo_denoise_2.jpg`, …). Folders keep their structure: `Trip/day1/photo.jpg` → `output/Trip_denoise/day1_denoise/photo_denoise.jpg`.
- **Before/after comparison** with a slider, and a full-screen viewer that zooms down to single pixels.
- **Denoise strength** 0–100 %: below 100 % some of the original grain comes back so the photo does not look plastic.
- **Three modes**: *Fast* (SCUNet), *Balanced* (SCUNet and Nagi averaged, measured best) and *Best quality* (also averages 4 flipped copies of the photo). Without the Nagi weights you get Fast and Best quality.
- **Model picker** with a note on what each model is good at. Add more models by dropping a file into `models/`.
- **Precision and tile size** with a time and GPU-memory estimate right in the app. When memory runs out, the app shrinks the tile by itself.
- Light and dark mode, native window (GTK4 + WebKitGTK) launched from the desktop.

| | |
|---|---|
| ![Full-screen comparison with zoom](docs/screenshot-viewer.png) | ![Dark mode and settings](docs/screenshot-dark.png) |

## Speed

One 24 MP photo (Sony a6400 size), RTX 3080 10 GB, a batch through the app including loading and saving. JPG with 2048 px tiles, RAW/TIFF with 1024 px:

| Mode | JPG (fp16) | RAW/TIFF (fp32) | 400 JPG photos |
|---|---|---|---|
| Fast (SCUNet) | 3.8 s | ~9 s | ~25 min |
| Balanced (SCUNet + Nagi) | 5.6 s | ~19 s | ~38 min |
| Best quality | ~19 s | ~75 s | ~2 h |

RAW also needs developing (rawpy), which is not in the table. What made it fast:
- `torch.compile` (SCUNet 5.9 → 3.6 s, Nagi on the GPU 7.5 → 2 s).
- All tiles have the same size, so the compiled model only ever sees one shape.
- Two photos are processed at once: one is loaded and saved while the GPU works on the other.

A GPU with 6 GB of memory handles smaller tiles (768–1024 px), only a little slower. If memory runs out, the app shrinks the tile by itself.

## Quality

PSNR in dB, higher = closer to the clean photo. Measured with `tools/kvalita.py` through the same code path as the app:

| | PolyU (100 crops) | Nam (25 crops) | a6400, ISO 16000 |
|---|---|---|---|
| no denoising | 35.97 | 37.06 | 27.71 |
| SCUNet | 38.03 | 42.50 | 32.50 |
| Nagi | 39.81 | 40.20 | 30.33 |
| **SCUNet + Nagi (70/30)** | **39.19** | **43.19** | **32.99** |

- **PolyU** and **Nam** are noisy/clean photo pairs from real cameras. Nagi was trained on PolyU, which is why it scores best there.
- **a6400 ISO 16000** is two shots from a tripod. There is no clean photo; the error is estimated from the difference of the two noises (Noise2Noise).
- Averaging two different models cancels part of each one's errors. A third model (Restormer, MIRNet v2, NAFNet, SCUNet GAN) added no more than 0.05 dB.
- On their own these scored below SCUNet: Restormer, MIRNet v2, NAFNet (trained on phone noise, SIDD) and RealPLKSR DeNoise.
- Averaging flipped copies (Best quality mode) adds only ~0.05 dB. fp32 over fp16 adds nothing measurable.

## Installation

You need:

- Linux, an NVIDIA GPU with its driver (CUDA), at least 4 GB VRAM
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (downloads Python and the libraries itself; the first run takes a few minutes)
- for the native window: GTK4 + WebKitGTK 6 and PyGObject. Without them the app opens in your browser.
  - Arch / CachyOS: `sudo pacman -S webkitgtk-6.0 python-gobject zenity`
  - Fedora: `sudo dnf install webkitgtk6.0 python3-gobject zenity`
  - Ubuntu 24.04+: `sudo apt install gir1.2-webkit-6.0 python3-gi zenity`

```bash
git clone https://github.com/<user>/denoise.git
cd denoise
./install.sh
```

`install.sh` downloads the SCUNet model (72 MB) into `models/` and adds Denoise to the application menu and the desktop.

### Windows (experimental, not tested yet)

You need Windows 10/11, an NVIDIA GPU with a current driver (CUDA 13), [Git](https://git-scm.com/download/win) and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/<user>/denoise.git
cd denoise
powershell -ExecutionPolicy Bypass -File install.ps1
```

`install.ps1` downloads the model and puts a Denoise shortcut on the desktop. The shortcut runs `Denoise.bat`, which opens the app in your browser; closing its console window stops the app. On Windows torch comes from the PyTorch CUDA index and `torch.compile` uses [triton-windows](https://github.com/woct0rdho/triton-windows). If compiling fails, the app keeps working without it, about 40 % slower.

For the command line on Windows, use the same options as `Denoise.bat`, otherwise uv installs the CPU-only torch:

```powershell
uv run --python 3.12 --index https://download.pytorch.org/whl/cu132 --with "triton-windows>=3.9,<3.10" denoise.py C:\Photos\evening -o C:\Photos\evening-dn
```

## Running

- **From the menu / desktop**: the Denoise icon.
- **In a browser**: `uv run gui.py` (opens http://127.0.0.1:8765).
- **From the command line**, without a window:

```bash
uv run denoise.py ~/Pictures/evening -o ~/Pictures/evening-dn --mix 0.9
```

  Options: `--preset fast|balanced|best`, `--model models/…` (also `a.pth+b.pt` = 70/30 average), `--tta 1|2|4`, `--mix 0..1` (strength), `--prec auto|fp16|fp32`, `--tile 1536`, `--quality 95`.

The server listens on `127.0.0.1` only and accepts requests only from its own page.

## Settings

| Option | What it does |
|---|---|
| Denoise strength | Mixes the result with the original. Time does not depend on it. |
| Precision | *Automatic*: JPG in fp16 (the difference to fp32 is under 0.2 levels of 255, invisible in JPG), RAW and TIFF in fp32 because they get edited further and shadows get pushed. |
| Tile size | The photo is processed in pieces so it fits in GPU memory. Larger = faster, but more VRAM. Below the option is an estimate for your model. |
| Model | See below. |
| Language | English, Français, Čeština, Русский, Українська. |

## Models

| Model | Good for | Weights licence |
|---|---|---|
| **SCUNet** (`scunet_color_real_psnr.pth`) | Default. Reliable, faithful, invents nothing, fast. Trained on realistic noise. | Apache-2.0 ([cszn/SCUNet](https://github.com/cszn/SCUNet), file from [cszn/KAIR](https://github.com/cszn/KAIR/releases), MIT) |
| **Nagi Denoise V2-L** (optional) | Trained on real camera noise, keeps more detail in textures. Slower. | **CC BY-NC 4.0, non-commercial only** |

### Nagi Denoise (optional)

The [nagi_denoise](https://github.com/uniuyuni/nagi_denoise) library code is Apache-2.0 and the app can use it. **The model weights are not included**: they are licensed CC BY-NC 4.0 (non-commercial use only) because they were also trained on the non-commercial PolyU dataset. If you want them, download them yourself:

```bash
curl -L -o models/nagi_v2_l_ft2_final.pt \
  https://huggingface.co/uniuyuni/nagi_denoise/resolve/2a13afef7de960c4b38b3a9d70e25a7396ef3429/nagi_v2_l_ft2_final.pt
```

By downloading you accept the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms: do not use the model or its results commercially. Author: uniuyuni.

## Adding another model

1. Put the **weights file** (`.pth`, `.pt` or `.safetensors`) into `models/`. It shows up in the picker after restarting the app.
2. Any model that [spandrel](https://github.com/chaiNNer-org/spandrel#model-architecture-support) can load and that takes **a colour sRGB 0–1 photo and returns one of the same size** works: e.g. SCUNet, NAFNet, KBNet, Uformer, SwinIR (the list depends on the spandrel version). Beware of models trained only on synthetic (Gaussian) noise: they tend to do worse on camera photos.
3. Add a **note** for the model (name and description in the picker) to the `NOTES` dictionary in [`gui.py`](gui.py), and translations to `models` in `L` in [`index.html`](index.html):

   ```python
   NOTES = {
       "NAFNet-SIDD-width64.pth": ("NAFNet", "Trained on phone noise (SIDD). Fast, but less gentle on detail."),
   }
   ```

4. A **model with a different input** (linear light, a noise-level map, its own library) needs a wrapper. Use the `Nagi` class in [`denoise.py`](denoise.py) as the template:
   - `infer(x, half, tile)` gets a 1×3×H×W tensor (sRGB 0–1, on the CPU) and returns the same.
   - Optional `finish(y)` gets the result as a `numpy` H×W×3 array and runs on the CPU outside the GPU lock.

   Then hook the wrapper into `load_model()` by file name.
5. **Measure quality**: `uv run tools/kvalita.py --pairs folder/ MODEL…` (pairs `*_real`/`*_mean` or `*_noise`/`*_gt`), or `--n2n A.JPG B.JPG MODEL…` for two tripod shots. **Measure speed**: `uv run tools/compare.py results photo1.jpg photo2.jpg` runs the photos through every model in `models/` and writes the times to `results/log.txt`. `uv run tools/dlazdice.py MODEL 1536 photo.jpg ref/` measures time and VRAM for one tile size. The estimates in the settings live in the `EST` table in [`index.html`](index.html).

## Layout

| File | |
|---|---|
| `denoise.py` | Core: loading photos and RAW, tiles, models, saving. Also works on its own from the command line. |
| `gui.py` | Local server (Python standard library only). |
| `index.html` | The whole user interface including translations, no dependencies. |
| `window.py`, `denoise-app.sh` | Native window and desktop launcher. |
| `install.sh` | Model download and icon. |
| `install.ps1`, `Denoise.bat` | The same for Windows. |
| `test_denoise.py` | Self-test without a GPU: `uv run test_denoise.py`. |
| `tools/` | Measurements (speed by strength, model comparison, tiles, noise; output in Czech) and `screenshots.py`, which renders the images in `docs/`. |

## Limitations

- The first time, the model is compiled (`torch.compile`) for each tile size and precision, which takes 2–10 minutes. After that it is cached in `~/.cache/denoise/inductor` and start-up takes only ~15 s. To disable: `DENOISE_COMPILE=0`, processing is then about 40 % slower.
- NVIDIA (CUDA) only. On a CPU one photo would take minutes.
- RAW is developed simply (camera white balance, no auto brightening), so the result tends to be darker. No EXIF is written into the 16-bit TIFF.
- Windows support is new and untested; macOS is not supported (no CUDA).

## Licence

Code: [MIT](LICENSE). Model weights are not part of the repository and have their own licences (see [Models](#models)). Libraries: PyTorch (BSD), spandrel (MIT), rawpy (MIT), tifffile (BSD), Pillow (MIT-CMU), nagi_denoise (Apache-2.0).
