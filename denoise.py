# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "numpy", "tifffile", "nagi-denoise @ git+https://github.com/uniuyuni/nagi_denoise@4f958276ca2c43ba95f87b4b702069f16341f570"]
# ///
"""AI denoise: JPG/PNG -> JPG, TIFF -> 16-bit TIFF, RAW (Sony ARW, DNG...) -> 16-bit TIFF.
Usage: uv run denoise.py IN [IN ...] -o OUT_DIR [--preset fast|balanced|best] [--mix 1.0]
IN = file or folder. Existing outputs are never overwritten (_denoise_2, _denoise_3 ...)."""
import argparse, contextlib, copy, os, sys
from pathlib import Path
# compiled GPU kernels are cached here: the first compile of a tile size takes minutes, later starts ~10 s (/tmp is RAM on CachyOS)
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(Path.home() / ".cache" / "denoise" / "inductor"))
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # what Triton 3.9 does now and our timings used; silences its warning
import numpy as np, torch, rawpy, tifffile
from PIL import Image, ImageOps
from spandrel import ModelLoader

HERE = Path(__file__).parent
MODELS = HERE / "models"
DEFAULT_MODEL = "scunet_color_real_psnr.pth"
NAGI = "nagi_v2_l_ft2_final.pt"
BLEND = f"{DEFAULT_MODEL}+{NAGI}"  # 70 % SCUNet + 30 % Nagi, see Blend
RAW = {".arw", ".dng", ".nef", ".cr2", ".cr3"}
TIF = {".tif", ".tiff"}
IMG = {".jpg", ".jpeg", ".png"} | TIF
TILE = 2048  # 24 MP, RTX 3080, compiled: 6000x4000 splits into 6 windows; fp16 SCUNet 3.2 s vs 3.6 s at 1536
TILE32 = 1024  # fp32 over 1536 doesn't fit 10 GB; 1024 measured fastest there (SCUNet 8.8 s, blend 18.5 s)
COMPILE = os.environ.get("DENOISE_COMPILE", "1") != "0"

class Compiled(torch.nn.Module):
    """torch.compile for square tiles from 512 px (uniform tiling makes that every tile of a photo), eager otherwise.
    Measured on RTX 3080, 24 MP: SCUNet fp16 600 -> 295 ms per tile, Nagi bf16 7.5 -> 2.0 s per photo, same output
    within 0.6/255. First compile of a tile size 2-6 min, then cached on disk. Any compile error: eager for good."""
    def __init__(self, m, fmt=torch.contiguous_format):
        super().__init__()
        self.m, self.fmt, self.eager = m, fmt, False
        self.c = [torch.compile(m, mode="max-autotune-no-cudagraphs", dynamic=False)] if COMPILE else []  # list: not a submodule

    def forward(self, x):
        x = x.contiguous(memory_format=self.fmt)  # fixed strides, or the compiled graph recompiles per photo width
        if self.c and not self.eager and x.shape[-1] == x.shape[-2] >= 512:
            try:
                return self.c[0](x)
            except torch.cuda.OutOfMemoryError:
                raise  # run() halves the tile
            except Exception as e:  # no compiler, unsupported GPU...: keep working without it
                print(f"torch.compile unavailable, continuing without it: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                self.c = []
        return self.m(x)

def tiled(model, x, tile=TILE, pad=64, half=False):  # pad 32 left rare seam errors up to 22/255 on SCUNet; 64: max 2
    """x: 1x3xHxW float 0..1. Overlapping windows so it fits 10 GB VRAM; seams cropped away. Every window has the
    same size (edge windows shift inward, gaining context), so a compiled model sees one shape. Returns a GPU tensor."""
    _, _, h, w = x.shape
    x = x.cuda(); out = torch.empty_like(x)  # whole photo on the GPU: no per-tile copies through the CPU
    th, tw = min(tile + 2 * pad, h), min(tile + 2 * pad, w)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            ye, xe = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = min(max(y0 - pad, 0), h - th), min(max(x0 - pad, 0), w - tw)
            t = x[:, :, ya:ya + th, xa:xa + tw]
            ph, pw = -th % 16, -tw % 16  # some nets need H,W multiple of 16
            if ph or pw: t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode="replicate")
            with torch.no_grad():
                y = model(t, half)
                # fp16 can overflow on an extreme tile: redo it in fp32. The check waits for the GPU once per tile, and
                # that wait matters: without it this thread floods the CUDA queue holding the GIL, and the GUI's other
                # photo (decode, save) starves: measured 4.0 -> 11.8 s per photo.
                if half and not torch.isfinite(y).all(): y = model(t, False)
            out[:, :, y0:ye, x0:xe] = y[:, :, y0 - ya:ye - ya, x0 - xa:xe - xa].clamp(0, 1)
    return out

class Net:
    """A spandrel model kept channels_last, plus a pure fp16 copy when the architecture allows it.
    Measured on SCUNet, 24 MP, RTX 3080: fp16 8.8 s (autocast) -> 5.9 s, compiled ~3.5 s; max diff 0.12/255."""
    def __init__(self, path):
        d = ModelLoader().load_from_file(str(path))
        net = d.model.cuda().eval().to(memory_format=torch.channels_last)
        self.net16 = Compiled(copy.deepcopy(net).half(), torch.channels_last) if d.supports_half else None
        self.net = Compiled(net, torch.channels_last)

    def __call__(self, t, half=False):  # t: 1x3xHxW float32 on the GPU; fp16 result when half (tiled() casts on write)
        if half and self.net16 is not None:
            return self.net16(t.to(torch.half, memory_format=torch.channels_last))  # one copy: cast + layout
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and self.net16 is None):
            return self.net(t)

    def infer(self, x, half, tile):  # x: 1x3xHxW sRGB, CPU -> same
        return tiled(self, x, tile=tile, half=half).cpu()

class Nagi:
    """Nagi Denoise (CC BY-NC 4.0 weights: personal use only). Runs in linear light; the sRGB conversion is on the GPU.
    chroma: Nagi's own chroma cleanup, ~7 s of CPU per 24 MP: it runs in finish(), after the GPU is free for the next photo.
    In the blend it is left out: measured no better there (ISO 16000: 32.99 vs 33.01 dB), and alone it even lowers PSNR."""
    def __init__(self, path, chroma=True):
        from nagi_denoise.pipeline import denoise as nd  # only needed for this model
        self.nd, self.chroma = nd, chroma
        self.dn = nd.Denoiser.load(str(path), device="cuda")
        # the in-model HDR highlight guard: what nd.denoise() sets for any 0..1 input (ours always are) is "off"
        g = nd._resolve_highlight_guard(np.zeros((4, 4, 3), np.float32), True,
                                        nd.HIGHLIGHT_GUARD_DEFAULT_TRANSITION, nd.HIGHLIGHT_GUARD_DEFAULT_STRENGTH)
        for k in ("threshold", "transition", "strength"):
            setattr(self.dn.model, f"highlight_protect_{k}", float(g[k]))
        self.dn.model = Compiled(self.dn.model)  # Nagi's own tiler: uniform 1536 px tiles, Hann-blended seams

    def infer(self, x, half, tile):  # x: 1x3xHxW sRGB, CPU -> sRGB, or linear light if finish() still runs the chroma pass
        self.dn.model.eager = not half  # compiled fp32 Nagi measured 75 s vs ~15 s eager per 24 MP, and OOMs at 1536
        x = x[0].cuda()
        if self.chroma: x = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        return self.dn(x, input_space="linear" if self.chroma else "srgb", tile=tile, overlap=64,
                       amp_dtype=torch.bfloat16 if half else None)[None]  # bf16: measured ~10 % faster than fp16 autocast

    def finish(self, y):  # HxWx3 numpy, CPU, outside the GPU lock
        if not self.chroma: return y
        y = np.clip(self.nd.smooth_chroma(np.ascontiguousarray(y), compute_stats=False, **self.nd.CH)[0], 0, 1)
        return np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055).astype(np.float32)

class Blend:
    """70 % SCUNet + 30 % Nagi. Two different models average out each other's errors; measured (tools/kvalita.py):
    PolyU 39.2 dB vs SCUNet 38.0, Nam 43.2 vs 42.5, a6400 ISO 16000 pair 33.0 vs 32.5. Flip averaging (tta)
    adds only 0.05 dB on top, fp32 nothing. 60-80 % SCUNet all score within 0.1 dB."""
    def __init__(self, a, b, w=0.7):
        self.a, self.b, self.w = a, b, w

    def infer(self, x, half, tile):  # in place: 24 MP float copies cost ~0.1 s each, and this runs under the GPU lock
        return self.a.infer(x, half, tile).mul_(self.w).add_(self.b.infer(x, half, tile), alpha=1 - self.w)

def weights():
    """Model files in models/, the default one first."""
    return sorted((p for ext in ("pth", "pt", "safetensors") for p in MODELS.glob(f"*.{ext}")),
                  key=lambda p: (p.name != DEFAULT_MODEL, p.name))

def choices():
    """Model names on offer: the SCUNet + Nagi blend when both files are there, then every file in models/."""
    names = [p.name for p in weights()]
    return ([BLEND] if {DEFAULT_MODEL, NAGI} <= set(names) else []) + names

def presets():
    """name -> (model, tta). Nagi weights are optional (non-commercial licence): without them only SCUNet is left."""
    blend = BLEND in choices()
    return {"fast": (DEFAULT_MODEL, 1), **({"balanced": (BLEND, 1)} if blend else {}), "best": (BLEND if blend else DEFAULT_MODEL, 4)}

def load_model(path, part=False):
    """A file, or 'a+b' for a blend of two files in the same folder."""
    path = Path(path)
    if "+" in path.name:
        a, b = path.name.split("+", 1)
        return Blend(load_model(path.with_name(a), True), load_model(path.with_name(b), True))
    if path.name.startswith("nagi"):
        return Nagi(path, chroma=not part)
    return Net(path)

def _infer(model, rgb, half, tile, tta):
    """tta 1, 2 or 4: the photo as is, mirrored, upside down, both; results flipped back and averaged."""
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]
    acc = model.infer(x, half, tile)
    for f in range(1, tta):
        dims = [d for d, bit in ((3, 1), (2, 2)) if f & bit]
        acc += model.infer(x.flip(dims), half, tile).flip(dims)
    return (acc.div_(tta) if tta > 1 else acc)[0].permute(1, 2, 0).numpy()

def run(model, rgb, mix, half=True, tile=TILE, tta=1, gpu=contextlib.nullcontext()):
    """rgb: HxWx3 float32 0..1; half = 16-bit math on the GPU; tta = flipped copies averaged (1, 2, 4).
    gpu (the GUI's lock) is held only while the model runs, not for its CPU post-processing or the mix."""
    mix = min(float(mix), 1.0)
    if not mix > 0: return rgb  # nothing to blend in (also NaN), skip the GPU
    with gpu:
        while True:
            try:
                y = _infer(model, rgb, half, tile, tta); break
            except torch.cuda.OutOfMemoryError:  # big tile + fp32, or another app holds VRAM: halve and retry, don't fail the photo
                if tile <= 256: raise
                torch.cuda.empty_cache(); tile //= 2
                print(f"low VRAM, retrying with tile {tile}", file=sys.stderr, flush=True)
    y = model.finish(y) if hasattr(model, "finish") else y
    return y if mix == 1 else mix * y + (1 - mix) * rgb

def _norm(a):
    """Any numpy image -> HxWx3 float32 0..1."""
    if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        a = np.moveaxis(a, 0, -1)  # planar TIFF
    if a.ndim == 2: a = a[..., None]
    if a.shape[-1] < 3: a = a[..., :1]  # gray or gray+alpha
    a = np.broadcast_to(a, a.shape[:2] + (3,)) if a.shape[-1] == 1 else a[..., :3]
    scale = np.iinfo(a.dtype).max if np.issubdtype(a.dtype, np.integer) else 1.0
    return np.clip(a.astype(np.float32) / scale, 0, 1)

def load(f):
    """-> (rgb float32 0..1, meta). meta = extra kwargs for saving a JPG (exif, icc_profile)."""
    f = Path(f); ext = f.suffix.lower()
    if ext in RAW:
        with rawpy.imread(str(f)) as r:  # shortcut: denoises after demosaic, a RAW-trained model would be better
            return r.postprocess(use_camera_wb=True, output_bps=16, no_auto_bright=True).astype(np.float32) / 65535, {}
    if ext in TIF:  # Pillow can't read 16-bit RGB TIFF
        return _norm(tifffile.imread(f)), {}
    if ext in IMG:
        with Image.open(f) as src:  # closed right away: Windows can't delete the GUI's temp upload while it's open
            im = ImageOps.exif_transpose(src)  # camera JPGs store portrait as a rotate tag; bake it in, tag is dropped
            meta = {k: im.info[k] for k in ("exif", "icc_profile") if im.info.get(k)}
            return np.asarray(im.convert("RGB"), dtype=np.float32) / 255, meta
    raise ValueError(f"unsupported file type: {ext}")

def subdir(out, rel):
    """Mirror the source folders under out, each with _denoise: 'Výlet/den1' -> out/Výlet_denoise/den1_denoise.
    rel comes from the page: no absolute paths, no '..' (must stay inside out)."""
    parts = [p for p in str(rel).replace("\\", "/").split("/") if p not in ("", ".")]
    if ".." in parts or (os.name == "nt" and any(":" in p for p in parts)):  # 'C:x' would jump to another drive on Windows
        raise ValueError(f"invalid path: {rel}")
    return Path(out).joinpath(*(p + "_denoise" for p in parts))

def free_name(out, stem, suffix):
    """Never overwrite: Sony restarts DSC00001 numbering per card/folder, so batches collide.
    The name is reserved by creating the file (O_EXCL): the GUI saves 2 photos at once."""
    for i in range(1, 100000):
        dst = Path(out) / f"{stem}_denoise{'' if i == 1 else f'_{i}'}{suffix}"
        try:
            dst.open("xb").close(); return dst
        except FileExistsError:
            pass
    raise FileExistsError(f"no free name for {stem}")

def process(model, f, out, mix=1.0, quality=95, prec="auto", tile=TILE, gpu=contextlib.nullcontext(), tta=1):
    """Returns (output path, original rgb, result rgb), floats 0..1.
    prec: fp16 | fp32 | auto (fp32 only for RAW/TIFF: 16-bit output that often gets pushed hard in editing).
    gpu: held only around the model, so another photo can be read/saved meanwhile (GUI passes its lock)."""
    f = Path(f)
    rgb, meta = load(f)
    half = prec == "fp16" or (prec == "auto" and f.suffix.lower() not in RAW | TIF)
    if not half and tile > 1536: tile = TILE32
    res = np.clip(run(model, rgb, mix, half, tile, tta, gpu), 0, 1)
    tif = f.suffix.lower() in RAW | TIF  # keep 16 bits
    dst = free_name(out, f.stem, ".tif" if tif else ".jpg")
    try:
        if tif: tifffile.imwrite(dst, (res * 65535 + .5).astype(np.uint16), photometric="rgb")
        else: Image.fromarray((res * 255 + .5).astype(np.uint8)).save(dst, "JPEG", quality=quality, **meta)
    except BaseException:
        dst.unlink(missing_ok=True); raise  # don't leave the reserved empty file behind
    return dst, rgb, res

def main():
    a = argparse.ArgumentParser()
    a.add_argument("inputs", nargs="+")
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--preset", choices=("fast", "balanced", "best"), help="fast = SCUNet, balanced = SCUNet + Nagi, best = + 4x flip averaging")
    a.add_argument("--model", help=f"a file, or a+b for a 70/30 blend (default {DEFAULT_MODEL})")
    a.add_argument("--tta", type=int, choices=(1, 2, 4), default=1, help="flipped copies averaged; 4 = 4x slower, +0.05 dB")
    a.add_argument("--mix", type=float, default=1.0, help="0..1, 1 = full denoise")
    a.add_argument("--quality", type=int, default=95)
    a.add_argument("--tile", type=int, default=TILE, help="tile size; bigger = faster but more VRAM")
    a.add_argument("--prec", choices=("auto", "fp16", "fp32"), default="auto", help="auto = fp16 for JPG/PNG, fp32 for RAW/TIFF")
    a = a.parse_args()

    if a.preset:
        if a.preset not in presets(): sys.exit(f"preset {a.preset} needs the Nagi weights in models/ ({NAGI})")
        name, a.tta = presets()[a.preset]
        a.model = str(MODELS / name)
    a.model = a.model or str(MODELS / DEFAULT_MODEL)
    missing = [p for p in Path(a.model).name.split("+") if not (Path(a.model).parent / p).is_file()]
    if missing:
        sys.exit(f"missing model weights: {', '.join(missing)}")
    model = load_model(a.model)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    files = []
    for p in map(Path, a.inputs):
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in RAW | IMG) if p.is_dir() else [p]

    for f in files:
        try:
            print("ok", process(model, f, out, a.mix, a.quality, a.prec, a.tile, tta=a.tta)[0].name)
        except Exception as e:  # one bad file must not kill a batch
            print("FAIL", f.name, e, file=sys.stderr)

if __name__ == "__main__":
    main()
