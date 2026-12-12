# Denoise

Lokální AI odšumění fotek pro Linux (a zkušebně Windows) s NVIDIA grafikou. Přetáhneš fotky nebo celé složky, appka je projede modelem a uloží vedle originálů do vlastní složky. Nic se neposílá na internet.

[English](README.md) · **Čeština**

Appka umí česky, anglicky, francouzsky, rusky a ukrajinsky. Jazyk se vybírá při prvním spuštění a dá se změnit v nastavení.

![Hlavní okno: porovnání před/po nahoře, fronta fotek dole](docs/screenshot-main.png)

<sub>Screenshoty: syntetická testovací tabulka se simulovaným šumem (ISO 12800), přegeneruješ je přes `tools/screenshots.py`.</sub>

## Co umí

- **JPG, PNG, TIFF i RAW** (ARW, DNG, NEF, CR2, CR3). JPG zůstane JPG i s EXIF a barevným profilem, RAW a TIFF se uloží jako 16bit TIFF.
- **Dávky stovek fotek**: celé složky i s podsložkami, fronta s odhadem času, zastavení kdykoli. Originály se nikdy nepřepisují (`foto_denoise.jpg`, `foto_denoise_2.jpg`, …). Složky si zachovají strukturu: `Výlet/den1/foto.jpg` → `výstup/Výlet_denoise/den1_denoise/foto_denoise.jpg`.
- **Porovnání před/po** s posuvníkem, celoobrazovkový náhled se zoomem až na pixely.
- **Síla odšumění** 0–100 %: pod 100 % se vrátí část původního zrna, aby fotka nevypadala plasticky.
- **Tři režimy**: *Rychlý* (SCUNet), *Vyvážený* (průměr SCUNet a Nagi, měřeně nejlepší) a *Nejvyšší kvalita* (navíc průměr ze 4 převrácených kopií fotky). Bez vah Nagi zbude Rychlý a Nejvyšší kvalita.
- **Výběr modelu** s poznámkou, na co se hodí. Další modely přidáš vložením souboru do `models/`.
- **Přesnost a velikost dlaždice** s odhadem času a paměti grafiky přímo v aplikaci. Když paměť nestačí, appka sama zmenší dlaždici.
- Světlý i tmavý režim, nativní okno (GTK4 + WebKitGTK) spouštěné z plochy.

| | |
|---|---|
| ![Celoobrazovkové porovnání se zoomem](docs/screenshot-viewer.png) | ![Tmavý režim a nastavení](docs/screenshot-dark.png) |

## Rychlost

Jedna fotka 24 MP (velikost Sony a6400), RTX 3080 10 GB, dávka přes aplikaci včetně načtení a uložení. JPG s dlaždicí 2048 px, RAW/TIFF s 1024 px:

| Režim | JPG (fp16) | RAW/TIFF (fp32) | 400 fotek JPG |
|---|---|---|---|
| Rychlý (SCUNet) | 3,8 s | ~9 s | ~25 min |
| Vyvážený (SCUNet + Nagi) | 5,6 s | ~19 s | ~38 min |
| Nejvyšší kvalita | ~19 s | ~75 s | ~2 h |

RAW navíc potřebuje vyvolání (rawpy), to v tabulce není. Co zrychlilo:
- `torch.compile` (SCUNet 5,9 → 3,6 s, Nagi na grafice 7,5 → 2 s).
- Všechny dlaždice mají stejnou velikost, takže zkompilovaný model vidí jeden tvar.
- Dvě fotky se zpracovávají souběžně: načítání a ukládání jedné běží, zatímco grafika počítá druhou.

Grafika s 6 GB paměti zvládne menší dlaždice (768–1024 px), jen o něco pomaleji. Když paměť dojde, appka dlaždici sama zmenší.

## Kvalita

PSNR v dB, víc = blíž čisté fotce. Měřeno přes `tools/kvalita.py` stejnou cestou jako appka:

| | PolyU (100 výřezů) | Nam (25 výřezů) | a6400, ISO 16000 |
|---|---|---|---|
| bez odšumění | 35,97 | 37,06 | 27,71 |
| SCUNet | 38,03 | 42,50 | 32,50 |
| Nagi | 39,81 | 40,20 | 30,33 |
| **SCUNet + Nagi (70/30)** | **39,19** | **43,19** | **32,99** |

- **PolyU** a **Nam** jsou páry zašuměná/čistá fotka ze skutečných foťáků. Nagi byl na PolyU trénovaný, proto tam vychází nejlíp.
- **a6400 ISO 16000** jsou dva snímky ze stativu. Čistou fotku nemáme, chyba se odhaduje z rozdílu dvou šumů (Noise2Noise).
- Průměr dvou různých modelů potlačí chyby každého z nich. Přidaný třetí model (Restormer, MIRNet v2, NAFNet, SCUNet GAN) už nepomohl víc než o 0,05 dB.
- Samy o sobě vyšly hůř než SCUNet: Restormer, MIRNet v2, NAFNet (trénované na šum z mobilů, SIDD) a RealPLKSR DeNoise.
- Průměrování převrácených kopií (režim Nejvyšší kvalita) přidá jen ~0,05 dB. fp32 proti fp16 nepřidá nic měřitelného.

## Instalace

Potřebuješ:

- Linux, NVIDIA grafiku s ovladačem (CUDA), aspoň 4 GB VRAM
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (stáhne Python a knihovny sám, poprvé to trvá pár minut)
- pro nativní okno GTK4 + WebKitGTK 6 a PyGObject. Bez nich se appka otevře v prohlížeči.
  - Arch / CachyOS: `sudo pacman -S webkitgtk-6.0 python-gobject zenity`
  - Fedora: `sudo dnf install webkitgtk6.0 python3-gobject zenity`
  - Ubuntu 24.04+: `sudo apt install gir1.2-webkit-6.0 python3-gi zenity`

```bash
git clone https://github.com/<uživatel>/denoise.git
cd denoise
./install.sh
```

`install.sh` stáhne model SCUNet (72 MB) do `models/` a přidá Denoise do nabídky aplikací a na plochu.

### Windows (zkušebně, zatím nevyzkoušené)

Potřebuješ Windows 10/11, NVIDIA grafiku s aktuálním ovladačem (CUDA 13), [Git](https://git-scm.com/download/win) a [uv](https://docs.astral.sh/uv/getting-started/installation/):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/<uživatel>/denoise.git
cd denoise
powershell -ExecutionPolicy Bypass -File install.ps1
```

`install.ps1` stáhne model a dá na plochu zástupce Denoise. Ten spustí `Denoise.bat`, který otevře appku v prohlížeči; zavřením jeho okna konzole appku vypneš. Na Windows se torch bere z indexu PyTorch s CUDA a `torch.compile` používá [triton-windows](https://github.com/woct0rdho/triton-windows). Když kompilace selže, appka jede dál bez ní, asi o 40 % pomaleji.

Pro příkazovou řádku na Windows použij stejné volby jako `Denoise.bat`, jinak uv nainstaluje torch jen pro procesor:

```powershell
uv run --python 3.12 --index https://download.pytorch.org/whl/cu132 --with "triton-windows>=3.9,<3.10" denoise.py C:\Fotky\vecer -o C:\Fotky\vecer-dn
```

## Spuštění

- **Z nabídky / plochy**: ikona Denoise.
- **V prohlížeči**: `uv run gui.py` (otevře http://127.0.0.1:8765).
- **Z příkazové řádky**, bez okna:

```bash
uv run denoise.py ~/Fotky/vecer -o ~/Fotky/vecer-dn --mix 0.9
```

  Volby: `--preset fast|balanced|best`, `--model models/…` (i `a.pth+b.pt` = průměr 70/30), `--tta 1|2|4`, `--mix 0..1` (síla), `--prec auto|fp16|fp32`, `--tile 1536`, `--quality 95`.

Server poslouchá jen na `127.0.0.1` a přijímá požadavky jen z vlastní stránky.

## Nastavení

| Volba | Co dělá |
|---|---|
| Síla odšumění | Míchá výsledek s originálem. Čas na ní nezávisí. |
| Přesnost výpočtu | *Automaticky*: JPG v fp16 (rozdíl proti fp32 je pod 0,2 úrovně z 255, v JPG neviditelný), RAW a TIFF v fp32, protože se dál upravují a tlačí stíny. |
| Velikost dlaždice | Fotka se počítá po kusech, aby se vešla do paměti grafiky. Větší = rychlejší, ale víc VRAM. Pod volbou je odhad pro tvůj model. |
| Model | Viz níže. |

## Modely

| Model | Na co | Licence vah |
|---|---|---|
| **SCUNet** (`scunet_color_real_psnr.pth`) | Výchozí. Spolehlivý, věrný, nic si nevymýšlí, rychlý. Trénovaný na realistický šum. | Apache-2.0 ([cszn/SCUNet](https://github.com/cszn/SCUNet), soubor z [cszn/KAIR](https://github.com/cszn/KAIR/releases), MIT) |
| **Nagi Denoise V2-L** (volitelný) | Trénovaný na skutečný šum z fotoaparátů, ve strukturách nechá víc detailu. Pomalejší. | **CC BY-NC 4.0, jen nekomerčně** |

### Nagi Denoise (volitelně)

Kód knihovny [nagi_denoise](https://github.com/uniuyuni/nagi_denoise) je pod Apache-2.0 a appka ho umí použít. **Váhy modelu tady nejsou**: mají licenci CC BY-NC 4.0 (jen nekomerční použití), protože jsou natrénované i na datasetu PolyU s nekomerční licencí. Kdo je chce, stáhne si je sám:

```bash
curl -L -o models/nagi_v2_l_ft2_final.pt \
  https://huggingface.co/uniuyuni/nagi_denoise/resolve/2a13afef7de960c4b38b3a9d70e25a7396ef3429/nagi_v2_l_ft2_final.pt
```

Stažením přijímáš podmínky [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): výsledky ani model nepoužívej komerčně. Autor: uniuyuni.

## Jak přidat další model

1. **Soubor s vahami** (`.pth`, `.pt` nebo `.safetensors`) dej do `models/`. Po restartu appky se objeví v nabídce.
2. Funguje každý model, který umí načíst [spandrel](https://github.com/chaiNNer-org/spandrel#model-architecture-support) a který bere **barevnou fotku v sRGB 0–1 a vrací stejně velkou**: např. SCUNet, NAFNet, KBNet, Uformer, SwinIR (seznam závisí na verzi spandrel). Pozor na modely trénované jen na umělý (gaussovský) šum: na fotky z fotoaparátu bývají horší.
3. **Poznámku** k modelu (název a popis v nabídce) přidáš do slovníku `NOTES` v [`gui.py`](gui.py):

   ```python
   NOTES = {
       "NAFNet-SIDD-width64.pth": ("NAFNet", "Trénovaný na šum z mobilů (SIDD). Rychlý, ale méně šetrný k detailu."),
   }
   ```

4. **Model s jiným vstupem** (lineární světlo, mapa síly šumu, vlastní knihovna) potřebuje obal. Vzorem je třída `Nagi` v [`denoise.py`](denoise.py):
   - `infer(x, half, tile)` dostane tensor 1×3×H×W (sRGB 0–1, na CPU) a vrátí stejný.
   - Volitelné `finish(y)` dostane výsledek jako `numpy` H×W×3 a běží na CPU mimo zámek grafiky.
   
   Obal pak zapoj v `load_model()` podle jména souboru.
5. **Změř kvalitu**: `uv run tools/kvalita.py --pairs slozka/ MODEL…` (páry `*_real`/`*_mean` nebo `*_noise`/`*_gt`), nebo `--n2n A.JPG B.JPG MODEL…` pro dva snímky ze stativu. **Změř rychlost**: `uv run tools/compare.py vysledky foto1.jpg foto2.jpg` projede fotky všemi modely v `models/` a zapíše časy do `vysledky/log.txt`. `uv run tools/dlazdice.py MODEL 1536 foto.jpg ref/` změří čas a VRAM pro jednu velikost dlaždice. Odhady v nastavení jsou v tabulce `EST` v [`index.html`](index.html).

## Struktura

| Soubor | |
|---|---|
| `denoise.py` | Jádro: načtení fotek a RAW, dlaždice, modely, uložení. Funguje i samostatně z příkazové řádky. |
| `gui.py` | Lokální server (jen standardní knihovna Pythonu). |
| `index.html` | Celé uživatelské rozhraní, bez závislostí. |
| `window.py`, `denoise-app.sh` | Nativní okno a spouštěč z plochy. |
| `install.sh` | Stažení modelu a ikona. |
| `install.ps1`, `Denoise.bat` | Totéž pro Windows. |
| `test_denoise.py` | Samotest bez GPU: `uv run test_denoise.py`. |
| `tools/` | Měření (rychlost podle síly, porovnání modelů, dlaždice, šum) a `screenshots.py`, který nafotí obrázky do `docs/`. |

## Omezení

- Model se poprvé pro každou velikost dlaždice a přesnost kompiluje (`torch.compile`), trvá to 2–10 minut. Pak je v `~/.cache/denoise/inductor` a start trvá jen ~15 s. Vypnutí: `DENOISE_COMPILE=0`, pak je výpočet asi o 40 % pomalejší.

- Jen NVIDIA (CUDA). Na CPU by jedna fotka trvala minuty.
- RAW se vyvolá jednoduše (vyvážení bílé z fotoaparátu, bez automatického zesvětlení), takže výsledek bývá tmavší. Do 16bit TIFF se nezapisuje EXIF.
- Podpora Windows je nová a nevyzkoušená; macOS podporovaný není (nemá CUDA).

## Licence

Kód: [MIT](LICENSE). Váhy modelů nejsou součástí repozitáře a mají vlastní licence (viz [Modely](#modely)). Knihovny: PyTorch (BSD), spandrel (MIT), rawpy (MIT), tifffile (BSD), Pillow (MIT-CMU), nagi_denoise (Apache-2.0).
