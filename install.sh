#!/usr/bin/env bash
# Downloads the default model and adds Denoise to the app menu (and desktop, if it exists). Safe to run again.
set -e
DIR="$(dirname "$(readlink -f "$0")")"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons"

mkdir -p "$DIR/models"
M="$DIR/models/scunet_color_real_psnr.pth"
if [ ! -f "$M" ]; then
  echo "Stahuji SCUNet (72 MB, github.com/cszn/KAIR) ..."
  curl -fL --progress-bar -o "$M.part" https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth
  mv "$M.part" "$M"
fi

mkdir -p "$APPS" "$ICONS"
cp "$DIR/denoise.svg" "$ICONS/denoise.svg"
chmod +x "$DIR/denoise-app.sh"
cat > "$APPS/local.denoise.Denoise.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Denoise
Comment=AI photo denoising
Comment[cs]=AI odšumění fotek
Comment[fr]=Débruitage de photos par IA
Comment[ru]=ИИ-шумоподавление для фото
Comment[uk]=ШІ-шумозаглушення для фото
Exec="$DIR/denoise-app.sh"
Icon=$ICONS/denoise.svg
Terminal=false
Categories=Graphics;Photography;
StartupWMClass=local.denoise.Denoise
StartupNotify=true
EOF
DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
if [ -d "$DESK" ]; then
  cp "$APPS/local.denoise.Denoise.desktop" "$DESK/Denoise.desktop"
  chmod +x "$DESK/Denoise.desktop"
  gio set "$DESK/Denoise.desktop" metadata::trusted true 2>/dev/null || true
fi
command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ] || echo "Warning: uv is missing -> https://docs.astral.sh/uv/getting-started/installation/"
echo "Done. Denoise is in your application menu."
