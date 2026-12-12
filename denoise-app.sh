#!/usr/bin/env bash
# Desktop launcher: starts the server (if needed), opens it as an app window, stops the server when the window closes.
DIR="$(dirname "$(readlink -f "$0")")"
URL=http://127.0.0.1:8765
LOG="${XDG_CACHE_HOME:-$HOME/.cache}/denoise-app.log"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"  # desktop sessions often lack ~/.local/bin in PATH
mkdir -p "$(dirname "$LOG")"

fail() {  # no terminal behind a desktop icon: say it in a dialog
  zenity --error --title=Denoise --text="$1\n\nPodrobnosti: $LOG" 2>/dev/null || echo "$1" >&2
  exit 1
}

started=
if ! curl -fs -m 5 "$URL/api/config" >/dev/null; then
  [ -x "$UV" ] || fail "uv is missing (https://docs.astral.sh/uv/)."
  (cd "$DIR" && exec "$UV" run --python 3.12 gui.py --no-browser) >"$LOG" 2>&1 &
  SRV=$!; started=1
  # first start may install packages: wait as long as the server process is alive
  until curl -fs -m 5 "$URL/api/config" >/dev/null; do
    kill -0 "$SRV" 2>/dev/null || fail "The app server did not start (port 8765 in use, no GPU or no model?)."
    sleep 1
  done
fi

# Native GTK/WebKit window; without WebKitGTK fall back to the default browser.
/usr/bin/python3 "$DIR/window.py" "$URL"
if [ $? -ne 0 ]; then
  xdg-open "$URL"
  zenity --info --title=Denoise --text="Denoise is running in your browser ($URL).\nClosing this window stops the app." 2>/dev/null || read -rp "Enter = stop Denoise "
fi
[ -n "$started" ] && kill "$SRV" 2>/dev/null
exit 0
