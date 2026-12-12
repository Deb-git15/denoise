#!/usr/bin/env bash
# Desktop launcher for Linux and macOS: starts the server (if needed), opens the app, stops the server when you close it.
SELF="$(readlink -f "$0" 2>/dev/null || echo "$0")"  # follow a symlinked launcher; older macOS readlink has no -f
DIR="$(cd "$(dirname "$SELF")" && pwd -P)"
URL=http://127.0.0.1:8765
LOG="${XDG_CACHE_HOME:-$HOME/.cache}/denoise-app.log"
MAC=; [ "$(uname -s)" = Darwin ] && MAC=1
# desktop sessions and Finder start apps with a minimal PATH: look where uv's installer and Homebrew put it
UV="$(command -v uv || for u in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do [ -x "$u" ] && echo "$u" && break; done)"
mkdir -p "$(dirname "$LOG")"

say() {  # $1 = error|info, $2 = text; no terminal behind a desktop icon, so use a dialog
  if [ -n "$MAC" ]; then
    osascript -e "display dialog \"$2\" with title \"Denoise\" buttons {\"OK\"} default button 1 with icon $([ "$1" = error ] && echo stop || echo note)" >/dev/null 2>&1
  else
    zenity --"$1" --title=Denoise --text="$2" 2>/dev/null
  fi || echo "$2" >&2
}
fail() { say error "$1\n\nDetails: $LOG"; exit 1; }

started=
if ! curl -fs -m 5 "$URL/api/config" >/dev/null; then
  [ -x "$UV" ] || fail "uv is missing (https://docs.astral.sh/uv/)."
  (cd "$DIR" && exec "$UV" run --python 3.12 gui.py --no-browser) >"$LOG" 2>&1 &
  SRV=$!; started=1
  # first start may install packages: wait as long as the server process is alive
  until curl -fs -m 5 "$URL/api/config" >/dev/null; do
    kill -0 "$SRV" 2>/dev/null || fail "The app server did not start (port 8765 in use, or no model in models/?)."
    sleep 1
  done
fi

if [ -n "$MAC" ]; then
  open "$URL"
  # the dialog is the app's "window": closing it stops the server
  osascript -e 'display dialog "Denoise is running in your browser." & return & "Click Stop to quit the app." with title "Denoise" buttons {"Stop"} default button 1' >/dev/null 2>&1 \
    || read -rp "Enter = stop Denoise "
else
  # native GTK/WebKit window; without WebKitGTK fall back to the default browser
  if ! /usr/bin/python3 "$DIR/window.py" "$URL"; then
    xdg-open "$URL"
    zenity --info --title=Denoise --text="Denoise is running in your browser ($URL).\nClosing this window stops the app." 2>/dev/null || read -rp "Enter = stop Denoise "
  fi
fi
[ -n "$started" ] && kill "$SRV" 2>/dev/null
exit 0
