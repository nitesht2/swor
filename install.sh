#!/bin/bash
# swor installer.
#
#   ./install.sh              install the `swor` command
#   ./install.sh --service    also run swor at login via launchd
#   ./install.sh --uninstall  remove the command and the service
#
# Installs nothing system-wide and needs no sudo. Everything lands in your home
# directory: a symlink in ~/.local/bin, config in ~/.swor, and (optionally) a
# LaunchAgent in ~/Library/LaunchAgents.

set -euo pipefail

REPO="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$HOME/.local/bin"
AGENT_LABEL="sh.swor.agent"
AGENT_PLIST="$HOME/Library/LaunchAgents/$AGENT_LABEL.plist"
PYTHON="${SWOR_PYTHON:-/usr/bin/python3}"

say() { printf '  %s\n' "$1"; }
die() { printf 'swor: %s\n' "$1" >&2; exit 1; }

uninstall() {
    if [ -f "$AGENT_PLIST" ]; then
        launchctl bootout "gui/$(id -u)/$AGENT_LABEL" 2>/dev/null || true
        rm -f "$AGENT_PLIST"
        say "removed service"
    fi
    rm -f "$BIN_DIR/swor"
    say "removed $BIN_DIR/swor"
    say "config and transcripts left untouched in ~/.swor"
    say "to erase those too:  rm -rf ~/.swor"
    exit 0
}

[ "${1:-}" = "--uninstall" ] && uninstall

# ---------------------------------------------------------------- checks ---

[ "$(uname -s)" = "Darwin" ] || die "macOS only"
[ "$(uname -m)" = "arm64" ] || say "WARNING: not Apple Silicon; the MLX backend will not work, use --backend cpu"
[ -x "$PYTHON" ] || die "interpreter not found: $PYTHON (set SWOR_PYTHON)"

say "python: $("$PYTHON" -V 2>&1)"

MISSING=""
for mod in numpy sounddevice pynput; do
    "$PYTHON" -c "import $mod" 2>/dev/null || MISSING="$MISSING $mod"
done
"$PYTHON" -c "import mlx_whisper" 2>/dev/null || MISSING="$MISSING mlx-whisper"
"$PYTHON" -c "import silero_vad" 2>/dev/null || MISSING="$MISSING silero-vad"

if [ -n "$MISSING" ]; then
    say "missing dependencies:$MISSING"
    say "install them with:"
    printf '\n    %s -m pip install --user -r %s/requirements.txt\n\n' "$PYTHON" "$REPO"
    die "dependencies missing"
fi
say "dependencies present"

# ------------------------------------------------------------- install ---

chmod +x "$REPO/swor.sh" "$REPO/build_app.sh"
mkdir -p "$BIN_DIR"
ln -sf "$REPO/swor.sh" "$BIN_DIR/swor"
say "installed $BIN_DIR/swor"

mkdir -p "$HOME/.swor"
chmod 700 "$HOME/.swor"
say "config dir ~/.swor (0700)"

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) say "NOTE: $BIN_DIR is not on your PATH; add it to your shell profile" ;;
esac

# -------------------------------------------------------------- service ---

if [ "${1:-}" = "--service" ]; then
    "$REPO/build_app.sh" >/dev/null || die "bundle build failed"
    say "built swor.app (needed so macOS can grant Accessibility to swor itself"
    say "  rather than to the Python interpreter, which every script shares)"

    cat > "$AGENT_PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$AGENT_LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$REPO/swor.app/Contents/MacOS/swor</string>
        <string>$REPO/swor.py</string>
        <string>--quiet</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ProcessType</key>
    <string>Interactive</string>
    <key>StandardOutPath</key>
    <string>$HOME/.swor/swor.log</string>
    <key>StandardErrorPath</key>
    <string>$HOME/.swor/swor.log</string>
</dict>
</plist>
PLIST

    launchctl bootout "gui/$(id -u)/$AGENT_LABEL" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$AGENT_PLIST"
    say "service loaded: $AGENT_LABEL"
fi

# ----------------------------------------------------------------- next ---

cat <<'NEXT'

  Next step, and swor will not work without it:

    Grant Accessibility. System Settings > Privacy & Security > Accessibility
      - installed as a service?  add swor.app from this repo
      - running it by hand?      add your terminal app

    The global hotkey needs it. Without the grant the hotkey silently does
    nothing; `swor --mode once` works without it.

  Then:

    swor            # right Option to talk
    swor --stream   # long-form: pastes each sentence as you speak
    swor --help     # everything else

NEXT
