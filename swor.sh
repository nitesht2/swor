#!/bin/bash
# swor launcher.
#
# Resolves its own location so the repo can live anywhere, and follows symlinks
# so `~/.local/bin/swor -> /path/to/repo/swor.sh` works.
#
# PYTHONPATH is deliberately NOT exported. An earlier version did, which leaked
# this interpreter's site-packages into every child process and broke unrelated
# Python installs (notably Homebrew's, which backs `mlx_whisper`).

set -euo pipefail

SOURCE="${BASH_SOURCE[0]}"
while [ -L "$SOURCE" ]; do
    DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
    SOURCE="$(readlink "$SOURCE")"
    [[ "$SOURCE" != /* ]] && SOURCE="$DIR/$SOURCE"
done
DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"

# SWOR_PYTHON lets you pin a specific interpreter. Default is the macOS system
# Python, which is where `pip install --user` puts things by default.
PYTHON="${SWOR_PYTHON:-/usr/bin/python3}"

if [ ! -x "$PYTHON" ]; then
    echo "swor: interpreter not found: $PYTHON" >&2
    echo "      set SWOR_PYTHON to a Python 3.9+ with the deps installed" >&2
    exit 1
fi

exec "$PYTHON" "$DIR/swor.py" "$@"
