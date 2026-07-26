#!/bin/bash
# Build swor.app -- a minimal LSUIElement bundle wrapping swor.py.
#
# STATUS: this bundle does NOT fix the overlay focus-steal. Measured 2026-07-25.
#
# The theory was that LSUIElement=true would let the floating pill show without
# activating the process. Tested three ways:
#
#   unbundled script            -> bundle not recognised, activates
#   bundle + exec python3       -> bundleID=com.apple.python3, LSUIElement ignored
#   bundle + symlinked python   -> bundle id correct, LSUIElement=True,
#                                  activationPolicy=accessory ... and STILL activates
#   launched via `open`         -> symlink resolves out, bundle identity lost again
#
# Both orderFront_ and orderFrontRegardless activate. So bundle metadata alone
# is not enough: the running process is still Apple's Python binary, and that
# appears to be what macOS keys activation off.
#
# Real fixes would be a genuine standalone binary (py2app) or a small Swift
# helper app that owns the pill and is driven by swor over a socket.
#
# The bundle is kept because it still gives swor a stable TCC identity, which
# matters if you later want it to start at login. The menu bar indicator does
# not have the focus problem and is the default.
#
# Rebuild after editing swor.py? No -- the bundle execs swor.py in place, so
# code changes are picked up on next launch. Only rerun this if Info.plist or
# the launcher changes.

set -euo pipefail

# Resolve the repo location instead of hardcoding it, so a clone works anywhere.
PROJECT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="$PROJECT/swor.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>swor</string>
    <key>CFBundleDisplayName</key>
    <string>swor</string>
    <key>CFBundleIdentifier</key>
    <string>sh.swor.app</string>
    <key>CFBundleExecutable</key>
    <string>swor</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>NSHighResolutionCapable</key>
    <true/>

    <!-- The whole point: background accessory app, no Dock icon, and a window
         can be ordered front without activating the process. -->
    <key>LSUIElement</key>
    <true/>

    <!-- A bundled app gets its OWN TCC identity, so it must declare why it
         wants these. Without them macOS kills the app on first use. -->
    <key>NSMicrophoneUsageDescription</key>
    <string>swor transcribes your speech locally using Whisper.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>swor pastes the transcript into the app you are typing into.</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>swor transcribes speech on-device.</string>
</dict>
</plist>
PLIST

# The bundle executable is a COPY of the real Python binary, not a shell script.
# A script would exec /usr/bin/python3, and the running process would report
# bundleID com.apple.python3 -- macOS would attach the Accessibility grant to
# Apple's Python, shared with every other Python script on the machine.
# A symlink gives the right identity but codesign rejects it ("the main
# executable must be a regular file"), and unsigned bundles lose their TCC
# grant whenever they change. So: copy, repoint the framework, sign.
# "Current" is a symlink Apple maintains specifically so callers do not have
# to hardcode a version number. An earlier version of this script hardcoded
# 3.9, which breaks the moment CLT ships a newer bundled Python.
PYBIN="/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/Current/Resources/Python.app/Contents/MacOS/Python"
PYFW="/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/Current/Python3"
for f in "$PYBIN" "$PYFW"; do
    [ -e "$f" ] || { echo "  ERROR: missing $f" >&2; exit 1; }
done
cp "$PYBIN" "$APP/Contents/MacOS/swor"
chmod +x "$APP/Contents/MacOS/swor"

# The copied binary loads its framework via @executable_path, which no longer
# resolves once moved. Repoint it at the absolute framework path.
install_name_tool -change '@executable_path/../../../../Python3' "$PYFW" \
    "$APP/Contents/MacOS/swor" 2>/dev/null

# Ad-hoc sign so macOS gives the bundle a stable TCC identity. Without this the
# Accessibility grant can be dropped every time the bundle changes.
# No --deep: it fails on this layout. Signing last, after install_name_tool,
# because rewriting the binary invalidates any earlier signature.
codesign --force --sign - "$APP" 2>/dev/null \
    && echo "  signed (ad-hoc) as $(codesign -dv "$APP" 2>&1 | grep '^Identifier' | cut -d= -f2)" \
    || echo "  WARNING: codesign failed; Accessibility grants may not stick"

echo "  built $APP"
