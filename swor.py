#!/usr/bin/env python3
"""swor - Global-hotkey voice input via Whisper, fully offline.

swor (स्वर) is Nepali for "voice". Press a hotkey from ANY app, speak, and the
transcript is pasted at your cursor. Runs on the Apple Silicon GPU via MLX,
falls back to openai-whisper on CPU.

Usage:
    swor                       # daemon: right Option toggles recording, paste at cursor
    swor --mode hold           # hold right Option to record, release to transcribe
    swor --mode once           # single utterance, driven from the terminal
    swor --hotkey '<f13>'      # different key
    swor --enter               # press Return after pasting (chat apps)
    swor --list-devices
"""

import sys
import site

user_site = site.getusersitepackages()
if user_site not in sys.path:
    sys.path.insert(0, user_site)

import argparse
import datetime
import json
import os
import re
import subprocess
import threading
import time
from typing import List, Optional

import numpy as np
import sounddevice as sd

# ---------------------------------------------------------------- tuning ---

CONFIG_DIR = os.path.expanduser(os.environ.get("SWOR_HOME", "~/.swor"))
HISTORY_PATH = os.path.join(CONFIG_DIR, "history.jsonl")
VOCAB_PATH = os.path.join(CONFIG_DIR, "vocab.txt")
REPLACEMENTS_PATH = os.path.join(CONFIG_DIR, "replacements.json")
APP_POLICY_PATH = os.path.join(CONFIG_DIR, "apps.json")
NUDGE_AFTER = 25        # transcripts before swor reminds you to tune the dict

# 0700: the history file contains everything you have ever dictated.
DIR_MODE = 0o700
FILE_MODE = 0o600


def ensure_config_dir() -> None:
    """Create the config directory with owner-only permissions.

    Also tightens anything already there. A history file created by an older
    version is world-readable, and it contains every transcript ever produced.
    """
    try:
        os.makedirs(CONFIG_DIR, mode=DIR_MODE, exist_ok=True)
        # exist_ok skips the mode on an existing directory, so enforce it.
        os.chmod(CONFIG_DIR, DIR_MODE)
        for name in ("history.jsonl", "swor.log", "swor.lock",
                    "vocab.txt", "replacements.json", "apps.json"):
            path = os.path.join(CONFIG_DIR, name)
            if os.path.isfile(path) and not os.path.islink(path):
                if os.stat(path).st_mode & 0o077:
                    os.chmod(path, FILE_MODE)
    except Exception:
        pass

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 512     # Silero v5 requires exactly 512 samples @ 16kHz (32ms)
BLOCK_SEC = BLOCK_SAMPLES / SAMPLE_RATE
SILENCE_SEC = 1.2       # silence before auto-stop (toggle/once modes)
NO_SPEECH_SEC = 6.0     # give up if you never start talking (stray keypress)
MAX_REC_SEC = 120       # hard cap on one utterance

# --stream (long-form) tuning. Values from ufal/whisper_streaming plus a
# benchmark of mlx large-v3-turbo on this M4.
STREAM_PAUSE_SEC = 0.6      # silence that ends a segment and flushes it
STREAM_END_SEC = 2.5        # silence that ends the whole recording
MIN_SEGMENT_SEC = 1.0       # shorter than this and Whisper hallucinates
MAX_SEGMENT_SEC = 22.0      # force a flush; decode cost cliffs past ~25s
CONTEXT_CHARS = 200         # committed text carried into the next initial_prompt
VAD_THRESHOLD = 0.5     # Silero speech probability
RMS_THRESHOLD = 0.02    # fallback gate when Silero is unavailable
MIN_AUDIO_SEC = 0.3     # discard blips

MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
CPU_MODEL = "turbo"     # openai-whisper fallback, uses ~/.cache/whisper

# Fed to Whisper as initial_prompt. Biases the decoder toward your vocabulary
# before it can mishear -- the cheapest accuracy win available. Put your own
# jargon in ~/.swor/vocab.txt (plain text, one line) and it replaces this.
DEFAULT_VOCAB_PROMPT = (
    "Technical vocabulary: Python, SQL, JavaScript, TypeScript, React, Docker, "
    "Kubernetes, PostgreSQL, BigQuery, Snowflake, dbt, Airflow, Terraform, "
    "GitHub, API, CLI, JSON, YAML, Whisper, LLM."
)

# Post-hoc fix-ups for words the prompt does not rescue. Whisper mishears
# domain jargon in predictable ways: map what it writes to what you meant.
# Override with ~/.swor/replacements.json, e.g. {"big query": "BigQuery"}.
DEFAULT_REPLACEMENTS = {
    "big query": "BigQuery",
    "d b t": "dbt",
    "post gres": "PostgreSQL",
}

# Per-app delivery, keyed on the frontmost process name as macOS reports it.
# "enter": press Return after pasting, i.e. send the message. Anything not
# listed falls through to DEFAULT_POLICY. Override with ~/.swor/apps.json.
DEFAULT_APP_POLICY = {
    "Slack": {"enter": True},
    "Discord": {"enter": True},
    "Messages": {"enter": True},
    "Telegram": {"enter": True},
    "Claude": {"enter": False},      # read the prompt before submitting
    "Terminal": {"enter": False},
    "iTerm2": {"enter": False},
    "Ghostty": {"enter": False},
    "Alacritty": {"enter": False},
    "kitty": {"enter": False},
    "Code": {"enter": False},
    "Cursor": {"enter": False},
}
DEFAULT_POLICY = {"enter": False}


def _load_text(path: str, fallback: str) -> str:
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read().strip()
        return text or fallback
    except FileNotFoundError:
        return fallback
    except Exception as exc:
        print(f"  warning: could not read {path} ({exc})", file=sys.stderr)
        return fallback


def _load_json(path: str, fallback: dict) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            print(f"  warning: {path} is not a JSON object; ignoring",
                  file=sys.stderr)
            return fallback
        return data
    except FileNotFoundError:
        return fallback
    except Exception as exc:
        print(f"  warning: could not read {path} ({exc})", file=sys.stderr)
        return fallback


ensure_config_dir()     # repair permissions before reading anything from it
VOCAB_PROMPT = _load_text(VOCAB_PATH, DEFAULT_VOCAB_PROMPT)
CUSTOM_REPLACEMENTS = _load_json(REPLACEMENTS_PATH, DEFAULT_REPLACEMENTS)
APP_POLICY = _load_json(APP_POLICY_PATH, DEFAULT_APP_POLICY)

# --------------------------------------------------------------- helpers ---


MAX_WORD_REPEATS = 3        # "very very very" is real speech; 50x is a loop
DEGENERATE_MIN_LEN = 40     # only judge diversity on reasonably long output
DEGENERATE_MAX_CHARS = 4    # distinct chars at or below this = not language


def collapse_token(word: str) -> str:
    """Collapse a single token built from one repeated unit.

    Whisper loops do not always insert spaces: a stuck decoder emits things
    like 'annannannann...' as ONE token, which word-level dedup cannot see.
    Finds the shortest repeating unit and trims it to MAX_WORD_REPEATS.
    """
    n = len(word)
    if n < 4:
        return word
    for unit in range(1, n // 4 + 1):
        if n % unit:
            continue
        chunk = word[:unit]
        if chunk * (n // unit) == word and n // unit > MAX_WORD_REPEATS:
            return chunk * MAX_WORD_REPEATS
    return word


def looks_degenerate(text: str) -> bool:
    """True if the text is long but built from almost no distinct characters.

    Catches loops that survive collapsing, e.g. a 400-char run of two glyphs.
    Real speech, even one repeated word, uses more of the alphabet than this.
    """
    stripped = "".join(text.split())
    if len(stripped) < DEGENERATE_MIN_LEN:
        return False
    return len(set(stripped.lower())) <= DEGENERATE_MAX_CHARS


def strip_repetition(text: str) -> str:
    """Collapse runaway repetition from a stuck Whisper decoder.

    Two layers, because loops appear both between and inside tokens. The
    decoder settings catch most of it; this is the backstop so a loop can
    never reach the cursor. Genuine repetition up to MAX_WORD_REPEATS lives.
    """
    words = [collapse_token(w) for w in text.split()]
    if not words:
        return text
    out: List[str] = []
    run = 1
    for word in words:
        if out and word.lower() == out[-1].lower():
            run += 1
            if run > MAX_WORD_REPEATS:
                continue
        else:
            run = 1
        out.append(word)
    return " ".join(out)


def clean_transcript(text: str) -> str:
    """Normalize a raw Whisper transcript before it hits the cursor.

    Strips decoder loops, applies CUSTOM_REPLACEMENTS (longest key first),
    then collapses whitespace.
    """
    stripped = text.strip()
    # Judge degeneracy BEFORE collapsing: afterwards a 460-char loop is six
    # characters long and looks perfectly innocent.
    if looks_degenerate(stripped):
        return ""       # a decoder loop, not speech -- emit nothing
    out = strip_repetition(stripped)
    for wrong in sorted(CUSTOM_REPLACEMENTS, key=len, reverse=True):
        right = CUSTOM_REPLACEMENTS[wrong]
        # \b word-boundary anchors, not a bare substring search: a short
        # replacement key (e.g. a user adding "ai" -> "AI") would otherwise
        # also match inside "said", "main", "again", corrupting unrelated
        # words. re.escape covers any regex metacharacters in a jargon phrase.
        pattern = r"\b" + re.escape(wrong) + r"\b"
        out = re.sub(pattern, lambda m: right, out, flags=re.IGNORECASE)
    return " ".join(out.split())


SOUNDS = {
    "start": "/System/Library/Sounds/Tink.aiff",
    "stop": "/System/Library/Sounds/Pop.aiff",
    "empty": "/System/Library/Sounds/Basso.aiff",
}


def play_cue(which: str, enabled: bool = True) -> None:
    """Fire-and-forget audio cue. Never blocks the recording path."""
    if not enabled:
        return
    path = SOUNDS.get(which)
    if not path or not os.path.exists(path):
        return
    try:
        subprocess.Popen(["afplay", path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def _osascript(script: str) -> None:
    subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)


def frontmost_app() -> str:
    """Name of the app currently in front, as macOS reports it. '' on failure."""
    try:
        out = subprocess.run(
            ["osascript", "-e",
             "tell application \"System Events\" to get name of first process "
             "whose frontmost is true"],
            capture_output=True, timeout=5,
        )
        return out.stdout.decode("utf-8").strip()
    except Exception:
        return ""


def policy_for(app: str) -> dict:
    """Delivery policy for an app name, falling back to DEFAULT_POLICY."""
    return APP_POLICY.get(app, DEFAULT_POLICY)


# ------------------------------------------------------------- history ---


LOCK_PATH = os.path.join(CONFIG_DIR, "swor.lock")


def acquire_single_instance() -> bool:
    """Refuse to start if another swor daemon already holds the lock.

    Without this, a second daemon also binds the hotkey: one keypress records
    twice and pastes twice. The lock is advisory (flock) and released
    automatically when the process dies, so a crash cannot leave it stuck.
    """
    import fcntl

    try:
        ensure_config_dir()
        # O_NOFOLLOW: without it, another process running as the same user
        # could replace this path with a symlink to an arbitrary file the
        # user owns (e.g. ~/.zshrc), and this open() would silently truncate
        # it. This runs on every startup, not just the first.
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW,
                     FILE_MODE)
        os.fchmod(fd, FILE_MODE)   # os.open's mode is masked by umask
        handle = os.fdopen(fd, "w")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.write(str(os.getpid()))
        handle.flush()
        # Deliberately leaked: closing the handle would drop the lock.
        globals()["_SWOR_LOCK"] = handle
        return True
    except BlockingIOError:
        return False
    except Exception as exc:
        print(f"  warning: single-instance lock unavailable ({exc}); "
              f"a second swor could start and paste twice", file=sys.stderr)
        return True     # lock is a safety net, never a hard blocker


def log_transcript(raw: str, cleaned: str, app: str) -> None:
    """Append one transcript to the history log, best-effort.

    This is what makes tuning possible later: you cannot remember which words
    got mangled, but the log does.
    """
    try:
        ensure_config_dir()
        entry = {
            "at": datetime.datetime.now().isoformat(timespec="seconds"),
            "app": app,
            "raw": raw.strip(),
            "text": cleaned,
        }
        # O_NOFOLLOW on EVERY append, not just first creation: this file holds
        # everything ever dictated. Without it, once the file exists, a plain
        # open(path, "a") would follow a symlink planted at this path by any
        # other process running as the same user, appending transcripts into
        # whatever that symlink points at.
        fd = os.open(HISTORY_PATH,
                     os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW,
                     FILE_MODE)
        os.fchmod(fd, FILE_MODE)
        with os.fdopen(fd, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception as exc:
        print(f"  warning: could not log transcript ({exc})", file=sys.stderr)


def read_history() -> List[dict]:
    """All logged transcripts, oldest first. Empty list if none."""
    if not os.path.exists(HISTORY_PATH):
        return []
    out = []
    with open(HISTORY_PATH, encoding="utf-8") as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def show_review(limit: int) -> None:
    """Print recent transcripts so you can spot words swor got wrong."""
    rows = read_history()
    if not rows:
        print("  no history yet -- use swor for a bit, then come back")
        return

    print(f"\n  Last {min(limit, len(rows))} of {len(rows)} transcripts")
    print("  Scan for wrong words. Each one you find becomes a")
    print('  {"heard": "meant"} pair in replacements.json.\n')
    for row in rows[-limit:]:
        when = row.get("at", "")[5:16].replace("T", " ")
        app = (row.get("app") or "?")[:12]
        print(f"  {when}  {app:<12}  {row.get('text','')}")
    print(f"\n  Full log: {HISTORY_PATH}")
    print(f"  Edit the pairs: $EDITOR {REPLACEMENTS_PATH}\n")


CURSOR_HINT = "…"       # one character, so one Shift-Left removes it


def show_cursor_hint() -> None:
    """Type a placeholder at the cursor so you can see swor is listening.

    A window would be the obvious way to show state near the cursor, but any
    window we order front activates this process and steals focus, which breaks
    paste-at-cursor. Writing into the field itself has no such problem: it uses
    the same paste path that already works in every app.
    """
    subprocess.run(["pbcopy"], input=CURSOR_HINT.encode("utf-8"), timeout=5)
    _osascript('tell application "System Events" to keystroke "v" using command down')


def clear_cursor_hint() -> None:
    """Select the placeholder backwards so the next paste replaces it."""
    count = len(CURSOR_HINT)
    _osascript(
        'tell application "System Events" to repeat {} times\n'
        '  key code 123 using shift down\n'
        'end repeat'.format(count)
    )


def erase_cursor_hint() -> None:
    """Remove the placeholder outright, for when there is nothing to paste."""
    clear_cursor_hint()
    _osascript('tell application "System Events" to key code 51')   # delete


def _snapshot_pasteboard():
    """Capture every representation of every item on the clipboard.

    `pbpaste` only reads the plain-text flavor. If the clipboard held an
    image, a file reference, or rich/HTML text, a pbpaste/pbcopy round-trip
    would silently downgrade it to plain text on restore. Reading through
    NSPasteboard captures all types on all items, so the restore is exact.
    Returns None if the clipboard could not be read.
    """
    try:
        from AppKit import NSPasteboard

        pb = NSPasteboard.generalPasteboard()
        snapshot = []
        for item in pb.pasteboardItems() or []:
            reps = {}
            for t in item.types():
                data = item.dataForType_(t)
                if data is not None:
                    reps[str(t)] = bytes(data)
            if reps:
                snapshot.append(reps)
        return snapshot
    except Exception:
        return None


def _restore_pasteboard(snapshot) -> None:
    """Write back a snapshot taken by _snapshot_pasteboard(). No-op on None/empty."""
    if not snapshot:
        return
    try:
        from AppKit import NSPasteboard, NSPasteboardItem
        from Foundation import NSData

        pb = NSPasteboard.generalPasteboard()
        pb.clearContents()
        items = []
        for reps in snapshot:
            item = NSPasteboardItem.alloc().init()
            for t, data in reps.items():
                item.setData_forType_(NSData.dataWithBytes_length_(data, len(data)), t)
            items.append(item)
        if items:
            pb.writeObjects_(items)
    except Exception:
        pass


def paste_text(text: str, press_enter: bool = False) -> None:
    """Paste text at the cursor in the frontmost app, preserving the clipboard.

    Uses clipboard + Cmd-V rather than synthesized keystrokes: far faster for
    long transcripts, and it does not mangle unicode or punctuation.

    Note: there is an inherent, small race between the paste and the restore
    below -- if you copy something else in that window, that copy is lost.
    This is a property of any clipboard-based paste (Wispr Flow, VoiceInk, and
    every other dictation tool that pastes has the same window); it is not
    specific to swor.
    """
    old = _snapshot_pasteboard()

    subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=5)
    _osascript('tell application "System Events" to keystroke "v" using command down')
    time.sleep(0.15)

    if press_enter:
        _osascript('tell application "System Events" to keystroke return')

    if old is not None:
        time.sleep(0.25)
        _restore_pasteboard(old)


# ------------------------------------------------------------- indicator ---

# What the menu bar shows in each state.
INDICATOR_STATES = {
    "idle": "swor",
    "recording": "swor  ●",       # filled dot
    "transcribing": "swor  …",    # ellipsis
}

PILL_W, PILL_H = 420.0, 84.0
PILL_TOP_H = 44.0              # control row: dot + waveform
PILL_CAPTION_H = PILL_H - PILL_TOP_H
PILL_BOTTOM_MARGIN = 120.0
PILL_BARS = 13
PILL_FPS = 20


def call_on_main(fn, *args, **kwargs):
    """Run fn on the main thread, including during menu/drag tracking loops.

    PyObjCTools.AppHelper.callAfter dispatches in NSDefaultRunLoopMode only, so
    it stalls while a menu is open or the mouse is mid-drag -- exactly when a
    dictation hotkey might fire. This uses NSRunLoopCommonModes instead.
    """
    global _DISPATCHER
    from Foundation import NSThread

    if NSThread.isMainThread():
        return fn(*args, **kwargs)
    from Foundation import NSRunLoopCommonModes

    if _DISPATCHER is None:
        _DISPATCHER = _build_dispatcher()

    _DISPATCHER.performSelectorOnMainThread_withObject_waitUntilDone_modes_(
        _DISPATCHER.runBlock_, (fn, args, kwargs), False, [NSRunLoopCommonModes]
    )


def _build_dispatcher():
    from Foundation import NSObject

    class _MainThreadDispatcher(NSObject):
        def runBlock_(self, box):
            fn, args, kwargs = box
            try:
                fn(*args, **kwargs)
            except Exception:
                pass

    return _MainThreadDispatcher.alloc().init()


_DISPATCHER = None


class Overlay:
    """Floating caption bar near the bottom of the screen: status dot, live
    waveform, and (in --stream mode) the sentence-by-sentence transcript as
    it is produced.

    Built on an NSPanel because only NSPanel honours
    NSWindowStyleMaskNonactivatingPanel, needed so the bar can be visible
    without stealing keyboard focus -- that would break paste-at-cursor.

    That alone is not sufficient. Measured directly: even a correctly
    configured non-activating panel STILL activates the process the moment
    you call orderFrontRegardless() or orderFront_(). The fix that actually
    works: order the panel front exactly ONCE, at zero opacity, right after
    it is built -- before any recording happens. From then on, show()/hide()
    only ever change alphaValue. Verified on this machine across app
    switches, space changes, and content redraws: frontmost app and
    NSApplication.isActive never change, in either direction.

    A no-op object when disabled, so callers never need to check.
    """

    def __init__(self, enabled: bool = False, level_source=None):
        self.enabled = enabled
        self.panel = None
        self._view = None
        self._caption = None
        self._level_source = level_source
        self._animating = False
        if not enabled:
            return
        try:
            self._build()
            # The one and only orderFrontRegardless() call for the life of the
            # process. Everything after this is an alpha toggle.
            self.panel.setAlphaValue_(0.0)
            self.panel.orderFrontRegardless()
        except Exception as exc:
            print(f"  overlay unavailable ({exc})", file=sys.stderr)
            self.enabled = False
            self.panel = None

    def _build(self) -> None:
        from AppKit import (NSBackingStoreBuffered, NSBezierPath, NSColor,
                            NSFont, NSMakeRect, NSPanel, NSTextField, NSView,
                            NSStatusWindowLevel,
                            NSWindowCollectionBehaviorCanJoinAllSpaces,
                            NSWindowCollectionBehaviorFullScreenAuxiliary,
                            NSWindowCollectionBehaviorIgnoresCycle,
                            NSWindowCollectionBehaviorStationary,
                            NSWindowStyleMaskBorderless,
                            NSWindowStyleMaskNonactivatingPanel)

        class PillView(NSView):
            def drawRect_(self, rect):
                bounds = self.bounds()
                radius = 18.0
                body = NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    bounds, radius, radius)
                NSColor.colorWithCalibratedRed_green_blue_alpha_(
                    0.09, 0.09, 0.11, 0.92).setFill()
                body.fill()
                NSColor.colorWithCalibratedRed_green_blue_alpha_(
                    1.0, 1.0, 1.0, 0.15).setStroke()
                body.setLineWidth_(1.0)
                body.stroke()

                state = getattr(self, "state", "recording")
                level = float(getattr(self, "level", 0.0))
                cy = PILL_CAPTION_H + PILL_TOP_H / 2.0   # top row only

                # status dot: red while recording, amber while transcribing
                cx, r = 20.0, 5.0
                if state == "transcribing":
                    NSColor.colorWithCalibratedRed_green_blue_alpha_(
                        1.0, 0.72, 0.2, 1.0).setFill()
                else:
                    NSColor.colorWithCalibratedRed_green_blue_alpha_(
                        1.0, 0.27, 0.27, 1.0).setFill()
                NSBezierPath.bezierPathWithOvalInRect_(
                    NSMakeRect(cx - r, cy - r, r * 2, r * 2)).fill()

                # level meter: centre bars react hardest, like a real waveform
                bar_w, gap = 3.0, 5.0
                total = PILL_BARS * bar_w + (PILL_BARS - 1) * gap
                x0 = (bounds.size.width - total) / 2.0 + 14.0
                NSColor.colorWithCalibratedRed_green_blue_alpha_(
                    1.0, 1.0, 1.0, 0.88).setFill()
                for i in range(PILL_BARS):
                    if state == "transcribing":
                        h = 4.0
                    else:
                        centre = 1.0 - abs(i - (PILL_BARS - 1) / 2.0) / (PILL_BARS / 2.0)
                        h = 4.0 + 20.0 * level * (0.35 + 0.65 * centre)
                    h = max(3.0, min(h, PILL_TOP_H - 14.0))
                    x = x0 + i * (bar_w + gap)
                    NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                        NSMakeRect(x, cy - h / 2.0, bar_w, h), 1.5, 1.5).fill()

                # divider between the control row and the caption below it
                if getattr(self, "caption_visible", False):
                    NSColor.colorWithCalibratedRed_green_blue_alpha_(
                        1.0, 1.0, 1.0, 0.10).setFill()
                    NSBezierPath.bezierPathWithRect_(
                        NSMakeRect(16.0, PILL_CAPTION_H, bounds.size.width - 32.0, 1.0)
                    ).fill()

        class OverlayPanel(NSPanel):
            def canBecomeKeyWindow(self):
                return False

            def canBecomeMainWindow(self):
                return False

        style = NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
        panel = OverlayPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, PILL_W, PILL_H), style, NSBackingStoreBuffered, False)
        # ORDER MATTERS: setFloatingPanel_ silently resets the level to 3.
        panel.setFloatingPanel_(True)
        panel.setLevel_(NSStatusWindowLevel)
        panel.setOpaque_(False)
        panel.setBackgroundColor_(NSColor.clearColor())
        panel.setHasShadow_(True)
        panel.setIgnoresMouseEvents_(True)      # clicks pass straight through
        panel.setHidesOnDeactivate_(False)      # else it never shows at all
        panel.setBecomesKeyOnlyIfNeeded_(True)
        panel.setReleasedWhenClosed_(False)
        panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorIgnoresCycle)

        view = PillView.alloc().initWithFrame_(NSMakeRect(0, 0, PILL_W, PILL_H))
        view.state = "recording"
        view.level = 0.0
        view.caption_visible = False
        panel.setContentView_(view)

        caption = NSTextField.alloc().initWithFrame_(
            NSMakeRect(16.0, 8.0, PILL_W - 32.0, PILL_CAPTION_H - 14.0))
        caption.setBezeled_(False)
        caption.setDrawsBackground_(False)
        caption.setEditable_(False)
        caption.setSelectable_(False)
        caption.setTextColor_(
            NSColor.colorWithCalibratedRed_green_blue_alpha_(1, 1, 1, 0.92))
        caption.setFont_(NSFont.systemFontOfSize_(15.0))
        caption.cell().setWraps_(True)
        caption.cell().setLineBreakMode_(0)   # word-wrap, not truncate
        caption.setStringValue_("")
        caption.setHidden_(True)
        view.addSubview_(caption)

        self.panel, self._view, self._caption = panel, view, caption

    def _screen(self):
        from AppKit import NSEvent, NSScreen

        loc = NSEvent.mouseLocation()
        for screen in NSScreen.screens():
            f = screen.frame()
            if (f.origin.x <= loc.x <= f.origin.x + f.size.width
                    and f.origin.y <= loc.y <= f.origin.y + f.size.height):
                return screen
        return NSScreen.mainScreen()

    def _show(self, state: str) -> None:
        visible = self._screen().visibleFrame()
        self.panel.setFrameOrigin_((
            visible.origin.x + (visible.size.width - PILL_W) / 2.0,
            visible.origin.y + PILL_BOTTOM_MARGIN))
        self._view.state = state
        self._view.setNeedsDisplay_(True)
        # Alpha only -- see the class docstring. No orderFront call here.
        self.panel.setAlphaValue_(1.0)

    def show(self, state: str = "recording") -> None:
        if self.panel is None:
            return
        call_on_main(self._show, state)
        if state == "recording" and not self._animating:
            self._animating = True
            threading.Thread(target=self._animate, daemon=True).start()

    def hide(self) -> None:
        if self.panel is None:
            return
        self._animating = False
        call_on_main(self.panel.setAlphaValue_, 0.0)
        call_on_main(self.set_caption, "")

    def set_caption(self, text: str) -> None:
        """Show accumulated --stream transcript in the bar. Empty hides it."""
        if self._caption is None:
            return

        def apply():
            self._caption.setStringValue_(text)
            self._caption.setHidden_(not bool(text))
            self._view.caption_visible = bool(text)
            self._view.setNeedsDisplay_(True)

        call_on_main(apply)

    def _animate(self) -> None:
        """Pump the level meter from the recorder while recording."""
        while self._animating:
            level = 0.0
            if self._level_source is not None:
                try:
                    level = float(self._level_source())
                except Exception:
                    level = 0.0
            call_on_main(self._set_level, level)
            time.sleep(1.0 / PILL_FPS)

    def _set_level(self, level: float) -> None:
        if self._view is not None:
            self._view.level = level
            self._view.setNeedsDisplay_(True)


class MenuBar:
    """Native NSStatusItem showing whether swor is listening.

    A no-op object if AppKit is unavailable or --menubar was not passed, so
    callers never need to check. State changes are marshalled onto the main
    thread: AppKit is not thread-safe and the hotkey fires on a listener thread.
    """

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._item = None
        if not enabled:
            return
        try:
            from AppKit import (NSApplication, NSStatusBar,
                                NSVariableStatusItemLength,
                                NSApplicationActivationPolicyAccessory)

            self._app = NSApplication.sharedApplication()
            # Accessory: menu bar presence, no Dock icon, no app switcher entry.
            self._app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
            bar = NSStatusBar.systemStatusBar()
            self._item = bar.statusItemWithLength_(NSVariableStatusItemLength)
            # Set directly, not via set(): __init__ runs on the main thread
            # before the run loop exists, so a queued callAfter would leave the
            # menu bar blank until the first state change.
            self._item.button().setTitle_(INDICATOR_STATES["idle"])
        except Exception as exc:
            print(f"  menu bar unavailable ({exc})", file=sys.stderr)
            self.enabled = False
            self._item = None

    def set(self, state: str) -> None:
        if self._item is None:
            return
        title = INDICATOR_STATES.get(state, INDICATOR_STATES["idle"])

        def apply():
            try:
                self._item.button().setTitle_(title)
            except Exception:
                pass

        call_on_main(apply)

    def run(self) -> None:
        """Block on the AppKit run loop. Must be called from the main thread."""
        from PyObjCTools import AppHelper
        AppHelper.runEventLoop()


# ---------------------------------------------------------- transcription ---


class Transcriber:
    """Whisper wrapper. Prefers MLX (Apple GPU), falls back to CPU."""

    def __init__(self, backend: str = "mlx", language: Optional[str] = None):
        self.language = language
        self.backend = backend
        self._cpu_model = None
        if backend == "cpu":
            self._load_cpu()

    def _load_cpu(self) -> None:
        import whisper

        print(f"  loading {CPU_MODEL} on CPU...", file=sys.stderr)
        self._cpu_model = whisper.load_model(CPU_MODEL, device="cpu")
        self.backend = "cpu"

    def warm(self) -> None:
        """Force the model into memory so the first real utterance is fast."""
        self.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), quiet=True)

    def transcribe(self, audio: np.ndarray, quiet: bool = False,
                   context: str = "") -> str:
        prompt = VOCAB_PROMPT
        if context:
            # Cross-segment continuity. mlx-whisper resets
            # condition_on_previous_text between calls, so initial_prompt is the
            # only context that carries. Capped: a long prompt raises the odds
            # of the decoder latching on and looping.
            prompt = (VOCAB_PROMPT + " " + context[-CONTEXT_CHARS:]).strip()
        if self.backend == "mlx":
            try:
                import mlx_whisper

                result = mlx_whisper.transcribe(
                    audio,
                    path_or_hf_repo=MLX_MODEL,
                    language=self.language,
                    initial_prompt=prompt,
                    # Whisper's decoder can fall into a loop and emit one word
                    # hundreds of times, usually on short or noisy audio. An
                    # initial_prompt makes it likelier. These three settings are
                    # the standard defence:
                    condition_on_previous_text=False,   # no state to spiral on
                    compression_ratio_threshold=2.0,    # stricter loop detector
                    no_speech_threshold=0.6,            # drop silence outright
                )
                return result["text"]
            except Exception as exc:
                if not quiet:
                    print(f"  mlx failed ({exc}), falling back to CPU", file=sys.stderr)
                self._load_cpu()

        if self._cpu_model is None:
            self._load_cpu()
        result = self._cpu_model.transcribe(
            audio, language=self.language, fp16=False, initial_prompt=prompt
        )
        return result["text"]


# -------------------------------------------------------------- recording ---


class Recorder:
    """Mic capture with Silero VAD for auto-stop on silence.

    The audio callback only buffers -- it must never block. Speech detection
    runs in should_autostop(), which is called from a watcher thread.
    """

    def __init__(self, device: Optional[int] = None, use_vad: bool = True):
        self.device = device
        self._chunks: List[np.ndarray] = []
        self._stream = None
        self._started_speaking = False
        self._silent_for = 0.0
        self._t0 = 0.0
        self._idle_for = 0.0        # non-speech seconds, survives segment cuts
        self._seg_start = 0         # chunk index where the current segment began
        self._scanned = 0           # chunks already fed to the VAD
        self._vad = None
        self._torch = None
        if use_vad:
            self._load_vad()

    def _load_vad(self) -> None:
        try:
            import torch
            from silero_vad import load_silero_vad

            self._torch = torch
            self._vad = load_silero_vad()
        except Exception as exc:
            print(f"  silero unavailable ({exc}); using RMS gate", file=sys.stderr)
            self._vad = None

    def _callback(self, indata, frames, time_info, status) -> None:
        self._chunks.append(indata.copy())

    def _is_speech(self, chunk: np.ndarray) -> bool:
        flat = chunk.flatten().astype(np.float32)
        if self._vad is None or len(flat) != BLOCK_SAMPLES:
            return float(np.sqrt(np.mean(flat ** 2))) > RMS_THRESHOLD
        prob = self._vad(self._torch.from_numpy(flat), SAMPLE_RATE).item()
        return prob > VAD_THRESHOLD

    def _scan(self) -> None:
        """Feed newly captured chunks to the VAD and update silence state."""
        while self._scanned < len(self._chunks):
            chunk = self._chunks[self._scanned]
            self._scanned += 1
            if self._is_speech(chunk):
                self._started_speaking = True
                self._silent_for = 0.0
                self._idle_for = 0.0
            else:
                # _silent_for is silence WITHIN an utterance; _idle_for keeps
                # counting across segment flushes so streaming can tell when
                # you have stopped talking altogether.
                if self._started_speaking:
                    self._silent_for += BLOCK_SEC
                self._idle_for += BLOCK_SEC

    # ---- streaming (--stream) ----

    @property
    def idle_for(self) -> float:
        """Seconds of continuous non-speech, surviving segment flushes."""
        return self._idle_for

    def segment_ready(self) -> bool:
        """True when the current segment should be cut and transcribed.

        Gated on _started_speaking even for the MAX_SEGMENT_SEC force-flush:
        without that gate, 22s of pure background noise (nothing Silero calls
        speech) would still get cut and handed to Whisper, which is exactly
        the silence-in, hallucination-out failure this tool guards against
        everywhere else. If nothing has been heard, idle_for (tracked across
        the whole recording, not just this segment) ends the session instead.
        """
        self._scan()
        if not self._started_speaking:
            return False
        duration = (len(self._chunks) - self._seg_start) * BLOCK_SEC
        if duration >= MAX_SEGMENT_SEC:
            return True
        return self._silent_for >= STREAM_PAUSE_SEC and duration >= MIN_SEGMENT_SEC

    def take_segment(self) -> np.ndarray:
        """Cut the current segment out and start a new one. Recording continues."""
        end = len(self._chunks)
        chunks = self._chunks[self._seg_start:end]
        # Drop the consumed prefix rather than just advancing past it: a long
        # --stream session would otherwise keep every already-transcribed
        # second of audio resident for the life of the recording.
        del self._chunks[:end]
        # Clamp, not just subtract: if the audio callback appends a new chunk
        # between segment_ready()'s scan and this cut, _scanned can still equal
        # its value from that last scan, which may be < end. A negative result
        # would wrap around as a Python list index in the next _scan() call.
        self._scanned = max(0, self._scanned - end)
        self._seg_start = 0
        self._started_speaking = False
        self._silent_for = 0.0
        if self._vad is not None:
            # Silero is an LSTM: stale state across a boundary drifts detection.
            self._vad.reset_states()
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).flatten().astype(np.float32)

    def start(self) -> None:
        self._chunks = []
        self._started_speaking = False
        self._silent_for = 0.0
        self._idle_for = 0.0
        self._seg_start = 0
        self._scanned = 0
        self._t0 = time.time()
        if self._vad is not None:
            self._vad.reset_states()    # LSTM state must not leak between utterances
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            device=self.device,
            channels=1,
            blocksize=BLOCK_SAMPLES,
            callback=self._callback,
        )
        self._stream.start()

    def should_autostop(self) -> bool:
        elapsed = time.time() - self._t0
        if elapsed > MAX_REC_SEC:
            return True
        self._scan()
        if not self._started_speaking:
            # Never heard anything. A stray keypress should not leave the mic
            # open for MAX_REC_SEC; give up quickly and discard.
            return elapsed > NO_SPEECH_SEC
        return self._silent_for >= SILENCE_SEC

    @property
    def level(self) -> float:
        """Current mic loudness, 0..1, for the overlay meter."""
        if not self._chunks:
            return 0.0
        recent = self._chunks[-1]
        rms = float(np.sqrt(np.mean(recent.astype(np.float32) ** 2)))
        return max(0.0, min(1.0, rms * 12.0))

    @property
    def heard_speech(self) -> bool:
        """Whether the VAD ever saw speech during this recording.

        Authoritative: if this is False there is nothing to transcribe, and
        handing silence to Whisper is exactly what triggers hallucinated
        repetition loops.
        """
        return self._started_speaking

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._scan()        # classify anything captured since the last scan
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self._chunks).flatten().astype(np.float32)


# ------------------------------------------------------------------ modes ---


def handle_audio(audio: np.ndarray, tr: Transcriber, args, bar=None,
                 heard_speech: bool = True, overlay=None) -> None:
    """Transcribe captured audio and deliver it wherever the user asked."""
    duration = len(audio) / SAMPLE_RATE
    if duration < MIN_AUDIO_SEC or not heard_speech:
        reason = "too short" if duration < MIN_AUDIO_SEC else "no speech detected"
        print(f"  ({reason})", file=sys.stderr)
        play_cue("empty", args.sound)
        if bar:
            bar.set("idle")
        if overlay:
            overlay.hide()
        if args.cursor_hint and args.output == "paste":
            erase_cursor_hint()
        return

    print(f"  transcribing ({duration:.1f}s)...", file=sys.stderr)
    if bar:
        bar.set("transcribing")
    if overlay:
        overlay.show("transcribing")
    raw = tr.transcribe(audio)
    text = clean_transcript(raw)
    if bar:
        bar.set("idle")
    if overlay:
        overlay.hide()
    if not text:
        print("  (no speech)", file=sys.stderr)
        play_cue("empty", args.sound)
        if args.cursor_hint and args.output == "paste":
            erase_cursor_hint()
        return

    if not args.quiet:
        print(text, flush=True)
    app = frontmost_app() if (args.per_app or args.log) else ""
    if args.log:
        log_transcript(raw, text, app)

    if args.output == "paste":
        press_enter = args.enter
        if not press_enter and args.per_app:
            press_enter = policy_for(app)["enter"]
            if press_enter:
                print(f"  ({app}: sending)", file=sys.stderr)
        if args.cursor_hint:
            clear_cursor_hint()
        paste_text(text, press_enter=press_enter)
    elif args.output == "clipboard":
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), timeout=5)
        print("  (copied)", file=sys.stderr)


def stream_segments(rec: "Recorder", tr: Transcriber, args, bar=None,
                    overlay=None) -> bool:
    """Transcribe and paste pause-delimited segments while recording continues.

    Long-form dictation: instead of waiting for the whole passage, each natural
    pause cuts a segment that is transcribed and pasted while you keep talking.

    Chosen over the LocalAgreement algorithm used by ufal/whisper_streaming
    because that needs a full re-transcribe every second with word timestamps,
    which measures at 2.1-2.5s per call for large-v3-turbo on this machine --
    it cannot keep up. Segmenting also means emitted text is final: nothing is
    ever revised, which matters when the output has already been pasted into a
    live text field and cannot be taken back.

    Returns True if anything was pasted.
    """
    state = {"context": "", "emitted": False}

    def flush(audio: np.ndarray) -> None:
        if len(audio) / SAMPLE_RATE < MIN_SEGMENT_SEC:
            return
        if bar:
            bar.set("transcribing")
        raw = tr.transcribe(audio, context=state["context"])
        text = clean_transcript(raw)
        if bar:
            bar.set("recording")
        if not text:
            return
        print(text, flush=True) if not args.quiet else None
        if args.log:
            log_transcript(raw, text, frontmost_app())
        piece = text if not state["emitted"] else " " + text
        if args.output == "paste":
            if args.cursor_hint and not state["emitted"]:
                clear_cursor_hint()
            paste_text(piece, press_enter=False)
        elif args.output == "clipboard":
            subprocess.run(["pbcopy"], input=piece.encode("utf-8"), timeout=5)
        state["context"] = (state["context"] + " " + text).strip()
        state["emitted"] = True
        if overlay:
            overlay.set_caption(state["context"])

    while True:
        if rec.segment_ready():
            flush(rec.take_segment())

        ending = (rec.idle_for >= STREAM_END_SEC
                 or time.time() - rec._t0 > MAX_REC_SEC)
        if ending:
            # Flush whatever has been said since the last segment cut. Without
            # this, hitting the hard MAX_REC_SEC cap mid-sentence (no pause
            # yet) silently drops the trailing speech -- it was captured and
            # then simply never transcribed.
            if rec._started_speaking:
                flush(rec.take_segment())
            return state["emitted"]
        time.sleep(0.05)


def run_once(tr: Transcriber, args) -> None:
    """Terminal-driven single utterance. No hotkey, no Accessibility needed."""
    rec = Recorder(args.device, use_vad=args.vad)
    while True:
        try:
            input("  [Enter to talk, Ctrl+C to quit]\n")
        except (KeyboardInterrupt, EOFError):
            print("\n  bye", file=sys.stderr)
            return
        rec.start()
        print("  [listening...]", file=sys.stderr)
        while not rec.should_autostop():
            time.sleep(0.05)
        audio = rec.stop()
        handle_audio(audio, tr, args, heard_speech=rec.heard_speech)
        if not args.continuous:
            return


def run_daemon(tr: Transcriber, args) -> None:
    """Global hotkey daemon. Works from any app."""
    from pynput import keyboard

    rec = Recorder(args.device, use_vad=args.vad)
    state = {"recording": False}
    lock = threading.Lock()

    if args.menubar or args.overlay:
        # Set once here rather than relying on MenuBar's own copy of this
        # call: --overlay --no-menubar would otherwise skip it entirely when
        # running unbundled (a real .app already gets Accessory from
        # LSUIElement in Info.plist before any of this code runs, but a bare
        # `python3 swor.py` has no Info.plist to read).
        try:
            from AppKit import (NSApplication,
                                NSApplicationActivationPolicyAccessory)
            NSApplication.sharedApplication().setActivationPolicy_(
                NSApplicationActivationPolicyAccessory)
        except Exception:
            pass

    bar = MenuBar(enabled=args.menubar)
    overlay = Overlay(enabled=args.overlay, level_source=lambda: rec.level)

    def begin() -> None:
        with lock:
            if state["recording"]:
                return
            state["recording"] = True
        rec.start()
        play_cue("start", args.sound)
        bar.set("recording")
        overlay.show("recording")
        if args.cursor_hint:
            show_cursor_hint()
        print("\n  [listening...]", file=sys.stderr)

    def end() -> None:
        with lock:
            if not state["recording"]:
                return
            state["recording"] = False
        audio = rec.stop()
        spoke = rec.heard_speech
        play_cue("stop", args.sound)
        handle_audio(audio, tr, args, bar=bar, heard_speech=spoke, overlay=overlay)
        print(f"  [{args.hotkey} to talk]", file=sys.stderr)

    def watch_silence() -> None:
        if args.stream:
            # Long-form: keep recording, flushing a segment at each pause.
            emitted = stream_segments(rec, tr, args, bar=bar, overlay=overlay)
            with lock:
                state["recording"] = False
            rec.stop()
            play_cue("stop" if emitted else "empty", args.sound)
            bar.set("idle")
            overlay.hide()
            if args.cursor_hint and not emitted and args.output == "paste":
                erase_cursor_hint()
            print(f"  [{args.hotkey} to talk]", file=sys.stderr)
            return
        while state["recording"]:
            if rec.should_autostop():
                end()
                return
            time.sleep(0.05)

    def toggle() -> None:
        # Read under lock: begin()/end() both check-and-set atomically, but an
        # unlocked read here could race a concurrent begin()/end() and act on
        # a stale value. Not enough to corrupt state -- begin()/end() are each
        # internally consistent -- but a torn read is still a real TOCTOU.
        with lock:
            recording = state["recording"]
        if recording:
            if args.stream:
                # the streaming watcher owns teardown; just stop the mic and
                # let its idle check wind things down
                rec._idle_for = STREAM_END_SEC
                return
            end()
        else:
            begin()
            if args.autostop:
                threading.Thread(target=watch_silence, daemon=True).start()

    combo = set(keyboard.HotKey.parse(args.hotkey))
    pressed = set()
    is_single = len(combo) == 1

    def key_ids(key) -> set:
        """Every identity a pressed key might match a parsed hotkey by.

        canonical() alone is not enough: it collapses Key.alt_r (vk 61) to the
        generic Key.alt (vk 58), so a side-specific spec like '<alt_r>' would
        never match. Including the raw key and its .value keeps side-specific
        binds working, while canonical() keeps generic ones ('<alt>') working.
        """
        ids = {key}
        value = getattr(key, "value", None)
        if value is not None:
            ids.add(value)
        try:
            canon = listener.canonical(key)
            ids.add(canon)
            canon_value = getattr(canon, "value", None)
            if canon_value is not None:
                ids.add(canon_value)
        except Exception:
            pass
        return ids

    def on_press(key):
        hit = key_ids(key) & combo
        if not hit:
            return
        pressed.update(hit)
        if pressed >= combo:
            if args.mode == "hold":
                begin()
            else:
                toggle()

    def on_release(key):
        hit = key_ids(key) & combo
        if not hit:
            return
        pressed.difference_update(hit)
        if args.mode == "hold" and is_single:
            end()

    print(f"  ready -- {args.hotkey} to talk  (mode: {args.mode})", file=sys.stderr)
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    try:
        if bar.enabled or overlay.enabled:
            # AppKit owns the main thread; the hotkey listener is already
            # running on its own thread.
            from PyObjCTools import AppHelper
            AppHelper.runEventLoop()
        else:
            listener.join()
    except KeyboardInterrupt:
        print("\n  bye", file=sys.stderr)


# ------------------------------------------------------------------- main ---


def main() -> None:
    p = argparse.ArgumentParser(prog="swor", description="Voice input via Whisper.")
    p.add_argument("--mode", choices=["toggle", "hold", "once"], default="toggle")
    # Right Option. NOT an F-key: with fnState=0 (macOS default) every F-key is
    # a media/system key first -- F5 is Dictation, so binding it fires Apple's
    # dictation too and you get underlined composition text alongside swor's
    # paste. macOS assigns nothing to a bare modifier tap, so <alt_r> is free.
    # Use alt_r, not alt: plain <alt> would also catch the left Option key and
    # fire on every Option shortcut you type.
    p.add_argument("--hotkey", default="<alt_r>",
                   help="pynput spec, e.g. '<alt_r>', '<cmd_r>', '<ctrl>+<alt>+d'")
    p.add_argument("--backend", choices=["mlx", "cpu"], default="mlx")
    p.add_argument("--output", choices=["paste", "clipboard", "stdout"], default="paste")
    p.add_argument("--enter", action="store_true",
                   help="always press Return after pasting (overrides per-app)")
    p.add_argument("--no-per-app", dest="per_app", action="store_false",
                   help="ignore APP_POLICY; never auto-send")
    p.add_argument("--no-vad", dest="vad", action="store_false",
                   help="use the plain RMS gate instead of Silero")
    p.add_argument("--no-autostop", dest="autostop", action="store_false",
                   help="in toggle mode, never stop on silence")
    p.add_argument("--lang", default="en", help="language code, or 'auto'")
    p.add_argument("--device", type=int, default=None, help="mic index")
    p.add_argument("-c", "--continuous", action="store_true", help="once mode: loop")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--review", nargs="?", type=int, const=30, default=None,
                   metavar="N", help="show last N transcripts and exit (default 30)")
    p.add_argument("--no-log", dest="log", action="store_false",
                   help="do not record transcripts to ~/.swor/history.jsonl")
    p.add_argument("--no-sound", dest="sound", action="store_false",
                   help="no audio cue when recording starts/stops")
    p.add_argument("--no-menubar", dest="menubar", action="store_false",
                   help="hide the menu bar indicator")
    p.add_argument("--overlay", action="store_true",
                   help="floating caption bar near the bottom of the screen; "
                        "with --stream, fills in sentence by sentence as you talk")
    p.add_argument("--stream", action="store_true",
                   help="long-form: paste each pause-delimited segment as you "
                        "speak instead of one block at the end")
    p.add_argument("--cursor-hint", action="store_true",
                   help="type a placeholder at the cursor while listening, "
                        "replaced by your text (works in any app, no window)")
    p.add_argument("--quiet", action="store_true",
                   help="do not echo the transcript to stdout")
    args = p.parse_args()

    if args.review is not None:
        show_review(args.review)
        return

    if args.list_devices:
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f'  [{i}] {d["name"]}')
        return

    ensure_config_dir()     # also repairs permissions left by older versions

    if args.mode != "once" and not acquire_single_instance():
        print("  swor is already running -- that instance owns the hotkey.",
              file=sys.stderr)
        print("  Running two would record and paste twice. To restart:",
              file=sys.stderr)
        print("    pkill -f swor.py && swor", file=sys.stderr)
        sys.exit(1)

    if args.log:
        count = len(read_history())
        if count >= NUDGE_AFTER:
            print(f"  {count} transcripts logged -- run 'swor --review' to spot "
                  f"words to add to {REPLACEMENTS_PATH}", file=sys.stderr)

    language = None if args.lang == "auto" else args.lang
    tr = Transcriber(backend=args.backend, language=language)
    print("  warming model...", file=sys.stderr)
    tr.warm()

    if args.mode == "once":
        run_once(tr, args)
    else:
        run_daemon(tr, args)


if __name__ == "__main__":
    main()
