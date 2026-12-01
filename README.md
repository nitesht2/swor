<div align="center">

# swor

**Offline voice dictation for macOS. Press a key, speak, and the text appears wherever your cursor is.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-macOS%2013%2B-lightgrey)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX-black)

*swor* (स्वर) is Nepali for **voice**.

</div>

---

## What it is

A single-file Python tool that turns speech into text in any macOS app. It runs
Whisper `large-v3-turbo` on the Apple Silicon GPU through MLX, detects speech
with Silero VAD, and pastes the result at your cursor.

```
tap right Option  ->  speak  ->  text appears where you were typing
```

It works in every app because it does not integrate with any of them: the
transcript goes on the clipboard, swor sends Cmd-V to whatever is in front, then
puts your old clipboard back.

## Why it exists

There are good commercial dictation apps for macOS (Wispr Flow, superwhisper,
VoiceInk, Sotto). This one exists because:

- **Audio stays on your machine.** Transcription runs locally on the GPU. No API
  key, no account.
- **It knows your vocabulary.** Feed it your jargon and Whisper stops mishearing
  it. See [Accuracy](#accuracy).
- **It is one readable file.** About 1,400 lines of Python. Fork it, change it,
  understand it.

## Features

- Global hotkey (right Option by default) in `toggle`, `hold` or terminal-driven `once` mode
- Local Whisper: `mlx-whisper` on the Apple Silicon GPU, `openai-whisper` on CPU as a fallback
- Silero VAD auto-stop, so fan noise and hum do not keep the mic open
- `--stream` long-form mode that pastes each sentence at every natural pause
- Custom vocabulary prompt and `{"heard": "meant"}` replacement pairs
- Guards against Whisper repetition loops, so a stuck decoder never reaches your cursor
- Per-app rule for whether to press Return after pasting (send in Slack, never in a terminal)
- Status feedback: sound cues, menu bar indicator, optional floating caption bar, optional cursor placeholder
- Local transcript history plus `--review` to find words worth adding to the replacements
- Installer that adds a `swor` command and, optionally, a login service via launchd

## Requirements

| | |
|---|---|
| OS | macOS 13 or later |
| Hardware | Apple Silicon for the MLX backend. Intel works with `--backend cpu`, much slower |
| Python | 3.9+ (the macOS system Python at `/usr/bin/python3` is the default) |
| Disk | About 1.5 GB for the model, downloaded on first run |
| Permissions | Microphone, and Accessibility for the global hotkey |

## Install

```bash
git clone https://github.com/nitesht2/swor.git
cd swor
python3 -m pip install --user -r requirements.txt
./install.sh
```

`install.sh` checks the dependencies, symlinks `swor` into `~/.local/bin`, and
creates `~/.swor` with owner-only permissions. Nothing needs sudo. To also run
swor at login as a background service:

```bash
./install.sh --service
```

No API keys or accounts are needed at any step. The first run downloads the
Whisper model from Hugging Face.

### Quick check

```bash
swor --help            # prints every option, loads no model
swor --list-devices    # lists input devices, for --device N
swor --mode once       # Enter to talk; needs no Accessibility grant
```

### Grant Accessibility (required for the hotkey)

The global hotkey monitors keystrokes, which macOS blocks by default.

**System Settings > Privacy & Security > Accessibility**, then add:

| How you run swor | What to add |
|---|---|
| `./install.sh --service` | `swor.app` from this repo |
| By hand in a terminal | your terminal app (Terminal, iTerm2, Ghostty and so on) |

Without this the hotkey **silently does nothing**: no error, no warning.
`swor --mode once` works without it and is a good way to confirm your mic and
model are fine.

> The service installer builds a small ad-hoc signed `.app` for this reason. If
> swor ran as bare `/usr/bin/python3`, the Accessibility grant would attach to
> Apple's Python interpreter and be shared by every Python script on your
> machine. The bundle gives swor its own identity.

### Uninstall

```bash
./install.sh --uninstall   # removes the command and the service
rm -rf ~/.swor             # also erases config and transcript history
```

## Usage

```bash
swor                  # short prompts: one block when you stop talking
swor --stream         # long-form: pastes each sentence as you speak
swor --help           # every option
```

Click into any text field, tap **right Option**, speak, stop. Text appears.

### Modes

| Mode | Starts | Stops |
|---|---|---|
| `toggle` *(default)* | tap the hotkey | tap again, or 1.2 s of silence |
| `hold` | hold the hotkey | release it |
| `once` | Enter in the terminal | 1.2 s of silence; needs no Accessibility grant |

### Common options

| Option | Effect |
|---|---|
| `--stream` | Long-form. Flushes a segment at each pause instead of one block at the end |
| `--overlay` | Floating caption bar; with `--stream`, fills in sentence by sentence |
| `--hotkey '<cmd_r>'` | Any [pynput](https://pynput.readthedocs.io/en/latest/keyboard.html) key spec |
| `--cursor-hint` | Types a `…` at your cursor while listening, replaced by your text |
| `--no-menubar` | Hide the menu bar indicator |
| `--no-sound` | Silence the start and stop cues |
| `--enter` | Press Return after pasting, everywhere |
| `--no-per-app` | Ignore the per-app rules; never press Return |
| `--output clipboard` | Copy instead of pasting (`stdout` only prints) |
| `--lang auto` | Detect the language instead of assuming English |
| `--backend cpu` | Use `openai-whisper` on CPU instead of MLX |
| `--no-log` | Do not write transcripts to the history file |
| `--review [N]` | Print recent transcripts and exit |
| `--list-devices` | List input devices, for `--device N` |

### Do not bind an F-key

macOS ships with `fnState = 0`, so F1 to F12 act as their **special** functions.
On a MacBook **F5 is Dictation**: bind swor to it and you fire Apple's
dictation at the same time, getting underlined provisional text alongside
swor's paste. Every F-key is claimed by something.

The default is `<alt_r>`, the right Option key. macOS assigns nothing to a bare
modifier tap. Note `alt_r` and not `alt`: plain `<alt>` also matches the left
Option key and would fire on every `⌥` shortcut you type.

## Knowing it is listening

**Sound** *(on by default)*: Tink on start, Pop on stop, Basso when nothing was
heard. Needs no screen attention.

**Menu bar** *(on by default)*: `swor` idle, `swor ●` recording, `swor …`
transcribing. Visible from every app.

**At the cursor**: `--cursor-hint` writes a `…` into the field itself, then
replaces it with your transcript. It is not a window, so it cannot steal focus.
It does put a character in your document, so avoid it where a stray keystroke is
a command (vim in normal mode).

**Floating caption bar**: `--overlay` shows a status dot and a live waveform
near the bottom of the screen. With `--stream`, the bar fills in with your
transcript sentence by sentence. The panel is ordered onto the screen once, at
zero opacity, when swor starts, and every later show or hide only changes its
opacity. That is what keeps it from taking keyboard focus away from the app you
are typing into. The details are under [How it works](#how-it-works).

## Accuracy

Two knobs, both optional, both outside the source tree.

**Vocabulary (prevention).** `~/.swor/vocab.txt`, one line of plain text, fed to
Whisper as `initial_prompt`. Listed words become more likely to be emitted, so
they get heard correctly the first time. This is the highest-leverage setting.

```
Technical vocabulary: BigQuery, Alteryx, dbt, Airflow, Kubernetes, Postgres.
```

**Replacements (repair).** `~/.swor/replacements.json`, for words the prompt
does not rescue. Applied to the transcript before it is pasted, matched on word
boundaries and case-insensitively. When this file exists it replaces the
built-in defaults rather than adding to them.

```json
{
  "big query": "BigQuery",
  "all tricks": "Alteryx"
}
```

You will not remember which words came out wrong, so swor logs every transcript
to `~/.swor/history.jsonl` and reminds you after 25 of them:

```bash
swor --review        # scan for mistakes, then add the pairs you find
```

**Per-app behaviour.** `~/.swor/apps.json` decides whether Return is pressed
after pasting, that is, whether the message is sent. Keys are app names as macOS
reports them.

```json
{
  "Slack":  { "enter": true },
  "Claude": { "enter": false }
}
```

Anything unlisted defaults to paste-only. That default is deliberate: a wrong
guess that sends a message cannot be undone.

## Privacy

- **Audio and transcripts stay local.** Transcription runs on your machine.
  The only network traffic is the model download from Hugging Face. On later
  starts the `huggingface_hub` library may still check the Hub for a newer
  model revision; set `HF_HUB_OFFLINE=1` to stop that once the model is cached.
- **`~/.swor` is `0700`, files inside are `0600`.** Owner-only, and swor
  tightens permissions left by older versions.
- **Transcripts are logged locally** to `~/.swor/history.jsonl` so `--review`
  can work. Disable with `--no-log`; erase with `rm ~/.swor/history.jsonl`.
- **The clipboard is restored** after each paste, including images and rich
  text, so swor does not clobber what you had copied.
- **macOS blocks it in password fields.** When a secure input field has focus,
  the OS suppresses synthetic keystrokes *and* hides your hotkey from swor. That
  is the system working as intended, and it applies to every dictation tool.

## Performance

Measured by the author on an M4 MacBook Air, 4.7 s of speech, warm model:

| Backend | Transcribe | Speed |
|---|---|---|
| `mlx` *(default)* | 1.02 s | **4.6x realtime** |
| `cpu` | 7.28 s | 0.6x realtime |

The model is warmed once at startup, so the load cost is not paid per
utterance.

## How it works

```
hotkey (pynput, needs Accessibility)
   |
   v
mic capture (sounddevice, 16 kHz, 512-sample blocks)
   |
   +--> Silero VAD  ->  speech? silence? when to stop?
   |
   v
mlx-whisper large-v3-turbo on the GPU (openai-whisper on CPU as fallback)
   |
   v
clean_transcript()  ->  drop decoder loops, apply replacements
   |
   v
clipboard + Cmd-V into the frontmost app, clipboard restored
```

### Silence detection

Auto-stop uses **Silero VAD**, a small neural voice-activity detector, not a
volume threshold. The difference matters:

| Input | Volume gate | Silero |
|---|---|---|
| speech | speech | speech |
| true silence | silence | silence |
| fan / AC noise | **speech** ✗ | silence |
| 60 Hz hum | **speech** ✗ | silence |

With a fan running, a volume gate measures *zero* silence after an utterance and
records until the hard cap. `--no-vad` reverts to that behaviour if you want to
see it.

Silence before any speech is treated differently from silence within an
utterance: a stray keypress gives up after 6 s, while a mid-sentence pause gets
1.2 s. Silence is also never sent to Whisper, because handing it an empty
recording is the main trigger for hallucinated repetition loops.

### Long-form streaming

`--stream` cuts a segment at every natural pause, transcribes it, and pastes it
while you keep talking.

```
seg 1:  3.4s audio, 1.00s decode -> First sentence about the BigQuery pipeline.
seg 2:  3.3s audio, 1.02s decode -> Second sentence about the Alteryx workflow.
seg 3:  3.2s audio, 1.01s decode -> And the third one about gamma exposure.
```

Recording ends after 2.5 s of silence rather than 1.2 s, so an ordinary pause
between sentences does not stop you.

<details>
<summary><b>Why not LocalAgreement, the standard streaming-Whisper algorithm?</b></summary>

[ufal/whisper_streaming](https://github.com/ufal/whisper_streaming) is the
canonical approach: re-transcribe a growing buffer every second and commit the
word prefix that two consecutive hypotheses agree on. It was measured on the
author's hardware and rejected.

| | LocalAgreement-2 | pause segmentation |
|---|---|---|
| decode per step | 2.1 to 2.5 s (`large-v3-turbo`, word timestamps required) | 1.0 s per segment |
| keeps up at 1 s steps? | **no** | n/a |
| emitted text revised? | tentative tail can be | **never** |
| implementation | ~150 lines of hypothesis-buffer state | ~40 lines |

Word timestamps roughly double decode cost, and MLX pays a fixed 30-second
encoder cost per call regardless of buffer length, so a once-per-second loop
cannot keep up. Dropping to `small.en` would fit but costs the jargon accuracy
that `vocab.txt` exists to protect.

The deciding constraint is that swor pastes into a live text field. Pasted text
cannot be retracted, so an approach whose output is final by construction beats
one that is append-only only when implemented perfectly.

Handy and VoiceInk reach the same conclusion from the other direction: both run
real streaming models but keep tentative text in an overlay and paste exactly
once.

**Known rough edge:** each segment is decoded independently, so Whisper treats
it as a complete utterance. It adds a period and capitalises the next segment,
which reads slightly choppier than batch. Committed text is carried into the
next segment's `initial_prompt`, capped at 200 characters, to soften this.

</details>

<details>
<summary><b>How the floating bar avoids stealing focus</b></summary>

Most tools in this space show a bottom-centre floating pill on a
non-activating `NSPanel`. The first version in swor did exactly that, and the
panel rendered correctly, but ordering it front on every show
(`orderFrontRegardless()`, called each time recording started) **activated the
process**. That took focus from the app being typed into and broke the paste.
It still happened with `LSUIElement`, a signed bundle,
`NSApplicationActivationPolicyProhibited`, and reactivating the previous app
afterwards.

The fix: the panel is ordered onto the screen **exactly once**, at zero
opacity, right after the daemon starts and before any recording happens. From
then on, showing and hiding the bar only changes its `alphaValue`.
`orderFrontRegardless()` is never called again for the life of the process.

| | Frontmost app during recording | Process activated |
|---|---|---|
| order-front on every show *(first attempt)* | becomes swor | yes |
| order-front once, alpha-toggle after *(current)* | unchanged | no |

The author checked this by running a multi-sentence `--stream` session while
watching `NSWorkspace.frontmostApplication()` and `NSApplication.isActive`,
including app and space switches.

</details>

## Configuration reference

### Files

Everything lives in `~/.swor` (override with `SWOR_HOME`). All files are optional.

| File | Purpose |
|---|---|
| `vocab.txt` | One line of jargon, fed to Whisper as `initial_prompt` |
| `replacements.json` | `{"heard": "meant"}` fix-ups applied before pasting |
| `apps.json` | `{"Slack": {"enter": true}}` per-app send behaviour |
| `history.jsonl` | Transcript log, read by `--review` |
| `swor.log` | Service output, when installed with `--service` |
| `swor.lock` | Single-instance lock, released automatically |

Tuning constants (pause thresholds, segment lengths, VAD sensitivity) sit at the
top of [`swor.py`](swor.py) with comments explaining each value.

### Environment variables

All optional. No secrets are needed.

| Variable | Used by | Purpose |
|---|---|---|
| `SWOR_HOME` | `swor.py` | Config and history directory, default `~/.swor` |
| `SWOR_PYTHON` | `swor.sh`, `install.sh` | Interpreter to run swor with, default `/usr/bin/python3` |
| `HF_HUB_OFFLINE` | `huggingface_hub` | Set to `1` to skip the Hub check once the model is cached |

## Tech stack

- **Python 3.9+**, one script: [`swor.py`](swor.py)
- **[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)** running `whisper-large-v3-turbo` on the Apple Silicon GPU
- **[openai-whisper](https://github.com/openai/whisper)** as the CPU fallback
- **[Silero VAD](https://github.com/snakers4/silero-vad)** on PyTorch for speech detection
- **sounddevice** (PortAudio) for mic capture, **numpy** for audio buffers
- **[pynput](https://github.com/moses-palmer/pynput)** for the global hotkey
- **PyObjC / AppKit** for the menu bar item, floating bar and clipboard snapshot
- **osascript / System Events** for Cmd-V and Return, **launchd** for the login service

## Project structure

```
swor/
├── swor.py            # the whole app: hotkey, recording, VAD, Whisper, paste, UI
├── swor.sh            # launcher; resolves symlinks, honours SWOR_PYTHON
├── install.sh         # installs the `swor` command, optional launchd service, uninstall
├── build_app.sh       # builds swor.app so Accessibility attaches to swor, not Python
├── requirements.txt   # Python dependencies
└── LICENSE
```

## Troubleshooting

**The hotkey does nothing.**
Accessibility is not granted, or was granted after the process started. Add the
right app (see [above](#grant-accessibility-required-for-the-hotkey)) and restart
swor. If you toggled the grant while swor was running, macOS does not apply it
retroactively.

**`swor is already running`.**
One instance owns the hotkey; two would paste twice. Stop the old one:

```bash
pkill -f swor.py && swor
```

**Text pastes twice.**
Two instances were running. The lock above prevents this; if you see it, check
`ps aux | grep swor.py`.

**Text arrives underlined.**
Something else is dictating. Most likely Apple's own dictation, triggered by an
F-key binding (F5 is the Dictation key). Underlined text is *provisional*
composition text, which swor never produces.

**Gibberish, or one word repeated many times.**
A Whisper hallucination loop, triggered by silence or noise reaching the
decoder. swor guards against this in three layers (decoder settings, repetition
collapsing, and discarding degenerate output), so it should not reach your
cursor. If it does, please open an issue with the offending text.

**It records but nothing is transcribed.**
Check the mic: `swor --list-devices`, then `swor --device N`. Confirm the model
works at all with `swor --mode once`, which needs no Accessibility grant.

**Service will not start.**

```bash
tail -30 ~/.swor/swor.log
launchctl list | grep swor
launchctl kickstart -k gui/$(id -u)/sh.swor.agent
```

## Contributing

Issues and pull requests welcome. The tool is deliberately one readable file.

If you are reporting a transcription problem, include the output of
`swor --review 5` with anything private removed, plus your macOS and Python
versions.

## Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper): the speech model
- [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper): Apple Silicon GPU inference
- [Silero VAD](https://github.com/snakers4/silero-vad): voice activity detection
- [pynput](https://github.com/moses-palmer/pynput): global hotkeys
- [ufal/whisper_streaming](https://github.com/ufal/whisper_streaming): the streaming research this project measured itself against
- [Handy](https://github.com/cjpais/Handy) and [VoiceInk](https://github.com/Beingpax/VoiceInk): open-source dictation apps whose design decisions informed several here

## License

[MIT](LICENSE), copyright (c) 2026 Nitesh Thapa.
