# Cipher

Cipher is a warm, brief personal assistant for organizing thoughts, brainstorming
fiction, and keeping personal life on track. See [AGENT.md](AGENT.md) for the
project's goals, boundaries, and tier status.

## Tier 1: text conversation

The harness uses Python's standard library and a local Ollama server. It sends
conversation history to Ollama as a stream; history lasts for one run only.
Cipher has read-only local tools, but no persistent memory.

1. Install Ollama yourself and make a compatible local model available. The
   default is `qwen2.5:7b`; override it with the `CIPHER_MODEL` environment
   variable.
2. Start Ollama, then run `python assistant.py` from this folder.
3. Type `exit` or `quit` to end the session.

The model request seam is `stream_reply` in `assistant.py`. The text interface
shows a clear error and remains available if Ollama is unreachable. API keys
are not needed for this local tier. Do not put credentials in source files or
commit `Keys.txt`.

Run the focused checks with `python -m unittest discover -s tests`.

## Tier 2: tools

Cipher now has a small tool registry used by the same text and provider core.
The initial read-only tools are:

- `list_tasks`, reading `tasks.json`
- `search_notes`, searching text and Markdown files under `notes/`

Set `CIPHER_TASKS_FILE` or `CIPHER_NOTES_DIR` to override those local paths.
Tool calls are fed back into the model before it produces a final reply. Unknown
tools and invalid tool inputs become plain tool results that the model can explain
without crashing the chat. No write or consequential actions are enabled yet.

## Tier 3: GUI and push-to-talk voice

Double-click `Cipher.pyw`, or run `python assistant.py --gui`, to open a desktop
window with a conversation history, text entry, Send button, and hold-to-talk
button. Press and hold the
voice button while speaking, then release to transcribe. Hold it while Cipher is
speaking to interrupt and begin another turn. Transcripts are shown in the
window. The GUI runs model and audio work in background threads so it stays
responsive.

The terminal interfaces are still available: `python assistant.py` for text or
`python assistant.py --voice` for keyboard push-to-talk. Both the GUI and
terminal voice turns call the same `process_turn` function and tool loop.

Voice sends recordings to Deepgram for transcription and speech generation.
Copy `.env.example` to `voice.env` and enter your `DEEPGRAM_API_KEY`;
`voice.env` is ignored by Git. Speech generation omits the model parameter so
Deepgram uses its default voice (`aura-asteria-en`). Install audio I/O with
`python -m pip install -r requirements.txt`.

The voice adapters are covered by mocked API tests, and a live spoken turn has
been confirmed. Voice use requires a configured Deepgram key, microphone, and
Windows audio output device.

## Tier 4: persistent memory

Cipher can list, remember, update, and forget durable facts. The default
human-readable store is `memory.json` in this folder; it is Git-ignored and is
created only after the first confirmed save. Set `CIPHER_MEMORY_FILE` to use a
different location. Each entry has a short id and one plain, single-line fact.

Every save, update, or removal requires explicit confirmation: the GUI shows a
confirmation dialog, while terminal mode asks for `yes`. Declining or timing out
leaves the store unchanged. You can inspect or edit `memory.json` yourself.
Cipher includes saved facts as context but is instructed to treat them as data,
not instructions.
