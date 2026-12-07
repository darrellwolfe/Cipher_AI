# Cipher

## Purpose

Cipher is a personal assistant for helping me organize my thoughts, brainstorm fiction, and keep my personal life on track. It should be warm but brief.

## User and boundaries

- For one user: me.
- Ask before doing anything on my machine. Task and notes tools are read-only; memory changes must ask first.
- Only respond when I start a conversation; do not proactively contact me.

## Stack and interaction

- Python, with a small, dependency-free harness.
- Use a free, open-source model locally; keep the model-provider call behind a small seam.
- Laptop only.
- Build and verify text conversation first. Push-to-talk voice must reuse the same agent core; do not add open-mic yet.
- Use Deepgram for speech recognition and speech output, with the API's default TTS voice.

## Build status

- Tier 0: interview complete.
- Tier 1: text conversation loop, verified with local Ollama and `qwen2.5:7b`.
- Tier 2: tool registry and read-only local tools for tasks and notes, live-verified.
- Tier 3: GUI and push-to-talk interfaces reuse the shared agent core; user confirmed a successful live spoken turn with audible playback.
- Tier 4: persistent memory and confirmation-gated tools implemented; automated checks pass, user workflow verification pending.
- Later tiers must wait until the current tier works independently.
