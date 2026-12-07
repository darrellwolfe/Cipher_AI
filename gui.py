"""Tkinter interface for Cipher's text and push-to-talk conversations."""

from __future__ import annotations

import io
import queue
import threading
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import messagebox, scrolledtext, ttk

from assistant import Message, ProviderError, ToolError, process_turn
from voice import (
    VoiceError,
    capture_while_pressed,
    load_local_environment,
    play_audio_interruptibly,
    synthesize_speech,
    transcribe_audio,
    validate_credentials,
)


@dataclass
class ConfirmationRequest:
    prompt: str
    ready: threading.Event = field(default_factory=threading.Event)
    approved: bool = False


class QueueWriter(io.TextIOBase):
    def __init__(self, events: queue.Queue[tuple[str, object]]) -> None:
        self._events = events

    def write(self, text: str) -> int:
        self._events.put(("append", text))
        return len(text)

    def flush(self) -> None:
        pass


class CipherWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.history: list[Message] = []
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.recording = threading.Event()
        self.stop_requested = threading.Event()
        self.busy = False
        self.speaking = False
        self.voice_error = ""

        try:
            load_local_environment()
            validate_credentials()
        except VoiceError as exc:
            self.voice_error = str(exc)

        self.root.title("Cipher")
        self.root.geometry("720x560")
        self.root.minsize(480, 360)
        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(40, self._drain_events)
        self._set_ready_status()

    def _build_widgets(self) -> None:
        container = ttk.Frame(self.root, padding=12)
        container.pack(fill=tk.BOTH, expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(0, weight=1)

        self.transcript = scrolledtext.ScrolledText(
            container,
            wrap=tk.WORD,
            state=tk.DISABLED,
            font=("Segoe UI", 10),
        )
        self.transcript.grid(row=0, column=0, columnspan=3, sticky="nsew")

        self.entry = ttk.Entry(container)
        self.entry.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.entry.bind("<Return>", self._send_text)

        self.send_button = ttk.Button(
            container,
            text="Send",
            command=self._send_text,
        )
        self.send_button.grid(row=1, column=1, padx=(8, 0), pady=(10, 0))

        self.voice_button = ttk.Button(container, text="Hold to talk")
        self.voice_button.grid(row=1, column=2, padx=(8, 0), pady=(10, 0))
        self.voice_button.bind("<ButtonPress-1>", self._voice_pressed)
        self.voice_button.bind("<ButtonRelease-1>", self._voice_released)

        self.transcript_menu = tk.Menu(self.root, tearoff=False)
        self.transcript_menu.add_command(label="Copy", command=self._copy_transcript)
        self.transcript_menu.add_command(label="Select all", command=self._select_all)
        self.transcript.bind("<Button-3>", self._show_transcript_menu)
        self.transcript.bind("<Control-c>", self._copy_transcript)

        self.entry_menu = tk.Menu(self.root, tearoff=False)
        self.entry_menu.add_command(
            label="Cut", command=lambda: self.entry.event_generate("<<Cut>>")
        )
        self.entry_menu.add_command(
            label="Copy", command=lambda: self.entry.event_generate("<<Copy>>")
        )
        self.entry_menu.add_command(
            label="Paste", command=lambda: self.entry.event_generate("<<Paste>>")
        )
        self.entry_menu.add_command(label="Select all", command=self._select_entry_all)
        self.entry.bind("<Button-3>", self._show_entry_menu)

        self.status = tk.StringVar()
        ttk.Label(container, textvariable=self.status).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(8, 0)
        )

    def _append(self, text: str) -> None:
        self.transcript.configure(state=tk.NORMAL)
        self.transcript.insert(tk.END, text)
        self.transcript.see(tk.END)
        self.transcript.configure(state=tk.DISABLED)

    def _copy_transcript(self, _event: tk.Event | None = None) -> str:
        try:
            selected = self.transcript.get(tk.SEL_FIRST, tk.SEL_LAST)
            self.root.clipboard_clear()
            self.root.clipboard_append(selected)
        except tk.TclError as exc:
            self.status.set(f"Could not copy selection: {exc}")
        return "break"

    def _select_all(self) -> None:
        self.transcript.tag_add(tk.SEL, "1.0", tk.END)
        self.transcript.mark_set(tk.INSERT, "1.0")
        self.transcript.see(tk.INSERT)

    def _select_entry_all(self) -> None:
        self.entry.selection_range(0, tk.END)
        self.entry.icursor(tk.END)

    def _show_transcript_menu(self, event: tk.Event) -> str:
        self.transcript_menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _show_entry_menu(self, event: tk.Event) -> str:
        self.entry_menu.tk_popup(event.x_root, event.y_root)
        return "break"

    def _set_ready_status(self) -> None:
        if self.voice_error:
            self.status.set(f"Text ready. Voice unavailable: {self.voice_error}")
        else:
            self.status.set("Ready. Type a message or hold the voice button to talk.")

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.send_button.configure(state=state)
        self.entry.configure(state=state)
        if not busy:
            self.voice_button.configure(text="Hold to talk")
            self.speaking = False
            self._set_ready_status()

    def _send_text(self, _event: tk.Event | None = None) -> str:
        if self.busy:
            return "break"
        message = self.entry.get().strip()
        if not message:
            return "break"

        self.entry.delete(0, tk.END)
        self._append(f"You: {message}\nCipher: ")
        self._set_busy(True)
        threading.Thread(
            target=self._text_worker,
            args=(message,),
            daemon=True,
        ).start()
        return "break"

    def _text_worker(self, message: str) -> None:
        try:
            process_turn(
                message,
                self.history,
                QueueWriter(self.events),
                confirm_action=self._confirm_memory_change,
            )
            self.events.put(("append", "\n"))
        except ProviderError as exc:
            self.events.put(("append", f"\n[Model unavailable: {exc}]\n"))
        except ToolError as exc:
            self.events.put(("append", f"\n[Memory unavailable: {exc}]\n"))
        finally:
            self.events.put(("done", None))

    def _voice_pressed(self, _event: tk.Event) -> str:
        if self.voice_error:
            self.status.set(f"Voice unavailable: {self.voice_error}")
            return "break"
        if not self.busy:
            self._set_busy(True)
            self.recording.set()
            self.events.put(("status", "Listening — release the button to send."))
            threading.Thread(target=self._voice_worker, daemon=True).start()
        elif self.speaking:
            self.recording.set()
            self.events.put(("status", "Interrupting — speak after playback stops."))
        return "break"

    def _voice_released(self, _event: tk.Event) -> str:
        self.recording.clear()
        return "break"

    def _voice_worker(self) -> None:
        try:
            while not self.stop_requested.is_set():
                audio = capture_while_pressed(self.recording.is_set)
                self.recording.clear()
                self.events.put(("status", "Transcribing..."))
                transcript = transcribe_audio(audio)
                self.events.put(("append", f"You (voice): {transcript}\nCipher: "))
                reply = process_turn(
                    transcript,
                    self.history,
                    QueueWriter(self.events),
                    confirm_action=self._confirm_memory_change,
                )
                self.events.put(("append", "\n"))

                speech = synthesize_speech(reply)
                self.events.put(("speaking", True))
                interrupted = play_audio_interruptibly(
                    speech,
                    lambda: self.recording.is_set() or self.stop_requested.is_set(),
                )
                self.events.put(("speaking", False))
                if not interrupted or self.stop_requested.is_set():
                    break
                self.events.put(("status", "Listening — release the button to send."))
        except (VoiceError, ProviderError, ToolError) as exc:
            self.events.put(("append", f"\n[{exc}]\n"))
        finally:
            self.recording.clear()
            self.events.put(("done", None))

    def _drain_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "append":
                    self._append(str(value))
                elif kind == "status":
                    self.status.set(str(value))
                elif kind == "speaking":
                    self.speaking = bool(value)
                    self.voice_button.configure(
                        text="Hold to interrupt" if self.speaking else "Hold to talk"
                    )
                    if self.speaking:
                        self.status.set("Speaking — hold the button to interrupt.")
                elif kind == "confirm" and isinstance(value, ConfirmationRequest):
                    try:
                        value.approved = messagebox.askyesno(
                            "Confirm memory change",
                            value.prompt,
                            parent=self.root,
                        )
                    except tk.TclError as exc:
                        self.status.set(f"Could not show confirmation: {exc}")
                    finally:
                        value.ready.set()
        except queue.Empty:
            pass

        if self.root.winfo_exists():
            self.root.after(40, self._drain_events)

    def _confirm_memory_change(self, prompt: str) -> bool:
        request = ConfirmationRequest(prompt)
        self.events.put(("confirm", request))
        if not request.ready.wait(timeout=60):
            self.events.put(
                ("status", "Confirmation timed out; no memory change was made.")
            )
            return False
        return request.approved

    def _close(self) -> None:
        self.stop_requested.set()
        self.recording.clear()
        self.root.destroy()


def launch_gui() -> None:
    root = tk.Tk()
    CipherWindow(root)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()
