"""Windows push-to-talk adapters using Deepgram for transcription and speech."""

from __future__ import annotations

import ctypes
import io
import json
import os
import sys
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

SAMPLE_RATE = 16000
MAX_RECORDING_SECONDS = 30
REQUEST_TIMEOUT_SECONDS = 60
DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"
DEEPGRAM_TTS_URL = "https://api.deepgram.com/v1/speak"


class VoiceError(Exception):
    """A clear, user-facing voice input or output failure."""


def load_local_environment(path: Path | None = None) -> None:
    """Load simple KEY=VALUE entries from voice.env or .env."""
    if path is None:
        project_dir = Path(__file__).parent
        paths = (project_dir / "voice.env", project_dir / ".env")
    else:
        paths = (path,)

    for env_path in paths:
        if not env_path.exists():
            continue
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise VoiceError(
                f"Could not read local environment file '{env_path}'."
            ) from exc

        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip()
            if value[:1] in {"'", '"'} and value[-1:] == value[:1]:
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


def _api_key(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise VoiceError(f"Set {name} in your environment or local voice.env file.")
    return value


def validate_credentials() -> None:
    if not os.environ.get("DEEPGRAM_API_KEY", "").strip():
        raise VoiceError(
            "Set DEEPGRAM_API_KEY in your environment or local voice.env file."
        )


def _http_error_detail(exc: HTTPError) -> str:
    try:
        payload = json.loads(exc.read())
    except (json.JSONDecodeError, OSError):
        return ""
    if not isinstance(payload, dict):
        return ""

    detail = payload.get("detail")
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("status")
    if isinstance(detail, str):
        return detail
    for key in ("err_msg", "message", "error"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    return ""


def _request_bytes(request: Request, operation: str) -> bytes:
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.read()
    except HTTPError as exc:
        detail = _http_error_detail(exc)
        explanation = f" {detail}" if detail else ""
        raise VoiceError(
            f"{operation} failed with HTTP {exc.code}.{explanation} "
            "Check the API key, account access, and voice configuration."
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise VoiceError(f"Could not reach the voice service: {exc}") from exc


def _wav_bytes(pcm_audio: bytes) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm_audio)
    return output.getvalue()


def _space_is_down() -> bool:
    if sys.platform != "win32":
        raise VoiceError("Push-to-talk is currently supported on Windows only.")
    return bool(ctypes.windll.user32.GetAsyncKeyState(0x20) & 0x8000)


def capture_while_pressed(is_pressed: Callable[[], bool]) -> bytes:
    """Record mono 16 kHz audio while the provided push-to-talk control is held."""
    try:
        import sounddevice
    except ImportError as exc:
        raise VoiceError(
            "Audio support is not installed. Run 'python -m pip install -r requirements.txt'."
        ) from exc

    chunks: list[bytes] = []
    callback_errors: list[str] = []

    def collect_audio(
        indata: memoryview,
        _frames: int,
        _time_info: object,
        status: object,
    ) -> None:
        if status:
            callback_errors.append(str(status))
        chunks.append(bytes(indata))

    try:
        with sounddevice.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            callback=collect_audio,
        ):
            start_time = time.monotonic()
            while (
                is_pressed()
                and time.monotonic() - start_time < MAX_RECORDING_SECONDS
            ):
                time.sleep(0.01)
    except sounddevice.PortAudioError as exc:
        raise VoiceError(
            f"Could not record from the microphone: {exc}. Check your input device."
        ) from exc

    if callback_errors:
        raise VoiceError(f"Audio capture reported a problem: {callback_errors[0]}")
    pcm_audio = b"".join(chunks)
    if len(pcm_audio) < SAMPLE_RATE:
        raise VoiceError("That recording was too short. Hold SPACE and try again.")
    return _wav_bytes(pcm_audio)


def capture_push_to_talk(wait_for_press: bool = True) -> bytes:
    """Record audio while Space is held, for the terminal interface."""
    if wait_for_press:
        print("Hold SPACE to talk.")
        while not _space_is_down():
            time.sleep(0.01)
    return capture_while_pressed(_space_is_down)


def transcribe_audio(audio: bytes) -> str:
    """Transcribe a WAV recording with Deepgram's prerecorded-audio endpoint."""
    query = urlencode({"model": "nova-3", "smart_format": "true"})
    request = Request(
        f"{DEEPGRAM_URL}?{query}",
        data=audio,
        headers={
            "Authorization": f"Token {_api_key('DEEPGRAM_API_KEY')}",
            "Content-Type": "audio/wav",
        },
        method="POST",
    )
    try:
        result = json.loads(_request_bytes(request, "Deepgram transcription"))
        transcript = result["results"]["channels"][0]["alternatives"][0]["transcript"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise VoiceError("Deepgram returned an invalid or empty transcription response.") from exc

    if not isinstance(transcript, str) or not transcript.strip():
        raise VoiceError("I didn't catch that. Hold SPACE and try speaking again.")
    return transcript.strip()


def synthesize_speech(text: str) -> bytes:
    """Create WAV speech using Deepgram's default voice."""
    request = Request(
        f"{DEEPGRAM_TTS_URL}?{urlencode({'encoding': 'linear16', 'container': 'wav'})}",
        data=json.dumps({"text": text}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Token {_api_key('DEEPGRAM_API_KEY')}",
        },
        method="POST",
    )
    audio = _request_bytes(request, "Deepgram speech generation")
    if not audio.startswith(b"RIFF"):
        raise VoiceError("Deepgram returned audio in an unexpected format.")
    return audio


def _read_pcm_wav(audio: bytes) -> tuple[bytes, int, int]:
    try:
        with wave.open(io.BytesIO(audio), "rb") as wav_file:
            if wav_file.getcomptype() != "NONE" or wav_file.getsampwidth() != 2:
                raise VoiceError("Deepgram returned WAV audio that is not 16-bit PCM.")
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            pcm = wav_file.readframes(wav_file.getnframes())
    except (wave.Error, EOFError) as exc:
        raise VoiceError("Deepgram returned an invalid WAV audio file.") from exc

    if not pcm or channels < 1 or sample_rate < 1:
        raise VoiceError("Deepgram returned an empty WAV audio file.")
    return pcm, sample_rate, channels


def play_audio_interruptibly(
    audio: bytes,
    interrupted: Callable[[], bool] | None = None,
) -> bool:
    """Play WAV audio; return True if the push-to-talk control interrupts it."""
    if sys.platform != "win32":
        raise VoiceError("Audio playback is currently supported on Windows only.")
    try:
        import sounddevice
    except ImportError as exc:
        raise VoiceError(
            "Audio support is not installed. Run 'python -m pip install -r requirements.txt'."
        ) from exc

    if interrupted is None:
        interrupted = _space_is_down

    pcm, sample_rate, channels = _read_pcm_wav(audio)
    frame_width = channels * 2
    offset = 0
    finished = threading.Event()
    callback_errors: list[str] = []

    def render_audio(
        outdata: memoryview,
        frames: int,
        _time_info: object,
        status: object,
    ) -> None:
        nonlocal offset
        if status:
            callback_errors.append(str(status))
        byte_count = frames * frame_width
        chunk = pcm[offset : offset + byte_count]
        outdata[: len(chunk)] = chunk
        if len(chunk) < len(outdata):
            outdata[len(chunk) :] = b"\x00" * (len(outdata) - len(chunk))
        offset += len(chunk)
        if offset >= len(pcm):
            finished.set()

    try:
        with sounddevice.RawOutputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="int16",
            callback=render_audio,
        ) as stream:
            while not finished.wait(0.01):
                if interrupted():
                    stream.abort()
                    return True
        if callback_errors:
            raise VoiceError(f"Audio playback reported a problem: {callback_errors[0]}")
        return False
    except sounddevice.PortAudioError as exc:
        raise VoiceError(
            f"Could not play audio on the default output device: {exc}. "
            "Check Windows sound output settings."
        ) from exc
