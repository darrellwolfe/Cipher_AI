import io
import json
import os
import queue
import sys
import unittest
from email.message import Message as EmailMessage
from types import SimpleNamespace
import wave
from urllib.error import HTTPError
from urllib.request import Request
from unittest.mock import patch

import gui
import voice


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.content


class VoiceTests(unittest.TestCase):
    def test_http_errors_identify_provider_operation_and_safe_detail(self):
        request = Request("https://api.deepgram.com/v1/speak")
        error = HTTPError(
            request.full_url,
            404,
            "Not Found",
            EmailMessage(),
            io.BytesIO(b'{"err_msg":"invalid model"}'),
        )
        with patch.object(voice, "urlopen", side_effect=error):
            with self.assertRaisesRegex(
                voice.VoiceError,
                "Deepgram speech generation failed with HTTP 404. invalid model",
            ):
                voice._request_bytes(request, "Deepgram speech generation")

    def test_gui_output_writer_queues_streamed_text(self):
        events = queue.Queue()
        writer = gui.QueueWriter(events)

        self.assertEqual(writer.write("Hello "), 6)
        self.assertEqual(writer.write("there."), 6)
        self.assertEqual(events.get_nowait(), ("append", "Hello "))
        self.assertEqual(events.get_nowait(), ("append", "there."))

    def test_wav_payload_is_mono_16khz_pcm(self):
        payload = voice._wav_bytes(b"\x00\x00" * 8000)
        with wave.open(io.BytesIO(payload), "rb") as wav_file:
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertEqual(wav_file.getframerate(), 16000)
            self.assertEqual(wav_file.getsampwidth(), 2)

    def test_playback_stream_writes_wav_pcm_to_output(self):
        pcm = b"\x01\x00\x02\x00"
        payload = voice._wav_bytes(pcm)
        outputs = []

        class FakeOutputStream:
            def __init__(self, samplerate, channels, dtype, callback):
                self.output = bytearray(len(pcm))
                outputs.append(self.output)
                self.callback = callback

            def __enter__(self):
                self.callback(memoryview(self.output), 2, None, None)
                return self

            def __exit__(self, *_args):
                return False

            def abort(self):
                pass

        fake_sounddevice = SimpleNamespace(
            RawOutputStream=FakeOutputStream,
            PortAudioError=RuntimeError,
        )
        with patch.dict(sys.modules, {"sounddevice": fake_sounddevice}):
            interrupted = voice.play_audio_interruptibly(payload, lambda: False)

        self.assertFalse(interrupted)
        self.assertEqual(bytes(outputs[0]), pcm)

    def test_voice_mode_requires_deepgram_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                voice.VoiceError, "DEEPGRAM_API_KEY"
            ):
                voice.validate_credentials()

    def test_transcribe_audio_sends_wav_and_returns_transcript(self):
        with patch.dict(os.environ, {"DEEPGRAM_API_KEY": "test-key"}), patch.object(
            voice,
            "urlopen",
            return_value=FakeResponse(
                json.dumps(
                    {
                        "results": {
                            "channels": [
                                {
                                    "alternatives": [
                                        {"transcript": "Find my notes"}
                                    ]
                                }
                            ]
                        }
                    }
                ).encode()
            ),
        ) as request:
            transcript = voice.transcribe_audio(b"wav-data")

        self.assertEqual(transcript, "Find my notes")
        sent_request = request.call_args.args[0]
        self.assertEqual(sent_request.get_header("Authorization"), "Token test-key")
        self.assertEqual(sent_request.get_header("Content-type"), "audio/wav")
        self.assertIn("model=nova-3", sent_request.full_url)

    def test_synthesize_speech_uses_deepgram_default_voice_and_wav(self):
        with patch.dict(
            os.environ,
            {"DEEPGRAM_API_KEY": "test-key"},
            clear=True,
        ), patch.object(
            voice, "urlopen", return_value=FakeResponse(b"RIFF-test-audio")
        ) as request:
            audio = voice.synthesize_speech("Hello.")

        self.assertTrue(audio.startswith(b"RIFF"))
        speech_request = request.call_args.args[0]
        self.assertEqual(
            speech_request.full_url,
            "https://api.deepgram.com/v1/speak?encoding=linear16&container=wav",
        )
        self.assertEqual(speech_request.get_header("Authorization"), "Token test-key")
        self.assertEqual(
            json.loads(speech_request.data),
            {"text": "Hello."},
        )


if __name__ == "__main__":
    unittest.main()
