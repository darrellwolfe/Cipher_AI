import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import assistant


class ChatHandler(BaseHTTPRequestHandler):
    request_payload = None

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        type(self).request_payload = json.loads(self.rfile.read(size))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for event in (
            {"message": {"content": "Hello "}, "done": False},
            {"message": {"content": "there."}, "done": True},
        ):
            self.wfile.write(json.dumps(event).encode("utf-8") + b"\n")
            self.wfile.flush()

    def log_message(self, format, *args):
        pass


class AssistantTests(unittest.TestCase):
    def test_streams_reply_and_sends_system_prompt_and_full_history(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

        endpoint = f"http://127.0.0.1:{server.server_port}/api/chat"
        tokens = []
        history = [
            {"role": "user", "content": "My character is called Rowan."},
            {"role": "assistant", "content": "Got it."},
            {"role": "user", "content": "What was my character's name?"},
        ]
        with patch.object(assistant, "OLLAMA_CHAT_URL", endpoint), patch.dict(
            os.environ, {"CIPHER_MODEL": "test-model"}
        ):
            reply = assistant.stream_reply(history, tokens.append)

        self.assertEqual(reply, "Hello there.")
        self.assertEqual(tokens, ["Hello ", "there."])
        payload = ChatHandler.request_payload
        self.assertEqual(payload["model"], "test-model")
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][1:], history)

    def test_retains_successful_turns_but_not_failed_turns(self):
        received_histories = []
        responses = iter([assistant.ProviderError("temporary failure"), "Recovered reply"])

        def provider(messages, write_token):
            received_histories.append(list(messages))
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            write_token(response)
            return response

        user_inputs = iter(["failed question", "successful question", "exit"])
        output = io.StringIO()
        assistant.run_chat(lambda _prompt: next(user_inputs), output, provider)

        self.assertEqual(
            received_histories,
            [
                [{"role": "user", "content": "failed question"}],
                [{"role": "user", "content": "successful question"}],
            ],
        )
        self.assertIn("[Model unavailable: temporary failure]", output.getvalue())
        self.assertIn("Recovered reply", output.getvalue())

    def test_keeps_prior_turns_in_session_history(self):
        received_histories = []

        def provider(messages, write_token):
            received_histories.append(list(messages))
            reply = f"reply {len(received_histories)}"
            write_token(reply)
            return reply

        user_inputs = iter(["first", "second", "third", "exit"])
        assistant.run_chat(lambda _prompt: next(user_inputs), io.StringIO(), provider)

        self.assertEqual(len(received_histories[2]), 5)
        self.assertEqual(received_histories[2][0], {"role": "user", "content": "first"})
        self.assertEqual(received_histories[2][2], {"role": "user", "content": "second"})
        self.assertEqual(received_histories[2][4], {"role": "user", "content": "third"})

    def test_registry_reads_tasks_and_rejects_bad_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            tasks_path = os.path.join(directory, "tasks.json")
            with open(tasks_path, "w", encoding="utf-8") as file:
                json.dump({"tasks": [{"text": "Draft chapter"}]}, file)

            with patch.dict(os.environ, {"CIPHER_TASKS_FILE": tasks_path}):
                result = assistant.DEFAULT_TOOL_REGISTRY.execute("list_tasks", {})

        self.assertEqual(result, {"tasks": [{"text": "Draft chapter"}]})
        with self.assertRaises(assistant.ToolError):
            assistant.DEFAULT_TOOL_REGISTRY.execute("search_notes", {})
        with self.assertRaises(assistant.ToolError):
            assistant.search_notes({"query": 42})
        with self.assertRaises(assistant.ToolError):
            assistant.search_notes({"query": "Rowan", "limit": True})

    def test_tool_failure_is_returned_to_the_model_and_loop_continues(self):
        tool_path = os.path.join(tempfile.gettempdir(), "cipher-missing-notes")
        received_histories = []

        def provider(messages, write_token):
            received_histories.append(list(messages))
            if len(received_histories) == 1:
                return assistant.ProviderResult(
                    reply="",
                    tool_calls=(
                        {
                            "id": "call-1",
                            "function": {
                                "name": "missing_tool",
                                "arguments": {},
                            },
                        },
                    ),
                )
            write_token("I could not find that in the notes.")
            return assistant.ProviderResult(reply="I could not find that in the notes.")

        with patch.dict(
            os.environ,
            {"CIPHER_NOTES_DIR": tool_path},
        ):
            output = io.StringIO()
            user_inputs = iter(["Find Rowan", "exit"])
            assistant.run_chat(
                lambda _prompt: next(user_inputs),
                output,
                provider,
            )

        self.assertEqual(received_histories[1][-1]["role"], "tool")
        self.assertIn("Unknown tool", received_histories[1][-1]["content"])
        self.assertIn("I could not find", output.getvalue())


if __name__ == "__main__":
    unittest.main()
