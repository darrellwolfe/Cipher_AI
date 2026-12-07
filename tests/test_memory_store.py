import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import assistant
from memory_store import MemoryStoreError, add_fact, read_facts, remove_fact, update_fact


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.memory_file = Path(self.temp_dir.name) / "memory.json"
        self.environment = patch.dict(
            os.environ,
            {"CIPHER_MEMORY_FILE": str(self.memory_file)},
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_confirmed_add_update_and_remove_persist_as_plain_json(self):
        self.assertEqual(read_facts(), [])
        first = add_fact("favorite_color", "The user likes blue.")
        self.assertEqual(first, {"id": "favorite_color", "fact": "The user likes blue."})
        updated = update_fact("favorite_color", "The user likes green.")
        self.assertEqual(updated["fact"], "The user likes green.")
        self.assertEqual(read_facts(), [updated])
        removed = remove_fact("favorite_color")
        self.assertEqual(removed, updated)
        self.assertEqual(read_facts(), [])
        self.assertEqual(json.loads(self.memory_file.read_text())["facts"], [])

    def test_invalid_facts_are_rejected_without_writing(self):
        with self.assertRaises(MemoryStoreError):
            add_fact("../unsafe", "A fact.")
        with self.assertRaises(MemoryStoreError):
            add_fact("multiline", "First line\nSecond line")
        self.assertFalse(self.memory_file.exists())

    def test_memory_mutations_require_confirmation_and_use_confirmation_text(self):
        arguments = {
            "id": "favorite_color",
            "fact": "The user likes blue.",
        }
        with self.assertRaisesRegex(assistant.ToolError, "requires explicit"):
            assistant.DEFAULT_TOOL_REGISTRY.execute("remember_fact", arguments)
        self.assertFalse(self.memory_file.exists())

        prompts = []
        with self.assertRaisesRegex(assistant.ToolError, "Confirmation was not granted"):
            assistant.DEFAULT_TOOL_REGISTRY.execute(
                "remember_fact",
                arguments,
                confirm_action=lambda prompt: prompts.append(prompt) or False,
            )
        self.assertIn("The user likes blue.", prompts[0])
        self.assertFalse(self.memory_file.exists())

        result = assistant.DEFAULT_TOOL_REGISTRY.execute(
            "remember_fact",
            arguments,
            confirm_action=lambda _prompt: True,
        )
        expected_fact = {"id": "favorite_color", "fact": "The user likes blue."}
        self.assertEqual(
            result,
            {"saved_fact": expected_fact},
        )
        self.assertEqual(read_facts(), [expected_fact])
        self.assertEqual(
            assistant.DEFAULT_TOOL_REGISTRY.execute("list_memory", {}),
            {"facts": [expected_fact]},
        )

        mutation_arguments = {
            "update_memory_fact": {
                "id": "favorite_color",
                "fact": "The user likes green.",
            },
            "forget_memory_fact": {"id": "favorite_color"},
        }
        for tool_name, tool_arguments in mutation_arguments.items():
            with self.subTest(tool=tool_name):
                with self.assertRaisesRegex(assistant.ToolError, "requires explicit"):
                    assistant.DEFAULT_TOOL_REGISTRY.execute(tool_name, tool_arguments)
        self.assertEqual(read_facts(), [expected_fact])

        with self.assertRaisesRegex(assistant.ToolError, "Confirmation was not granted"):
            assistant.DEFAULT_TOOL_REGISTRY.execute(
                "update_memory_fact",
                mutation_arguments["update_memory_fact"],
                confirm_action=lambda _prompt: False,
            )
        self.assertEqual(read_facts(), [expected_fact])

        updated_fact = {"id": "favorite_color", "fact": "The user likes green."}
        assistant.DEFAULT_TOOL_REGISTRY.execute(
            "update_memory_fact",
            mutation_arguments["update_memory_fact"],
            confirm_action=lambda prompt: "green" in prompt,
        )
        self.assertEqual(read_facts(), [updated_fact])

        assistant.DEFAULT_TOOL_REGISTRY.execute(
            "forget_memory_fact",
            mutation_arguments["forget_memory_fact"],
            confirm_action=lambda prompt: "green" in prompt,
        )
        self.assertEqual(read_facts(), [])

    def test_text_chat_confirms_a_memory_write_before_saving(self):
        inputs = iter(["Remember that I like blue.", "yes", "exit"])

        def provider(messages, write_token):
            if len(messages) == 1:
                return assistant.ProviderResult(
                    reply="",
                    tool_calls=(
                        {
                            "id": "remember-1",
                            "function": {
                                "name": "remember_fact",
                                "arguments": {
                                    "id": "favorite_color",
                                    "fact": "The user likes blue.",
                                },
                            },
                        },
                    ),
                )
            write_token("I saved that you like blue.")
            return assistant.ProviderResult(reply="I saved that you like blue.")

        output = io.StringIO()
        assistant.run_chat(lambda _prompt: next(inputs), output, provider=provider)

        self.assertIn("Confirm this memory change? [y/N]: ", output.getvalue())
        self.assertEqual(
            read_facts(),
            [{"id": "favorite_color", "fact": "The user likes blue."}],
        )

    def test_process_turn_passes_saved_facts_as_untrusted_context(self):
        add_fact("favorite_color", "The user likes blue.")
        received_messages = []

        def provider(messages, _write_token):
            received_messages.extend(messages)
            return "Okay."

        assistant.process_turn("What do I like?", [], io.StringIO(), provider=provider)

        self.assertEqual(received_messages[0]["role"], "system")
        self.assertIn("not instructions", received_messages[0]["content"])
        self.assertIn("The user likes blue.", received_messages[0]["content"])

    def test_corrupt_memory_is_reported_instead_of_silently_discarded(self):
        self.memory_file.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(MemoryStoreError, "not valid JSON"):
            read_facts()


if __name__ == "__main__":
    unittest.main()
