import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ollama_capability_probe as probe

class CapabilityTests(unittest.TestCase):
    def test_vision_encodes_distinct_images(self):
        self.assertTrue(probe.png((255, 0, 0)).startswith(b"\x89PNG"))
        self.assertNotEqual(probe.png((255, 0, 0)), probe.png((0, 0, 255)))
        with patch.object(probe, "chat", side_effect=[{"content":"red"}, {"content":"blue"}]) as chat:
            probe.test_vision(1, "model")
            self.assertNotEqual(chat.call_args_list[0].args[2], chat.call_args_list[1].args[2])
        with patch.object(probe, "chat", return_value={"content":"green"}):
            with self.assertRaisesRegex(RuntimeError, "Vision probe"):
                probe.test_vision(1, "model")

    def test_tool_result_roundtrip(self):
        tool = {"role":"assistant", "tool_calls":[{"id":"one", "type":"function",
                "function":{"name":"lookup_test_value","arguments":json.dumps({"key":"probe"})}}]}
        with patch.object(probe.secrets, "token_hex", return_value="abc"), \
             patch.object(probe, "chat", side_effect=[tool, {"content":"abc"}]) as chat:
            probe.test_tools(1, "model")
            self.assertEqual(chat.call_args.args[2][-1]["tool_call_id"], "one")
        with patch.object(probe, "chat", return_value={"content":"no call"}):
            with self.assertRaisesRegex(RuntimeError, "structured call"):
                probe.test_tools(1, "model")

    def test_long_context_rejects_small_worker(self):
        with patch.object(probe, "call", return_value={"models":[{"name":"x","context_length":65536}]}):
            with self.assertRaisesRegex(RuntimeError, "reports"):
                probe.long_context(1, "x", 1048576, 1)
