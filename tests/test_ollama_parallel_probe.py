import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ollama_parallel_probe as probe

class ParallelTests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(probe.overlap_seconds((1, 5), (2, 6)), 3)
        self.assertLess(probe.overlap_seconds((1, 2), (3, 4)), 0)

    def test_reject_serialized_streams(self):
        with patch.object(probe, "stream", side_effect=lambda *a: (1, 2) if a[2] == "ALPHA" else (3, 4)):
            with self.assertRaisesRegex(RuntimeError, "did not overlap"):
                probe.verify_overlap("http://localhost", "test")

    def test_accept_concurrent_streams(self):
        with patch.object(probe, "stream", return_value=(1, 2)):
            self.assertEqual(probe.verify_overlap("http://localhost", "test"), 1)
