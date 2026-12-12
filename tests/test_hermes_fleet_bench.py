import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermes_fleet_bench import parse_smaps

class BenchTest(unittest.TestCase):
    def test_smaps_groups_model_not_anonymous_heap(self):
        text = """0000-1000 r--p 00000000 08:01 123 /home/u/.ollama/models/blobs/sha256-test
Rss: 1024 kB
Pss: 128 kB
Shared_Clean: 1024 kB
Anonymous: 0 kB
1000-2000 rw-p 00000000 00:00 0 [heap]
Rss: 2048 kB
Pss: 2048 kB
"""
        groups = parse_smaps(text)
        self.assertEqual(len(groups), 1)
        item = next(iter(groups.values()))
        self.assertEqual(item["Rss"], 1024)
        self.assertEqual(item["Pss"], 128)
        self.assertEqual(item["mappings"], 1)
