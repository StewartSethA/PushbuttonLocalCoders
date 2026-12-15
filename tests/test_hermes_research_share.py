import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermes_research_share import snapshot, consolidate, latest, publish

class ResearchShareTest(unittest.TestCase):
    def test_local_and_peer_snapshots_keep_provenance_and_deduplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            (project / "KNOWLEDGE_LEDGER.md").write_text("Measured result: 27/36 vs chance 9/36.\n"
                                                       "Negative result: baseline failed 6/6.\n"
                                                       "password=DO_NOT_SHARE measured 10/10\n")
            (project / "data").mkdir()
            (project / "data" / "results.md").write_text("private raw result 111/111\n")
            (project / "outside").symlink_to(root, target_is_directory=True)
            a, b = root / "a", root / "b"
            first = snapshot(project, a, host="alpha")
            second = snapshot(project, b, host="beta")
            self.assertEqual(latest(a), first)
            self.assertEqual(latest(b), second)
            before = (first / "EVIDENCE.json").read_bytes()
            record = json.loads(before)
            self.assertEqual(len(record["rows"]), 2)
            self.assertEqual({x["line"] for x in record["rows"]}, {1, 2})
            self.assertNotIn(b"DO_NOT_SHARE", before)
            self.assertNotIn(b"111/111", before)
            meta = consolidate([first / "EVIDENCE.json", second / "EVIDENCE.json"], a)
            text = (meta / "META_SUMMARY.md").read_text()
            self.assertEqual(text.count("27/36"), 1)
            self.assertIn("alpha", text)
            self.assertIn("beta", text)
            self.assertIn("not independently verified", text)
            shared = root / "shared"
            publish(a, shared, "alpha")
            latest_meta = publish(b, shared, "beta")
            text = (latest_meta / "META_SUMMARY.md").read_text()
            self.assertEqual(text.count("27/36"), 1)
            self.assertEqual((first / "EVIDENCE.json").read_bytes(), before)

    def test_invalid_peer_identity_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                publish(root / "local", root / "shared", "../escape")

if __name__ == "__main__":
    unittest.main()
