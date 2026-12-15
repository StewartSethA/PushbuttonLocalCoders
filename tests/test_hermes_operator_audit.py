import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermes_operator_audit import save_audit

class AuditTest(unittest.TestCase):
    def test_distinguish_failed_from_completed_and_keep_observed_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            db = home / "state.db"
            with sqlite3.connect(db) as c:
                c.execute("CREATE TABLE session_admissions(admission_id,target_session_id,principal_id,status,outcome,payload_json)")
                rows = [
                    ("a","session","local:user","terminal","failed",{"text":"human task"}),
                    ("b","session","local:user","queued",None,{"text":"queued task"}),
                    ("c","session","local:user","terminal","completed",{"text":"done"}),
                    ("d","session","automation:board","queued",None,{"text":"wake"}),
                    ("e","session","local:user","terminal","interrupted",{"local_automation_v1":{"kind":"cron"}}),
                ]
                c.executemany("INSERT INTO session_admissions VALUES(?,?,?,?,?,?)",
                              [(*r[:5],json.dumps(r[5])) for r in rows])
            before = db.read_bytes()
            self.assertEqual(save_audit(home), 2)
            self.assertEqual(db.read_bytes(), before)
            data = json.loads((home/"operator-audit/CURRENT.json").read_text())
            self.assertEqual({r["admission_id"] for r in data["rows"]}, {"a","b"})
            with sqlite3.connect(db) as c:
                c.execute("DELETE FROM session_admissions WHERE admission_id='a'")
            self.assertEqual(save_audit(home), 1)
            self.assertTrue((home/"operator-audit/observations/a-terminal-failed.json").exists())

if __name__ == "__main__":
    unittest.main()
