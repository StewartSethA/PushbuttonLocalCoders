import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lib"))
import hermes_runtime_python as runtime


class RuntimeTests(unittest.TestCase):
    def test_committed_environment_preserves_symlink_path_and_session(self):
        with tempfile.TemporaryDirectory() as temp:
            owner=Path(temp)
            root=owner/"hermes-agent"
            (root/"hermes_cli").mkdir(parents=True)
            venv=owner/"managed-env"
            (venv/"bin").mkdir(parents=True)
            python=venv/"bin/python"
            python.symlink_to(sys.executable)
            key=hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
            facts=owner/"installs"/key/"facts.json"
            facts.parent.mkdir(parents=True)
            facts.write_text(json.dumps({"packages":{"venv":{"environment":str(venv)}}}))
            env={"HERMES_HOME":"/tmp/session","PYTHONHOME":"/wrong"}
            with patch.object(runtime.subprocess,"run",return_value=SimpleNamespace(returncode=0)) as run:
                chosen, child=runtime.select_runtime(root,owner,env)
            self.assertEqual(chosen,str(python))
            self.assertEqual(child["HERMES_HOME"],"/tmp/session")
            self.assertEqual(child["PYTHONPATH"],str(root))
            self.assertNotIn("PYTHONHOME",child)
            self.assertIn("ruamel.yaml",run.call_args.args[0][2])

    def test_missing_committed_runtime_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as temp:
            owner=Path(temp)
            root=owner/"hermes-agent"
            (root/"hermes_cli").mkdir(parents=True)
            key=hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
            facts=owner/"installs"/key/"facts.json"
            facts.parent.mkdir(parents=True)
            facts.write_text(json.dumps({"packages":{"venv":{"environment":str(owner/"missing")}}}))
            with self.assertRaisesRegex(RuntimeError,"No usable Hermes runtime"):
                runtime.select_runtime(root,owner,{})
