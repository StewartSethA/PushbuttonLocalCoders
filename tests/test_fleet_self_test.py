import sys
from pathlib import Path
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lib"))
import fleet_self_test as s

class SuiteTests(unittest.TestCase):
    def test_throughput_wall_and_parallel(self):
        with patch.object(s.bench,"generate",return_value=(256,180,1200,1000,0)) as g:
            result=s.throughput(["http://localhost:1","http://localhost:2"],["a","a"])
            self.assertEqual(g.call_count,3)
            self.assertIn("2 concurrent TG 180.0",result)
    def test_affinity_requires_real_counter_and_matching_backend(self):
        with patch.object(s.cap,"call",side_effect=[{"prefix_affinity_hits":0},{"prefix_affinity_hits":1}]), patch.object(s,"request",side_effect=[({"choices":[{"message":{"role":"assistant","content":"hi"}}]},{"X-Coder-Local-Backend":"one"}),({},{"X-Coder-Local-Backend":"one"})]):
            self.assertIn("+1",s.affinity(1,"model"))
