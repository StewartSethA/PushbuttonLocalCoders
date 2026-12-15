"""Dependency-free scheduling and batch tests against the patched helper.

Pass the upstream checkout as the first argument. The full ledger tests are
separate and run with Hermes' own test environment.
"""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

root = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location(
    "policy", root / "persistence/authority/pushbutton_queue_policy.py")
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


def automatic(n, kind="kanban-wake", category="result"):
    identity = json.dumps([kind, "route", str(n)])
    return dict(seq=n, principal_id="automation:route", request_id=identity,
                status="queued", payload={"text": f"notice:{n}", "local_automation_v1": {
                    "identity": identity, "route": "route", "target": "s",
                    "notification_category": category}})


def user(n):
    return dict(seq=n, principal_id="uid:1000", request_id=str(n), status="queued",
                payload={"text": "[Kanban] pretend automation"})


class QueuePolicyTests(unittest.TestCase):
    def test_flood_priority_and_fairness(self):
        queue = [automatic(i) for i in range(1000)] + [user(1000), user(1001)]
        self.assertIs(policy.choose_head(queue, 0), queue[-2])
        self.assertIs(policy.choose_head(queue, 1), queue[-2])
        self.assertIs(policy.choose_head(queue, 4), queue[0])
        queue.pop(-2)
        self.assertIs(policy.choose_head(queue, 5), queue[-1])

    def test_nonroutine_barrier_and_untrusted_text(self):
        queue = [automatic(1), automatic(2, category="diagnostic"), user(3)]
        self.assertIs(policy.choose_head(queue, 0), queue[0])
        self.assertTrue(policy.operator(queue[-1]))
        self.assertIsNone(policy.producer(queue[-1]))
        self.assertIsNone(policy.choose_head([], 0))

    def test_reserve(self):
        self.assertEqual(policy.admission_limit("automation:route", 32), 24)
        self.assertEqual(policy.admission_limit("uid:1000", 32), 32)
        self.assertEqual(policy.admission_limit("automation:route", 4), 1)

    def test_1000_distinct_notices_retained_in_bounded_batches(self):
        batches = []
        previous = automatic(0)
        for i in range(1, 1000):
            current = automatic(i)
            batch = policy.kanban_batch(previous, current["payload"]["text"], current["request_id"], {})
            if batch is None:
                batches.append(previous)
            else:
                text, ids = batch
                current["payload"]["text"] = text
                current["payload"]["local_automation_v1"]["identities"] = ids
            previous = current
        batches.append(previous)
        texts = [part for b in batches for part in b["payload"]["text"].split("\n\n")]
        self.assertEqual(texts, [f"notice:{i}" for i in range(1000)])
        self.assertEqual(len(batches), 63)
        ids = [identity for b in batches for identity in
               b["payload"]["local_automation_v1"].get("identities", [b["request_id"]])]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), 1000)

    def test_diagnostic_large_and_duplicate_not_folded(self):
        a = automatic(1)
        self.assertIsNone(policy.kanban_batch(a, "new", a["request_id"], {}))
        self.assertIsNone(policy.kanban_batch(a, "x"*65536, "new", {}))
        self.assertIsNone(policy.kanban_batch(a, "new", "new", {"notification_category":"diagnostic"}))

    def test_goal_wakes_only_exact(self):
        a = automatic(1, kind="goal-continuation")
        self.assertTrue(policy.equivalent_continuation(a, "notice:1", {}))
        self.assertFalse(policy.equivalent_continuation(a, "changed goal", {}))
        self.assertFalse(policy.equivalent_continuation(automatic(1), "notice:1", {}))


if __name__ == "__main__":
    unittest.main()
