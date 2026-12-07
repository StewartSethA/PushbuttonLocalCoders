"""Offline planning regressions for the new text-chat models."""
import pathlib
import sys
import unittest
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import claude_local_plan as base
import pushbutton_capacity as capacity
import cpu_platform


class RagModelsTests(unittest.TestCase):
    def test_aliases_and_recommended_quants(self):
        for alias, model, quant in (
            ("gemma-4-26b-a4b", "gemma4:26b", "Q4_K_M"),
            ("gemma-4-12b", "gemma4:12b", "Q6_K"),
            ("qwen4-35b-a3b", "qwen4:35b-a3b", "IQ4_XS"),
        ):
            with self.subTest(model=model):
                self.assertEqual(base.canonical_model(alias), model)
                p = next(p for p in base.PROFILES[model] if p.quant == quant)
                self.assertEqual(p.template, "embedded")
                self.assertEqual(p.kv_k, "q8_0")
                self.assertEqual(p.kv_v, "q8_0")
                settings = capacity.resolve_options({}, 65536)
                estimate = capacity.memory_estimate(p, settings)
                self.assertLess(estimate["required_mib"], 24576)
                self.assertGreater(estimate["kv_mib"], 0)
                self.assertGreater(capacity.memory_estimate(p, capacity.resolve_options({"slots": 2}, 65536))["required_mib"], estimate["required_mib"])

    def test_qwen4_full_disk_weights_separate_from_gpu_estimate(self):
        p = base.PROFILES["qwen4:35b-a3b"][0]
        estimate = capacity.memory_estimate(p, capacity.resolve_options({}, 65536))
        self.assertEqual(dict(p.extra_env)["LLAMA_ARG_LAZY_MODE"], "on")
        self.assertEqual(dict(p.extra_env)["LLAMA_ARG_OVERRIDE_TENSOR"], "per_layer_token_embd=CPU")
        self.assertGreater(estimate["download_weights_mib"], estimate["weights_mib"])
        self.assertGreater(cpu_platform.weight_gib(p.model, p.quant), 29)
        self.assertEqual(estimate["weights_source"], "curated-lazy-resident-estimate")


if __name__ == "__main__":
    unittest.main()
