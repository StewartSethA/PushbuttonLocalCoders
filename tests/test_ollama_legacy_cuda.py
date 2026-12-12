import sys
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ollama_legacy_cuda as legacy

class LegacyTests(unittest.TestCase):
    def test_545_v100_requires_sm70(self):
        with patch.object(legacy.subprocess, "check_output", return_value="GPU-a, 545.23.08, 7.0\nGPU-b, 545.23.08, 7.0\n"):
            self.assertEqual(legacy.legacy_gpu_arches(["GPU-a", "GPU-b"]), [70])

    def test_new_driver_keeps_normal_release(self):
        with patch.object(legacy.subprocess, "check_output", return_value="GPU-a, 570.1, 7.0\n"):
            self.assertIsNone(legacy.legacy_gpu_arches(["GPU-a"]))

    def test_missing_gpu_does_not_silently_fall_back(self):
        with patch.object(legacy.subprocess, "check_output", return_value="GPU-a, 545.23.08, 7.0\n"):
            with self.assertRaisesRegex(RuntimeError, "Cannot determine"):
                legacy.legacy_gpu_arches(["GPU-b"])

    def test_toolkit_123_accepted(self):
        with patch.object(legacy.shutil, "which", return_value="/usr/local/cuda-12.3/bin/nvcc"), \
             patch.object(legacy.subprocess, "check_output", return_value="Cuda compilation tools, release 12.3, V12.3.107"):
            self.assertEqual(legacy.cuda_toolkit()[1], "12.3")

    def test_toolkit_129_rejected(self):
        with patch.object(legacy.shutil, "which", return_value="/usr/local/cuda-12.9/bin/nvcc"), \
             patch.object(legacy.subprocess, "check_output", return_value="Cuda compilation tools, release 12.9, V12.9.1"):
            with self.assertRaisesRegex(RuntimeError, "12.0"):
                legacy.cuda_toolkit()

    def test_parallel_build_reports_real_error_not_success_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "build.log"
            log.write_text("old fatal error: stale\n")
            start = log.stat().st_size
            with log.open("a") as f:
                f.write("compiler.cpp:17: fatal error: missing header\n")
                f.write("[100%] Built target ggml-cuda\n" * 40)
                f.write("make: *** [Makefile:136: all] Error 2\n")
            summary = legacy.build_failure_summary(log, start)
            self.assertIn("missing header", summary)
            self.assertNotIn("stale", summary)
            self.assertNotIn("Built target", summary)

    def test_legacy_cpu_build_disables_sapphire_rapids_variants(self):
        flags = legacy.legacy_cpu_cmake_flags()
        self.assertIn("-DGGML_CPU_ALL_VARIANTS=OFF", flags)
        self.assertIn("-DGGML_NATIVE=OFF", flags)
        for feature in ("AVX512_BF16", "AMX_TILE", "AMX_INT8", "AMX_BF16", "AVX_VNNI"):
            self.assertIn(f"-DGGML_{feature}=OFF", flags)

    def test_source_build_embeds_release_version(self):
        self.assertEqual(legacy.ollama_version_flag("v0.40.22"), "-DOLLAMA_VERSION=0.40.22")
        with self.assertRaises(ValueError):
            legacy.ollama_version_flag("main")
