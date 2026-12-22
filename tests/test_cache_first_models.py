#!/usr/bin/env python3
"""Regressions for offline-first startup, quant choice and authentication."""
import contextlib
import io
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import claude_local_plan as planner
import gguf_source as source
import pushbutton_download as download

REV = "a" * 40
REPO = "ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF"
SPEC = REPO + ":IQ3_XXS"


def gguf():
    # One aligned F32 tensor, sufficient to verify the tensor extent locally.
    name = b"weight"
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    header += struct.pack("<Q", len(name)) + name + struct.pack("<IQIQ", 1, 8, 0, 0)
    return header + bytes((-len(header)) % 32) + bytes(32)


class CacheFirstTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = pathlib.Path(self.tmp.name)
        self.work = self.cache / "work"
        self.work.mkdir()
        self.root = self.cache / ("models--" + REPO.replace("/", "--"))
        self.directory = self.root / REV
        self.directory.mkdir(parents=True)
        self.path = self.directory / "model-IQ3_XXS.gguf"
        self.env = mock.patch.dict(os.environ, {"CLAUDE_LOCAL_CACHE": str(self.cache)}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def inventory(self):
        self.path.write_bytes(gguf())
        data = {"sha": REV, "id": REPO, "siblings": [
            {"rfilename": self.path.name, "size": self.path.stat().st_size}]}
        source.store_metadata(self.cache, REPO, data)
        return data

    def test_cached_model_bypasses_network_token_and_disk_reserve(self):
        self.inventory()
        with mock.patch.object(source, "safe_open", side_effect=AssertionError("network")), \
                mock.patch.object(source, "hf_headers", side_effect=AssertionError("token")), \
                mock.patch.object(download.shutil, "disk_usage", side_effect=AssertionError("disk check")), \
                contextlib.redirect_stderr(io.StringIO()):
            manifest = download.prepare(SPEC, self.cache, self.work)
        self.assertEqual(manifest["model_path"], str(self.path))
        self.assertEqual(manifest["download_bytes"], 0)

    def test_cache_first_quant_preserves_context_and_gpu_and_explicit_override(self):
        self.inventory()
        gpu = planner.GPU(1, "RTX 3090", 24576, 24000, "8.6")
        with mock.patch.object(source, "safe_open", side_effect=AssertionError("network")), \
                contextlib.redirect_stderr(io.StringIO()):
            plan = planner.plan(["qwen3.8:27b@gpu=1"], [gpu], 262144)
            explicit = planner.plan(["qwen3.8:27b@gpu=1,quant=UD-Q4_K_M"], [gpu], 262144)
        row = plan["servers"][0]
        self.assertEqual(row["profile"]["quant"], "IQ3_XXS")
        self.assertEqual(row["capacity"]["context"], 262144)
        self.assertEqual(row["cuda_visible_devices"], "1")
        self.assertEqual(explicit["servers"][0]["profile"]["quant"], "UD-Q4_K_M")

    def test_cached_nonfitting_quant_requires_explicit_download_opt_in(self):
        repo = "unsloth/Qwen3.8-27B-GGUF"
        directory = self.cache / ("models--" + repo.replace("/", "--")) / REV
        directory.mkdir(parents=True)
        path = directory / "model-Q8_0.gguf"
        path.write_bytes(gguf())
        source.store_metadata(self.cache, repo, {"sha": REV, "siblings": [
            {"rfilename": path.name, "size": path.stat().st_size}]})
        gpu = planner.GPU(1, "RTX 3090", 24576, 24000, "8.6")
        with mock.patch.object(source, "safe_open", side_effect=AssertionError("network")), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "PUSHBUTTON_ALLOW_NEW_QUANT"):
                planner.plan(["qwen3.8:27b@gpu=1"], [gpu], 262144)
            with mock.patch.dict(os.environ, {"PUSHBUTTON_ALLOW_NEW_QUANT": "1"}):
                row = planner.plan(["qwen3.8:27b@gpu=1"], [gpu], 262144)["servers"][0]
            self.assertEqual(row["profile"]["quant"], "UD-Q4_K_M")

    def test_corrupt_and_in_progress_weights_not_selected(self):
        self.inventory()
        self.path.write_bytes(b"partial")
        self.assertIsNone(source.find_cached(SPEC, self.cache))
        self.path.write_bytes(gguf())
        self.path.with_name(self.path.name + ".aria2").touch()
        self.assertIsNone(source.find_cached(SPEC, self.cache))

    def test_recover_revisioned_and_flat_files_without_inventory(self):
        self.path.write_bytes(gguf())
        with mock.patch.object(source, "safe_open", side_effect=AssertionError("network")):
            manifest = download.prepare(SPEC, self.cache, self.work)
            self.assertEqual(manifest["model_path"], str(self.path))
            self.path.unlink()
            flat = self.cache / (REPO.replace("/", "_") + "_" + self.path.name)
            flat.write_bytes(gguf())
            manifest = download.prepare(SPEC, self.cache, self.work)
            self.assertEqual(manifest["model_path"], str(flat))
            flat.write_bytes(gguf()[:-1])
            self.assertIsNone(source.find_cached(SPEC, self.cache))

    def test_cached_snapshot_reused_without_copy(self):
        self.inventory()
        snapshot = self.root / "snapshots" / REV
        snapshot.mkdir(parents=True)
        target = snapshot / self.path.name
        self.path.rename(target)
        with mock.patch.object(source, "safe_open", side_effect=AssertionError("network")):
            manifest = download.prepare(SPEC, self.cache, self.work)
        self.assertEqual(pathlib.Path(manifest["model_path"]).stat().st_ino, target.stat().st_ino)

    def test_external_hf_cache_discovered_without_network(self):
        hub = self.cache / "external-hub"
        external = hub / self.root.name / "snapshots" / REV
        external.mkdir(parents=True)
        path = external / self.path.name
        path.write_bytes(gguf())
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub)}), \
                mock.patch.object(source, "safe_open", side_effect=AssertionError("network")):
            manifest = download.prepare(SPEC, self.cache, self.work)
        self.assertEqual(manifest["model_path"], str(path))
        self.assertEqual(manifest["download_bytes"], 0)

    def test_large_local_gguf_header(self):
        key = b"tokenizer.padding"
        name = b"weight"
        padding = b"x" * (source.MAX_PREFIX + 1024)
        header = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
        header += struct.pack("<Q", len(key)) + key + struct.pack("<IQ", 8, len(padding)) + padding
        header += struct.pack("<Q", len(name)) + name + struct.pack("<IQIQ", 1, 8, 0, 0)
        self.path.write_bytes(header + bytes((-len(header)) % 32) + bytes(32))
        with mock.patch.object(source, "safe_open", side_effect=AssertionError("network")):
            self.assertIsNotNone(source.find_cached(SPEC, self.cache))
        self.path.write_bytes(self.path.read_bytes()[:-1])
        self.assertIsNone(source.find_cached(SPEC, self.cache))

    def test_legacy_unversioned_repository_and_unlisted_quant(self):
        repo = "unsloth/Qwen3.8-27B-GGUF"
        directory = self.cache / ("models--" + repo.replace("/", "--")) / "main"
        directory.mkdir(parents=True)
        path = directory / "Qwen3.8-27B-UD-IQ4_XS.gguf"
        path.write_bytes(gguf())
        gpu = planner.GPU(1, "RTX 3090", 24576, 24000, "8.6")
        with mock.patch.object(source, "safe_open", side_effect=AssertionError("network")):
            plan = planner.plan(["qwen3.8:27b@gpu=1"], [gpu], 262144)
            row = plan["servers"][0]
            self.assertEqual(row["profile"]["quant"], "UD-IQ4_XS")
            manifest = download.prepare(row["profile"]["hf_spec"], self.cache, self.work)
        self.assertEqual(manifest["model_path"], str(path))
        self.assertEqual(manifest["download_bytes"], 0)

    def test_missing_shard_is_not_cache_hit(self):
        data = {"sha": REV, "siblings": [
            {"rfilename": f"model-IQ3_XXS-{i:05d}-of-00002.gguf", "size": 16} for i in (1, 2)]}
        source.store_metadata(self.cache, REPO, data)
        (self.directory / data["siblings"][0]["rfilename"]).write_bytes(bytes(16))
        self.assertIsNone(source.find_cached(SPEC, self.cache))
        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            with self.assertRaisesRegex(ValueError, "not fully cached"):
                download.prepare(SPEC, self.cache, self.work)


class AuthTests(unittest.TestCase):
    def test_expired_token_public_retry_once(self):
        url = "https://huggingface.co/api/models/example/repo"
        auth = "Bearer expired-fixture"
        seen = []
        def opener(request, timeout):
            seen.append(request.get_header("Authorization"))
            if len(seen) == 1:
                raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
            return io.BytesIO(b"{}")
        with mock.patch.object(source, "_REJECTED_AUTH", set()), \
                mock.patch.object(source, "safe_open", side_effect=opener), \
                mock.patch.dict(os.environ, {"HF_TOKEN": "expired-fixture"}, clear=True):
            self.assertEqual(source.hf_open(urllib.request.Request(url, headers=source.hf_headers())).read(), b"{}")
            self.assertEqual(source.hf_headers(), {})
        self.assertEqual(seen, [auth, None])

    def test_rate_limit_respects_retry_after_and_stops_repeated_requests(self):
        url = "https://huggingface.co/api/models/example/repo"
        error = urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "60"}, None)
        with mock.patch.object(source, "_RATE_LIMITED_UNTIL", 0.0), \
                mock.patch.object(source, "safe_open", side_effect=error) as opened, \
                mock.patch.object(source.time, "sleep") as sleep:
            with self.assertRaisesRegex(ValueError, "HTTP 429"):
                source.hf_open(urllib.request.Request(url))
            with self.assertRaisesRegex(ValueError, "cooldown"):
                source.hf_open(urllib.request.Request(url))
            opened.assert_called_once()
            sleep.assert_not_called()

    def test_short_rate_limit_retries_with_backoff(self):
        url = "https://huggingface.co/api/models/example/repo"
        error = urllib.error.HTTPError(url, 429, "Too Many Requests", {"Retry-After": "1"}, None)
        with mock.patch.object(source, "_RATE_LIMITED_UNTIL", 0.0), \
                mock.patch.object(source, "safe_open", side_effect=[error, io.BytesIO(b"ok")]) as opened, \
                mock.patch.object(source.time, "sleep") as sleep:
            self.assertEqual(source.hf_open(urllib.request.Request(url)).read(), b"ok")
            self.assertEqual(opened.call_count, 2)
            sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
