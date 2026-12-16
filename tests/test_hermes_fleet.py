"""Exercise the fleet with local HTTP workers and a stand-in Hermes client."""
import json
import os
from pathlib import Path
import socket
import signal
import time
from contextlib import ExitStack
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import hermes_ollama_fleet as fleet


class FleetTest(unittest.TestCase):

    def test_failed_replica_is_removed_until_recovery(self):
        from coder_local_lb import Pool, NoAvailableReplica
        from unittest.mock import Mock
        a, b = {"url": "a"}, {"url": "b"}
        pool = Pool([a, b], least_busy=True, prefix_affinity=True)
        worker = fleet.ManagedFleetWorker((), {})
        worker.url, worker.alias = "a", "same"
        worker.process = Mock(poll=lambda: 1)
        def start_failure(*args, **kwargs):
            raise RuntimeError("temporary failure")
        with patch.object(fleet, "start_worker", side_effect=start_failure):
            worker.recover_if_needed(pool)
            self.assertEqual(pool.available_count(), 1)
            self.assertIs(pool.next(), b)
            pool.release(b)
        worker.retry_at = 0
        process = Mock(poll=lambda: None)
        def start_success(stack, *args, **kwargs):
            kwargs["processes"].append(process)
            return "a", "same"
        with patch.object(fleet, "start_worker", side_effect=start_success):
            worker.recover_if_needed(pool)
        self.assertIs(worker.process, process)
        self.assertEqual(pool.available_count(), 2)
        pool.set_available("a", False)
        pool.set_available("b", False)
        with self.assertRaises(NoAvailableReplica):
            pool.next()
        pool.set_available("a", True)
        self.assertIs(pool.next(), a)
        pool.release(a)
        worker.close()

    def test_cold_retirement_drains_inflight_and_preserves_manager_approval(self):
        from coder_local_lb import Pool
        from unittest.mock import Mock
        backends = [{"url": str(i)} for i in range(7)]
        pool = Pool(backends, least_busy=True, prefix_affinity=True)
        workers = [fleet.ManagedFleetWorker((), {}) for _ in range(8)]
        for i, worker in enumerate(workers):
            worker.url, worker.alias = str(i), "same"
            worker.process = Mock(poll=lambda: None)
            worker.scope.callback(Mock())
        # Arrange an admitted request on the last coding replica.
        for i in range(6):
            pool.set_available(str(i), False)
        active = pool.next()
        self.assertIs(active, backends[6])
        for i in range(6):
            pool.set_available(str(i), True)
        with patch.object(fleet, "start_worker") as launch:
            fleet.reconcile_elastic_workers(workers, pool, 7, 0)
            self.assertEqual(pool.available_count(), 1)
            self.assertIsNotNone(workers[6].process)
            self.assertIsNotNone(workers[0].process)
            self.assertIsNotNone(workers[7].process)
            self.assertTrue(all(w.process is None for w in workers[1:6]))
            pool.release(active)
            fleet.reconcile_elastic_workers(workers, pool, 7, 0)
            self.assertIsNone(workers[6].process)
            launch.assert_not_called()
        # Restore exactly four research replicas, not the full fleet.
        def launch(stack, *args, **kwargs):
            kwargs["processes"].append(Mock(poll=lambda: None))
            return launched.pop(0), "same"
        launched = ["1", "2", "3", "4"]
        with patch.object(fleet, "start_worker", side_effect=launch):
            fleet.reconcile_elastic_workers(workers, pool, 7, 4)
        self.assertEqual(pool.available_count(), 5)
        self.assertTrue(all(w.process is not None for w in workers[:5]))
        self.assertIsNone(workers[5].process)
        self.assertIsNone(workers[6].process)
        self.assertIsNotNone(workers[7].process)
        for worker in workers:
            worker.close()

    def test_restore_before_drain_finishes_does_not_reload_replica(self):
        from coder_local_lb import Pool
        from unittest.mock import Mock
        backend = {"url": "a"}
        pool = Pool([backend], least_busy=True)
        worker = fleet.ManagedFleetWorker((), {})
        worker.url, worker.alias = "a", "same"
        original = worker.process = Mock(poll=lambda: None)
        active = pool.next()
        worker.retire_if_idle(pool)
        self.assertEqual(pool.available_count(), 0)
        worker.recover_if_needed(pool)
        self.assertEqual(pool.available_count(), 1)
        self.assertIs(worker.process, original)
        pool.release(active)
        worker.close()

    def test_restore_does_not_displace_other_gpu_work(self):
        worker = fleet.ManagedFleetWorker(
            ("GPU-a", 19280, fleet.QWEN4_FLEET_DEFAULT, 65536, None, "ollama", 1, 3, 1), {})
        with patch.object(fleet, "check_ports"), \
             patch.object(fleet, "gpu_memory_inventory", return_value={"GPU-a": (32768, 1000)}):
            with self.assertRaisesRegex(RuntimeError, "No other process will be stopped"):
                worker.restore_preflight()

    def test_saved_allocation_preserves_gpu_identity_and_context(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            args = SimpleNamespace(gpus=8, model="tiny", context="auto")
            signature = fleet.allocation_signature(args, None)
            gpus = [f"GPU-{i}" for i in range(8)]
            fleet.save_allocation(home, signature, gpus, 262144)
            self.assertEqual(fleet.saved_allocation(home, signature, gpus[::-1]), (gpus, 262144))
            self.assertEqual(fleet.retained_gpu_count(7, 0), 1)
            self.assertEqual(fleet.retained_gpu_count(7, 4), 5)
            self.assertEqual(fleet.retained_gpu_count(1, 6), 1)
            with self.assertRaises(fleet.FleetAllocationError):
                fleet.saved_allocation(home, signature, gpus[:-1])
            args.gpus = 4
            self.assertIsNone(fleet.saved_allocation(home, fleet.allocation_signature(args, None), gpus))

    def test_desired_worker_count_follows_native_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            fleet.write_fleet_config(home, {"kanban": {"max_in_progress": 6, "max_spawn": 0}})
            self.assertEqual(fleet.desired_worker_count(home, home, home, 6), 0)
            fleet.write_fleet_config(home, {"kanban": {"max_spawn": 4}})
            self.assertEqual(fleet.desired_worker_count(home, home, home, 6), 4)
            fleet.write_fleet_config(home, {"kanban": {"max_spawn": 8}})
            self.assertEqual(fleet.desired_worker_count(home, home, home, 6), 6)

    def test_gpu_selection_skips_occupied_cards_and_keeps_exact_requested_count(self):
        from types import SimpleNamespace
        cards = ["a", "b", "c", "d"]
        memory = {"a": (32768, 8500), "b": (32768, 32000),
                  "c": (32768, 32000), "d": (32768, 16941)}
        args = SimpleNamespace(gpus=2, context="auto", mtp=3, min_free_vram_mib=None,
            model=fleet.QWEN4_FLEET_DEFAULT, approval_model=fleet.QWEN4_FLEET_DEFAULT,
            approval_context=65536, approval_slots=2)
        with patch.object(fleet, "gpu_memory_inventory", return_value=memory):
            self.assertEqual(fleet.choose_gpu_allocation(cards, 2, args), ["b", "c"])
            args.gpus = 4
            with self.assertRaises(fleet.FleetAllocationError):
                fleet.choose_gpu_allocation(cards, 4, args)
            args.gpus = None
            self.assertEqual(fleet.choose_gpu_allocation(cards, 4, args), ["b", "c"])

    def test_user_manager_recovers_stale_ssh_environment(self):
        from types import SimpleNamespace
        runtime = Path("/run/user") / str(os.getuid())
        failure = SimpleNamespace(returncode=1, stderr="Failed to connect to bus", stdout="")
        success = SimpleNamespace(returncode=0, stderr="", stdout="")
        for has_bus in (True, False):
            with self.subTest(has_bus=has_bus), \
                 patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/stale", "DBUS_SESSION_BUS_ADDRESS": "unix:path=/stale/bus"}), \
                 patch.object(fleet.shutil, "which", return_value="/usr/bin/systemctl"), \
                 patch.object(fleet, "own_systemd_runtime", return_value=(runtime, has_bus)), \
                 patch.object(fleet.subprocess, "run", side_effect=[failure, success]) as run:
                fleet.ensure_user_systemd()
                env = run.call_args.kwargs["env"]
                self.assertEqual(env["XDG_RUNTIME_DIR"], str(runtime))
                self.assertEqual(os.environ["XDG_RUNTIME_DIR"], str(runtime))
                expected = "unix:path=" + str(runtime / "bus") if has_bus else None
                self.assertEqual(env.get("DBUS_SESSION_BUS_ADDRESS"), expected)
                self.assertEqual(os.environ.get("DBUS_SESSION_BUS_ADDRESS"), expected)

    def test_user_manager_failure_preserves_original_diagnostic(self):
        from types import SimpleNamespace
        failure = SimpleNamespace(returncode=1, stderr="No medium found", stdout="")
        with patch.object(fleet.shutil, "which", return_value="/usr/bin/systemctl"), \
             patch.object(fleet, "own_systemd_runtime", return_value=None), \
             patch.object(fleet.subprocess, "run", return_value=failure) as run:
            with self.assertRaisesRegex(RuntimeError, "No medium found"):
                fleet.ensure_user_systemd()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], ["systemctl", "--user", "show-environment"])

    def test_attach_does_not_rewrite_or_restart_active_service(self):
        from types import SimpleNamespace
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "fleet"
            home.mkdir(mode=0o700)
            (home / ".pushbutton-fleet").write_text("saved")
            (home / ".fleet-ready").write_text(json.dumps({
                "pid": 123, "owner": str(home), "source": str(home),
                "coder_url": "http://127.0.0.1:19288/v1", "hermes": "hermes"}))
            units = root / "systemd/user"
            units.mkdir(parents=True)
            name = "pushbutton-hermes-" + hashlib.sha256(str(home).encode()).hexdigest()[:16] + ".service"
            unit = units / name
            unit.write_text("existing service settings")
            fleet.write_fleet_config(home, {"goals": {"max_turns": 20, "other": True},
                                           "kanban": {"max_spawn": 4}})
            profile = home / "profiles" / "pushbutton-coder"
            profile.mkdir(parents=True)
            fleet.write_fleet_config(profile, {"goals": {"max_turns": 20}})
            unmanaged = home / "profiles" / "custom"
            unmanaged.mkdir()
            fleet.write_fleet_config(unmanaged, {"goals": {"max_turns": 42}})
            args = SimpleNamespace(fleet_home=home, attach=True, resume=None, tui=True)
            with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(root)}), \
                 patch.object(fleet.shutil, "which", return_value="systemctl"), \
                 patch.object(fleet.subprocess, "run", return_value=SimpleNamespace(
                     returncode=0, stdout="ActiveState=active\nMainPID=123\n", stderr="")) as call, \
                 patch.object(fleet, "refresh_managed_kanban_notifications") as migration, \
                 patch.object(fleet, "attach_persistent_frontend", return_value=0) as frontend:
                self.assertEqual(fleet.launch_persistent(args, ["--persistent", "--attach"]), 0)
                self.assertEqual(unit.read_text(), "existing service settings")
                self.assertTrue(all(c.args[0][2] in ("show", "show-environment")
                                    for c in call.call_args_list))
                self.assertEqual(frontend.call_args.args[0], ["hermes", "--tui"])
                migration.assert_called_once()
                self.assertEqual(migration.call_args.args[:2], ("hermes", home))
                config = json.loads((home / "config.yaml").read_text())
                self.assertEqual(config["goals"], {"max_turns": 1000000, "other": True})
                self.assertEqual(config["kanban"]["max_spawn"], 4)
                self.assertEqual(config["display"], {"busy_input_mode": "interrupt", "busy_ack_enabled": True})
                self.assertNotIn("display", json.loads((profile / "config.yaml").read_text()))
                self.assertNotIn("display", json.loads((unmanaged / "config.yaml").read_text()))
                self.assertEqual(json.loads((profile / "config.yaml").read_text())["goals"]["max_turns"], 1000000)
                self.assertEqual(json.loads((unmanaged / "config.yaml").read_text())["goals"]["max_turns"], 42)
                # Normal persistent startup must also attach, even with changed settings.
                args.attach = False
                args.resume = "latest"
                call.reset_mock()
                frontend.reset_mock()
                self.assertEqual(fleet.launch_persistent(args, ["--persistent", "--gpus", "8"]), 0)
                self.assertEqual(unit.read_text(), "existing service settings")
                self.assertTrue(all(c.args[0][2] in ("show", "show-environment")
                                    for c in call.call_args_list))
                self.assertEqual(frontend.call_args.args[0], ["hermes", "--tui", "--resume", "latest"])
                self.assertEqual(migration.call_count, 2)

    def test_explicit_model_switch_restarts_same_fleet_and_resumes(self):
        from types import SimpleNamespace
        import hashlib
        for old_model, new_model, attach, restart in (
                ("qwen4", "qwen3.8:27b", False, True),
                ("qwen3.8:27b", "qwen4", False, True),
                ("qwen4", fleet.QWEN4_FLEET_DEFAULT, False, False),
                ("qwen4", "qwen3.8:27b", True, False)):
            with self.subTest(old=old_model, new=new_model, attach=attach), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                home = root / "fleet"
                home.mkdir(mode=0o700)
                (home / ".pushbutton-fleet").write_text("saved")
                (home / "session-evidence").write_text("preserve")
                units = root / "systemd/user"
                units.mkdir(parents=True)
                name = "pushbutton-hermes-" + hashlib.sha256(str(home).encode()).hexdigest()[:16] + ".service"
                unit = units / name
                old = fleet.persistent_unit(home, [old_model, "--gpus", "6", "--persistent"], root, {})
                unit.write_text(old)

                def ready(pid):
                    (home / ".fleet-ready").write_text(json.dumps({
                        "pid": pid, "owner": str(home), "source": str(home),
                        "coder_url": "http://127.0.0.1:19286/v1", "hermes": "hermes"}))

                ready(123)
                state = {"ActiveState": "active", "MainPID": "123"}
                operations = []

                def run(command, **kwargs):
                    operation = command[2]
                    operations.append(operation)
                    if operation == "stop":
                        self.assertEqual(command[3], name)
                        self.assertEqual(unit.read_text(), old)
                        self.assertGreaterEqual(kwargs["timeout"], 120)
                        state.update(ActiveState="inactive", MainPID="0")
                    elif operation == "enable":
                        self.assertEqual(command[3:], ["--now", name])
                        self.assertEqual(fleet.saved_service_models(unit.read_text(), home),
                                         (fleet.resolve_fleet_model(new_model),) * 2)
                        self.assertIn("WorkingDirectory=" + str(root), unit.read_text())
                        state.update(ActiveState="active", MainPID="456")
                        ready(456)
                    return SimpleNamespace(returncode=0, stdout="\n".join(
                        f"{k}={v}" for k, v in state.items()) + "\n", stderr="")

                argv = [new_model, "--gpus", "6", "--persistent", "--tui", "--resume", "latest"]
                if attach:
                    argv.append("--attach")
                model = fleet.resolve_fleet_model(new_model)
                args = SimpleNamespace(fleet_home=home, attach=attach, resume="latest", tui=True,
                                       explicit_model=True, model=model, approval_model=model)
                with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(root)}), \
                     patch.object(fleet, "ensure_user_systemd"), \
                     patch.object(fleet.subprocess, "run", side_effect=run), \
                     patch.object(fleet, "refresh_managed_kanban_notifications") as migration, \
                 patch.object(fleet, "attach_persistent_frontend", return_value=0) as frontend:
                    self.assertEqual(fleet.launch_persistent(args, argv), 0)
                self.assertEqual((home / "session-evidence").read_text(), "preserve")
                self.assertEqual(frontend.call_args.args[0], ["hermes", "--tui", "--resume", "latest"])
                if restart:
                    self.assertEqual([op for op in operations if op != "show"],
                                     ["stop", "daemon-reload", "enable"])
                else:
                    self.assertEqual(unit.read_text(), old)
                    self.assertTrue(all(op == "show" for op in operations))

    def test_saved_service_models_handles_default_and_reviewer_override(self):
        home = Path("/tmp/fleet with spaces")
        unit = fleet.persistent_unit(home, ["--persistent", "--gpus", "6"], Path("/tmp"), {})
        self.assertEqual(fleet.saved_service_models(unit, home), (fleet.QWEN4_FLEET_DEFAULT,) * 2)
        unit = fleet.persistent_unit(home, ["--gpus", "6", "qwen3.8:27b", "--approval-model", "qwen4"],
                                     Path("/tmp"), {})
        self.assertEqual(fleet.saved_service_models(unit, home), ("qwen3.8:27b", fleet.QWEN4_FLEET_DEFAULT))
        with self.assertRaisesRegex(RuntimeError, "left unchanged"):
            fleet.saved_service_models(unit, Path("/tmp/other"))
        with self.assertRaisesRegex(RuntimeError, "left unchanged"):
            fleet.saved_service_models("not a managed unit", home)

    def test_operator_defaults_preserve_explicit_settings_and_are_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            fleet.write_fleet_config(home, {"display": {"busy_input_mode": "queue",
                                                         "busy_ack_enabled": False,
                                                         "other": "keep"}})
            path = home / "config.yaml"
            original = path.read_bytes()
            fleet.refresh_managed_operator_defaults(home, home, home)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(home.glob("config.before-resume-*")), [])

    def test_operator_defaults_preserve_other_display_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            fleet.write_fleet_config(home, {"display": {"other": "keep"}})
            fleet.refresh_managed_operator_defaults(home, home, home)
            path = home / "config.yaml"
            self.assertEqual(json.loads(path.read_text())["display"], {
                "other": "keep", "busy_input_mode": "interrupt", "busy_ack_enabled": True})
            original = path.read_bytes()
            backups = list(home.glob("config.before-resume-*"))
            fleet.refresh_managed_operator_defaults(home, home, home)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(home.glob("config.before-resume-*")), backups)

    def test_live_worker_control_pauses_and_restores_without_restart(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / ".pushbutton-fleet").write_text("saved")
            (home / ".fleet-ready").write_text(json.dumps({
                "pid": 123, "owner": str(home), "source": str(home),
                "worker_limit": 6, "elastic_workers": True}))
            fleet.write_fleet_config(home, {"kanban": {"max_in_progress": 6, "max_spawn": 6}})
            with patch.object(fleet, "ensure_user_systemd"), \
                 patch.object(fleet.subprocess, "run", return_value=SimpleNamespace(
                    stdout="ActiveState=active\nMainPID=123\n")) as call:
                self.assertEqual(fleet.set_live_workers(SimpleNamespace(fleet_home=home, workers=0)), 0)
                self.assertEqual(json.loads((home / "config.yaml").read_text())["kanban"],
                                 {"max_in_progress": 6, "max_spawn": 0})
                self.assertEqual(fleet.set_live_workers(SimpleNamespace(fleet_home=home, workers=4)), 0)
                self.assertEqual(json.loads((home / "config.yaml").read_text())["kanban"],
                                 {"max_in_progress": 4, "max_spawn": 4})
                with self.assertRaisesRegex(RuntimeError, "0–6"):
                    fleet.set_live_workers(SimpleNamespace(fleet_home=home, workers=7))
                self.assertTrue(all(c.args[0][2] == "show" for c in call.call_args_list))

    def test_persistent_service_failure_surfaces_journal(self):
        from types import SimpleNamespace
        outputs = [
            SimpleNamespace(stdout="Active: failed (Result: exit-code)", stderr=""),
            SimpleNamespace(stdout="Insufficient free VRAM on requested GPU", stderr=""),
        ]
        with patch.object(fleet.subprocess, "run", side_effect=outputs) as run:
            error = fleet.persistent_service_failure("pushbutton-test.service", "Fleet stopped")
            self.assertIn("Insufficient free VRAM", str(error))
            self.assertIn("Active: failed", str(error))
            self.assertIn("Fleet stopped", str(error))
            self.assertEqual(run.call_args_list[1].args[0][:4],
                             ["journalctl", "--user", "-u", "pushbutton-test.service"])

    def test_persistent_failure_reads_private_log_without_journal(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "fleet-service.log").write_text("No fitting GPU allocation\n")
            with patch.object(fleet.subprocess, "run", return_value=SimpleNamespace(
                    stdout="Active: failed", stderr="")) as run:
                error = fleet.persistent_service_failure("test.service", "Fleet stopped", home)
                self.assertIn("No fitting GPU allocation", str(error))
                self.assertIn(str(home / "fleet-service.log"), str(error))
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][0], "systemctl")

    def test_vulkan_refuses_multi_gpu_or_scheduler_mask(self):
        from types import SimpleNamespace
        args = SimpleNamespace(allow_vulkan=True, gpus=None, mtp=0, model="tiny")
        for devices, env in (("GPU-a GPU-b", {}), ("GPU-a", {"CUDA_VISIBLE_DEVICES": "0"}),
                             ("GPU-a", {"SLURM_JOB_ID": "42"})):
            with self.subTest(devices=devices, env=env), \
                 patch.dict(os.environ, env, clear=True), \
                 patch.object(fleet.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
                 patch.object(fleet.subprocess, "check_output", return_value=devices), ExitStack() as stack:
                with self.assertRaisesRegex(fleet.FleetAllocationError, "unmasked single"):
                    fleet.run(args, stack)

    def test_vulkan_worker_preserves_residency_gate(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack, \
             patch.object(fleet.subprocess, "Popen", return_value=Mock(poll=lambda: None)) as popen, \
             patch.object(fleet, "stop_worker"), \
             patch.object(fleet, "api", side_effect=[{}, {"models": [{"name": "tiny"}]},
                                                    {}, {"models": []}]):
            with self.assertRaisesRegex(RuntimeError, "No GPU-resident model"):
                fleet.start_worker(stack, "GPU-a", 19280, "tiny", 65536, Path(tmp),
                                   "ollama", slots=2, allow_vulkan=True)
            env = popen.call_args.kwargs["env"]
            self.assertEqual(env["OLLAMA_VULKAN"], "1")
            self.assertEqual(env["GGML_VK_VISIBLE_DEVICES"], "0")
            self.assertNotIn("CUDA_VISIBLE_DEVICES", env)

    def test_persistent_service_refuses_slurm_allocation(self):
        from types import SimpleNamespace
        with patch.dict(os.environ, {"SLURM_JOB_ID": "42"}), \
             patch.object(fleet, "ensure_user_systemd") as manager:
            with self.assertRaisesRegex(RuntimeError, "Slurm GPU allocation"):
                fleet.launch_persistent(SimpleNamespace(), ["--persistent"])
            manager.assert_not_called()

    def test_systemd_state_includes_restart_result(self):
        from types import SimpleNamespace
        def ctl(*args, **kwargs):
            return SimpleNamespace(returncode=0, stdout="MainPID=0\nActiveState=failed\nSubState=failed\nResult=start-limit-hit\n")
        state = fleet.systemd_service_state(ctl, "test.service")
        self.assertEqual(state["Result"], "start-limit-hit")
        self.assertEqual(state["ActiveState"], "failed")

    def test_persistent_frontend_reattaches_installer_stdin(self):
        launch = ["hermes", "--tui"]
        env = {"HERMES_HOME": "/private/fleet"}
        with tempfile.TemporaryFile(mode="w+b") as device:
            with patch.object(fleet.sys.stdin, "isatty", return_value=False), \
                 patch("builtins.open", return_value=device) as opened, \
                 patch.object(fleet.subprocess, "call", return_value=0) as call:
                self.assertEqual(fleet.attach_persistent_frontend(launch, env), 0)
                opened.assert_called_once_with("/dev/tty", "rb", buffering=0)
                call.assert_called_once_with(launch, env=env, stdin=device)
                self.assertTrue(device.closed)

    def test_persistent_frontend_direct_terminal(self):
        with patch.object(fleet.sys.stdin, "isatty", return_value=True), \
             patch.object(fleet.subprocess, "call", return_value=0) as call:
            self.assertEqual(fleet.attach_persistent_frontend(["hermes", "--tui"], {}), 0)
            call.assert_called_once_with(["hermes", "--tui"], env={}, stdin=None)

    def test_persistent_frontend_no_terminal_leaves_service_running(self):
        with patch.object(fleet.sys.stdin, "isatty", return_value=False), \
             patch("builtins.open", side_effect=OSError("no terminal")), \
             patch.object(fleet.subprocess, "call") as call:
            with self.assertRaisesRegex(RuntimeError, "Fleet remains running"):
                fleet.attach_persistent_frontend(["hermes", "--tui"], {})
            call.assert_not_called()

    def test_persistent_service_args_and_unit(self):
        home = Path("/tmp/private fleet")
        argv = ["tiny", "--gpus", "8", "--persistent", "--tui", "--fleet-home",
                str(home), "--resume", "latest"]
        self.assertEqual(fleet.service_arguments(argv, home),
                         ["tiny", "--gpus", "8", "--fleet-home", str(home), "--fleet-service"])
        unit = fleet.persistent_unit(home, argv, Path("/tmp/project%name"),
                                    {"PATH": "/bin", "OPENAI_API_KEY": "private-secret"})
        self.assertIn("StandardOutput=append:/tmp/private fleet/fleet-service.log", unit)
        self.assertIn("StandardError=inherit", unit)
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("RestartPreventExitStatus=78", unit)
        self.assertIn("WantedBy=default.target", unit)
        self.assertIn("\nWorkingDirectory=/tmp/project%%name\n", unit)
        self.assertNotIn("private-secret", unit)
        self.assertNotIn('"--tui"', unit)
        self.assertNotIn('"--resume"', unit)
        self.assertIn('"--fleet-service"', unit)

    def test_persistent_unit_passes_systemd_verify(self):
        import shutil
        verifier = shutil.which("systemd-analyze")
        if not verifier:
            self.skipTest("systemd-analyze not installed")
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp) / "project with spaces%name"
            cwd.mkdir()
            unit = Path(tmp) / "pushbutton-test.service"
            unit.write_text(fleet.persistent_unit(Path(tmp), ["tiny", "--persistent"],
                                                  cwd, {"PATH": "/usr/bin:/bin"}))
            result = subprocess.run([verifier, "verify", str(unit)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_persistent_team_reuses_home_and_caps_workers(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            env = fleet.fleet_env(home, home, home / "install", "http://127.0.0.1:19288/v1")
            def fake_run(argv, **kwargs):
                if argv[1:3] == ["profile", "create"]:
                    (home / "profiles" / argv[3]).mkdir(parents=True)
                return SimpleNamespace(returncode=0, stdout="[]")
            config = {"model": {"default": "tiny", "base_url": "http://127.0.0.1:19288/v1"},
                      "delegation": {"base_url": "http://127.0.0.1:19288/worker/v1"},
                      "approvals": {"mode": "smart"}}
            with patch.object(fleet.subprocess, "run", side_effect=fake_run) as run:
                fleet.setup_kanban_team("hermes", home, config, env, home, home, 7)
                self.assertEqual(len(list((home / "profiles").iterdir())), len(fleet.FLEET_ROLES))
                manager = json.loads((home / "config.yaml").read_text())
                self.assertEqual(manager["kanban"]["max_in_progress"], 6)
                self.assertEqual(manager["kanban"]["orchestrator_profile"], "default")
                self.assertFalse(manager["kanban"]["auto_subscribe_on_create"])
                worker = home / "profiles/pushbutton-reviewer"
                self.assertEqual(json.loads((worker / "config.yaml").read_text())["model"]["base_url"],
                                 "http://127.0.0.1:19288/worker/v1")
                soul = worker / "SOUL.md"
                soul.write_text("custom persona")
                fleet.write_fleet_config(home, {"kanban": {"max_spawn": 0}})
                fleet.setup_kanban_team("hermes", home, config, env, home, home, 3)
                self.assertEqual(soul.read_text(), "custom persona")
                self.assertEqual(json.loads((home / "config.yaml").read_text())["kanban"]["max_in_progress"], 2)
                self.assertEqual(json.loads((home / "config.yaml").read_text())["kanban"]["max_spawn"], 0)
                self.assertFalse(json.loads((worker / "config.yaml").read_text())["kanban"]["dispatch_in_gateway"])
                self.assertEqual(sum(c.args[0][1:3] == ["profile", "create"] for c in run.call_args_list), len(fleet.FLEET_ROLES))
                self.assertEqual(sum(c.args[0][1:3] == ["kanban", "notify-list"] for c in run.call_args_list), 4)

    def test_kanban_notification_migration_is_scoped_and_idempotent(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            fleet.write_fleet_config(home, {"kanban": {"max_spawn": 4}})
            env = fleet.fleet_env(home, home, home)
            row = {"task_id": "t_local", "platform": "local", "chat_id": "local-session",
                   "chat_type": "dm", "thread_id": "", "notifier_profile": "default",
                   "user_id": "uid:1002", "delivery_mode": "notify+wake", "last_event_id": 42}
            rows = [row, dict(row, task_id="t_wake", delivery_mode="wake"),
                    dict(row, task_id="t_passive", delivery_mode="notify"),
                    dict(row, task_id="t_external", platform="telegram"),
                    dict(row, task_id="t_other", notifier_profile="custom"),
                    dict(row, task_id="t_thread", thread_id="thread")]
            def fake_run(argv, **kwargs):
                self.assertEqual(kwargs["env"]["HERMES_KANBAN_HOME"], str(home))
                if argv[2] == "notify-list":
                    return SimpleNamespace(stdout=json.dumps(rows))
                self.assertEqual(argv[2], "notify-subscribe")
                self.assertIn(argv[3], ("t_local", "t_wake"))
                self.assertEqual(argv[argv.index("--delivery-mode") + 1], "notify")
                self.assertEqual(argv[argv.index("--user-id") + 1], "uid:1002")
                next(r for r in rows if r["task_id"] == argv[3])["delivery_mode"] = "notify"
                return SimpleNamespace(stdout="")
            with patch.object(fleet.subprocess, "run", side_effect=fake_run) as run:
                self.assertTrue(fleet.refresh_managed_kanban_notifications("hermes", home, home, home, env))
                self.assertEqual(run.call_count, 4)
                self.assertTrue(fleet.refresh_managed_kanban_notifications("hermes", home, home, home, env))
                self.assertEqual(run.call_count, 6)
            self.assertEqual([r["delivery_mode"] for r in rows],
                             ["notify", "notify", "notify", "notify+wake", "notify+wake", "notify+wake"])
            self.assertTrue(all(r["last_event_id"] == 42 for r in rows))
            self.assertEqual(json.loads((home / "config.yaml").read_text())["kanban"],
                             {"max_spawn": 4, "auto_subscribe_on_create": False})
            fleet.write_fleet_config(home, {"kanban": {"auto_subscribe_on_create": True}})
            with patch.object(fleet.subprocess, "run") as run:
                self.assertTrue(fleet.refresh_managed_kanban_notifications("hermes", home, home, home, env))
                run.assert_not_called()

    def test_kanban_notification_migration_failure_leaves_fleet_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            fleet.write_fleet_config(home, {"kanban": {"auto_subscribe_on_create": False}})
            with patch.object(fleet.subprocess, "run",
                              side_effect=subprocess.TimeoutExpired("hermes", 30)):
                self.assertFalse(fleet.refresh_managed_kanban_notifications("hermes", home, home, home,
                                                                           fleet.fleet_env(home, home, home)))

    def test_qwen4_alias_and_explicit_tags(self):
        self.assertEqual(fleet.resolve_fleet_model("qwen4"), "fabricaai/qwen4-unsloth:ud-iq3_s-q8")
        self.assertEqual(fleet.resolve_fleet_model("fabricaai/qwen4-gsq:iq3_s-bf16"), "fabricaai/qwen4-gsq:iq3_s-bf16")
        self.assertEqual(fleet.resolve_fleet_model("qwen4:latest"), "qwen4:latest")
        self.assertEqual(fleet.resolve_fleet_model("qwen4-vision"), fleet.QWEN4_VISION_MODEL)
        self.assertEqual(fleet.resolve_fleet_model("qwen3.8:27b"), "qwen3.8:27b")

    def test_qwen4_full_layers_with_host_engram(self):
        worker = {"size": 57_000_000_000, "size_vram": 16_000_000_000}
        self.assertIn("42/42", fleet.verify_gpu_residency(
            fleet.QWEN4_FLEET_DEFAULT, worker, "offloaded 42/42 layers to GPU"))
        with self.assertRaisesRegex(RuntimeError, "only 23/42"):
            fleet.verify_gpu_residency(fleet.QWEN4_FLEET_DEFAULT, worker,
                "offloaded 42/42 layers to GPU\noffloaded 23/42 layers to GPU")
        with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
            fleet.verify_gpu_residency(fleet.QWEN4_FLEET_DEFAULT, worker, "")
        with self.assertRaisesRegex(RuntimeError, "No GPU"):
            fleet.verify_gpu_residency(fleet.QWEN4_FLEET_DEFAULT, {"size_vram": 0},
                                       "offloaded 42/42 layers to GPU")
        with self.assertRaisesRegex(RuntimeError, "not fully"):
            fleet.verify_gpu_residency("qwen3.8:27b", worker, "offloaded 42/42 layers to GPU")

    def test_stale_log_does_not_certify_current_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "runner.log"
            log.write_text("offloaded 42/42 layers to GPU\n")
            start = log.stat().st_size
            with log.open("a") as f:
                f.write("current runner started\n")
            self.assertNotIn("42/42", fleet.current_runner_log(log, start))

    def test_user_local_hermes_is_discovered_without_installing(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            binary = home / ".local/bin/hermes"
            binary.parent.mkdir(parents=True)
            binary.write_text("#!/bin/sh\nexit 0\n")
            binary.chmod(0o755)
            with patch.object(fleet.Path, "home", return_value=home), \
                 patch.dict(os.environ, {"PATH": "/nonexistent", "HERMES_HOME": str(home / ".hermes")}), \
                 patch.object(fleet.subprocess, "run") as run:
                self.assertEqual(fleet.ensure_hermes(), str(binary))
                run.assert_not_called()

    def test_missing_hermes_bootstraps_without_interactive_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            binary = home / ".local/bin/hermes"
            original_which = fleet.shutil.which
            calls = []
            def which(name):
                return "/usr/bin/" + name if name in ("curl", "bash") else original_which(name)
            def run(args, **kwargs):
                calls.append(args)
                self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
                if args[0] == "bash":
                    guard = Path(kwargs["env"]["PATH"].split(os.pathsep)[0])
                    self.assertEqual((guard / "sudo").read_text(), "#!/bin/sh\nexit 126\n")
                    self.assertTrue(os.access(guard / "sudo", os.X_OK))
                    binary.parent.mkdir(parents=True)
                    binary.write_text("#!/bin/sh\nexit 0\n")
                    binary.chmod(0o755)
            with patch.object(fleet.Path, "home", return_value=home), \
                 patch.dict(os.environ, {"PATH": "/nonexistent", "HERMES_HOME": str(home / ".hermes"),
                                         "PUSHBUTTON_ALLOW_SYSTEM_INSTALL": "0"}), \
                 patch.object(fleet.shutil, "which", side_effect=which), \
                 patch.object(fleet.subprocess, "run", side_effect=run):
                self.assertEqual(fleet.ensure_hermes(), str(binary))
            self.assertEqual(len(calls), 2)
            self.assertIn("--non-interactive", calls[1])
            self.assertIn("--no-gateway-service", calls[1])
            self.assertNotIn("sudo", calls[1])

    def test_qwen4_preflight_rejects_occupied_card(self):
        with patch.object(fleet.subprocess, "check_output",
                          return_value="GPU-a, 32501, 3599\nGPU-b, 32501, 30000\n"):
            with self.assertRaisesRegex(RuntimeError, "Insufficient free VRAM on 1/2"):
                fleet.gpu_memory_preflight(["GPU-a", "GPU-b"],
                    fleet.QWEN4_FLEET_DEFAULT, fleet.QWEN4_FLEET_DEFAULT, 65536)
            fleet.gpu_memory_preflight(["GPU-a", "GPU-b"],
                    fleet.QWEN4_FLEET_DEFAULT, fleet.QWEN4_FLEET_DEFAULT, 65536, 0)

    def test_qwen4_preflight_accepts_idle_cards(self):
        with patch.object(fleet.subprocess, "check_output",
                          return_value="GPU-a, 32501, 30000\nGPU-b, 32501, 31000\n"):
            fleet.gpu_memory_preflight(["GPU-a", "GPU-b"],
                fleet.QWEN4_FLEET_DEFAULT, fleet.QWEN4_FLEET_DEFAULT, 65536)

    def test_preflight_preserves_other_model_choice(self):
        with patch.object(fleet.subprocess, "check_output",
                          return_value="GPU-a, 32501, 3599\nGPU-b, 32501, 30000\n"):
            fleet.gpu_memory_preflight(["GPU-a", "GPU-b"], "tiny", "tiny", 65536)
            with self.assertRaisesRegex(RuntimeError, "Insufficient"):
                fleet.gpu_memory_preflight(["GPU-a", "GPU-b"], "tiny", "tiny", 65536, 4000)

    def test_auto_context_and_threads(self):
        self.assertEqual(fleet.auto_context(30000, 3), 524288)
        self.assertEqual(fleet.auto_context(22000, 3), 131072)
        self.assertEqual(fleet.auto_context(18432), 65536)
        with patch.object(fleet.os, "sched_getaffinity", return_value=set(range(96))):
            self.assertEqual(fleet.thread_budget(12), 8)
            self.assertEqual(fleet.thread_budget(16), 6)

    def test_qwen38_auto_prefers_native_context_on_a100(self):
        model = fleet.QWEN38_NATIVE_MODEL
        with patch.object(fleet, "gpu_memory_inventory",
                          return_value={"a": (81920, 81000), "b": (81920, 81000)}):
            self.assertEqual(fleet.gpu_memory_preflight(["a", "b"], model, model, "auto"), 262144)
            self.assertEqual(fleet.gpu_memory_preflight(["a"], model, model, "auto"), 262144)

    def test_qwen38_approval_context_independent(self):
        model = fleet.QWEN38_NATIVE_MODEL
        with patch.object(fleet, "gpu_memory_inventory",
                          return_value={"a": (81920, 81000), "b": (32768, 30000)}):
            self.assertEqual(fleet.gpu_memory_preflight(["a", "b"], model, model, "auto"), 262144)
            with self.assertRaisesRegex(RuntimeError, "Insufficient"):
                fleet.gpu_memory_preflight(["a", "b"], model, model, 262144,
                                            approval_context=262144, approval_slots=2)

    def test_qwen38_auto_accounts_for_shared_approval_slot(self):
        model = fleet.QWEN38_NATIVE_MODEL
        with patch.object(fleet, "gpu_memory_inventory",
                          return_value={"a": (81920, 48000)}):
            self.assertEqual(fleet.gpu_memory_preflight(["a"], model, model, "auto"), 131072)
            with self.assertRaisesRegex(RuntimeError, "Insufficient"):
                fleet.gpu_memory_preflight(["a"], model, model, 262144)
            self.assertEqual(fleet.gpu_memory_preflight(["a"], model, model, 131072), 131072)

    def test_qwen38_small_card_preserves_legacy_64k(self):
        model = fleet.QWEN38_NATIVE_MODEL
        with patch.object(fleet, "gpu_memory_inventory",
                          return_value={"a": (32768, 32000)}):
            self.assertEqual(fleet.gpu_memory_preflight(["a"], model, model, "auto"), 65536)

    def test_mtp_alias_uses_existing_digest(self):
        model = fleet.QWEN4_FLEET_DEFAULT
        tags = [{"name": model, "digest": "abc"}]
        metadata = {"model_info": {"general.architecture": "qwen4exp", "qwen4exp.nextn_predict_layers": 1}}
        with patch.object(fleet, "api", side_effect=[metadata, {"status": "success"}]) as api:
            alias = fleet.prepare_mtp_model("url", model, tags, 3)
            self.assertTrue(alias.startswith("pushbutton/qwen4-fleet:mtp3-"))
            self.assertEqual(api.call_args.args[2]["from"], model)
            self.assertEqual(api.call_args.args[2]["parameters"], {"draft_num_predict": 3})
        with patch.object(fleet, "api", return_value=metadata) as api:
            self.assertEqual(fleet.prepare_mtp_model("url", model, tags + [{"name": alias}], 3), alias)
            self.assertEqual(api.call_count, 1)
        with patch.object(fleet, "api", return_value={"model_info": {}}):
            with self.assertRaisesRegex(RuntimeError, "embedded MTP head"):
                fleet.prepare_mtp_model("url", model, tags, 3)

    def test_dedicated_classifier_uses_independent_context_and_slots(self):
        with patch.object(fleet.subprocess, "check_output",
                          return_value="GPU-a, 32501, 30000\nGPU-b, 32501, 21000\n"):
            self.assertEqual(fleet.gpu_memory_preflight(["GPU-a", "GPU-b"],
                fleet.QWEN4_FLEET_DEFAULT, fleet.QWEN4_FLEET_DEFAULT,
                "auto", None, 3, 65536, 2), 524288)
            with self.assertRaisesRegex(RuntimeError, "Insufficient"):
                fleet.gpu_memory_preflight(["GPU-a", "GPU-b"],
                    fleet.QWEN4_FLEET_DEFAULT, fleet.QWEN4_FLEET_DEFAULT,
                    524288, None, 3, None, 2)

    def test_batch_alias_sets_only_requested_runtime_parameters(self):
        model = fleet.QWEN4_FLEET_DEFAULT
        with patch.object(fleet, "api", return_value={"status": "success"}) as api:
            alias = fleet.prepare_mtp_model("url", model, [{"name": model, "digest": "abc"}], 0, 1024)
            self.assertIn("mtp0-b1024", alias)
            self.assertEqual(api.call_args.args[2]["parameters"], {"draft_num_predict": 0, "num_batch": 1024})

    def test_affinity_prefers_matching_idle_replica(self):
        from coder_local_lb import Pool, prompt_fingerprint
        backends = [{"url": "a"}, {"url": "b"}]
        pool = Pool(backends, least_busy=True, prefix_affinity=True)
        def prompt(text, extra=False):
            messages = [{"role": "system", "content": "system"}, {"role": "user", "content": text}]
            if extra:
                messages.append({"role": "assistant", "content": "reply"})
            return prompt_fingerprint({"model": "model", "messages": messages})
        x = prompt("first")
        a = pool.next(x)
        pool.release(a, x, True)
        y = prompt("other")
        b = pool.next(y)
        self.assertIsNot(a, b)
        pool.release(b, y, True)
        self.assertIs(pool.next(prompt("first", True)), a)
        # Busy affinity target must not delay an unrelated or concurrent request.
        self.assertIs(pool.next(x), b)
        pool.release(a)
        pool.release(b)
        self.assertEqual(pool.stats()["prefix_affinity_hits"], 1)

    def test_port_preflight_rejects_listener_but_accepts_time_wait(self):
        with socket.socket() as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind(("127.0.0.1", 0))
            port = server.getsockname()[1]
            server.listen()
            with self.assertRaisesRegex(RuntimeError, f"Port {port} is occupied"):
                fleet.check_ports(port, 1)
            with socket.create_connection(("127.0.0.1", port)) as client:
                conn, _ = server.accept()
                # Server actively closes first, leaving server-side TIME_WAIT.
                conn.close()
                self.assertEqual(client.recv(1), b"")
        fleet.check_ports(port, 1)

    def test_port_locks_release_on_exit(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(fleet.Path, "home", return_value=Path(temp)):
            with ExitStack() as stack:
                fleet.lock_ports(stack, 19280, 2)
                with ExitStack() as other, self.assertRaisesRegex(RuntimeError, "reserving port 19281"):
                    fleet.lock_ports(other, 19281, 2)
            with ExitStack() as stack:
                fleet.lock_ports(stack, 19280, 2)

    def test_worker_teardown_includes_child_after_parent_exits(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "child"
            token = "test-private-fleet"
            env = dict(os.environ, PUSHBUTTON_FLEET_WORKER=token)
            code = ("import subprocess,sys; "
                    "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
                    "open(sys.argv[1],'w').write(str(p.pid))")
            proc = subprocess.Popen([sys.executable, "-c", code, str(report)],
                                    env=env, start_new_session=True)
            try:
                proc.wait(timeout=5)
                self.assertTrue(report.exists())
                self.assertTrue(fleet.owned_worker_group(proc.pid, token))
                self.assertFalse(fleet.owned_worker_group(proc.pid, "wrong-token"))
                fleet.stop_worker(proc, token)
                self.assertFalse(fleet.owned_worker_group(proc.pid, token))
            finally:
                fleet.stop_worker(proc, token)

    def test_shared_classifier_reserves_coding_capacity(self):
        from coder_local_lb import Pool
        import threading
        pool = Pool([{"url": "one"}], least_busy=True, max_inflight=1)
        first = pool.next()
        admitted = threading.Event()
        def request():
            second = pool.next()
            admitted.set()
            pool.release(second)
        t = threading.Thread(target=request)
        t.start()
        try:
            self.assertFalse(admitted.wait(.1))
        finally:
            pool.release(first)
            t.join(2)
        self.assertTrue(admitted.is_set())
        self.assertGreater(fleet.estimated_qwen4_vram(65536, slots=2), fleet.estimated_qwen4_vram(65536))

    def test_single_gpu_wires_same_model_and_two_slots(self):
        from types import SimpleNamespace
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(gpus=1, port_base=32000, model="tiny", approval_model="tiny",
                context=65536, min_free_vram_mib=None, mtp=0, threads=1,
                log_dir=root, ollama_no_update=True, tui=False)
            captured = {}
            def fake_popen(*args, **kwargs):
                from unittest.mock import Mock
                captured.update(json.loads((Path(kwargs["env"]["HERMES_HOME"]) / "config.yaml").read_text()))
                proc = Mock()
                proc.wait.return_value = 0
                proc.poll.return_value = 0
                return proc
            with patch.object(fleet.shutil, "which", return_value="present"), \
                 patch.object(fleet.subprocess, "check_output", return_value="GPU-a\n"), \
                 patch.object(fleet, "gpu_memory_preflight", return_value=65536), \
                 patch.object(fleet, "lock_ports"), patch.object(fleet, "check_ports"), \
                 patch.object(fleet, "ensure_hermes", return_value="hermes"), \
                 patch.object(fleet, "legacy_gpu_arches", return_value=[]), \
                 patch.object(fleet, "ensure_ollama", return_value="ollama"), \
                 patch.object(fleet, "start_worker", return_value=("http://127.0.0.1:32000", "tiny")) as worker, \
                 patch.object(fleet, "ThreadingHTTPServer") as server, \
                 patch.object(fleet.subprocess, "Popen", side_effect=fake_popen), \
                 patch.dict(os.environ, {"OLLAMA_MODELS": str(root), "PUSHBUTTON_FLEET_STATE_DIR": str(root / "state")}), ExitStack() as stack:
                server.return_value.server_port = 32001
                self.assertEqual(fleet.run(args, stack), 0)
                self.assertEqual(worker.call_args.args[-1], 2)
                self.assertEqual(captured["auxiliary"]["approval"]["base_url"], "http://127.0.0.1:32000/v1")
                self.assertEqual(captured["model"]["base_url"], "http://127.0.0.1:32001/v1")
                self.assertEqual(captured["approvals"]["mode"], "smart")

    def test_process_guard_uses_only_dry_run_and_fails_closed(self):
        from types import SimpleNamespace
        with patch.object(fleet.subprocess, "run", return_value=SimpleNamespace(
                returncode=3, stdout='{"verdict":"user-deny"}')) as run:
            fleet.verify_process_guard("hermes", {})
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                self.assertEqual(call.args[0][1:5], ["approvals", "test", "--json", "--"])
        with patch.object(fleet.subprocess, "run", return_value=SimpleNamespace(
                returncode=0, stdout='{"verdict":"allow"}')):
            with self.assertRaisesRegex(RuntimeError, "did not confirm"):
                fleet.verify_process_guard("hermes", {})

    def test_fleet_session_storage_and_lock(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,
                {"PUSHBUTTON_FLEET_STATE_DIR": temp}):
            with ExitStack() as stack:
                saved = fleet.fleet_session_home(SimpleNamespace(), stack)
                (saved / "scratch.txt").write_text("keep")
                with ExitStack() as other, self.assertRaisesRegex(RuntimeError, "Another fleet"):
                    fleet.fleet_session_home(SimpleNamespace(fleet_home=saved, resume="latest"), other)
            self.assertEqual((saved / "scratch.txt").read_text(), "keep")
            with ExitStack() as stack:
                self.assertEqual(fleet.fleet_session_home(
                    SimpleNamespace(fleet_home=saved, resume="latest"), stack), saved)
            with ExitStack() as stack:
                ephemeral = fleet.fleet_session_home(SimpleNamespace(self_test=True), stack)
                self.assertTrue(ephemeral.exists())
            self.assertFalse(ephemeral.exists())

    def test_resume_config_preserves_other_settings_and_denials(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            fleet.write_fleet_config(home, {"approvals":{"mode":"smart","deny":["keep"]},
                "model":{"base_url":"old","custom_setting":True}})
            fleet.write_fleet_config(home, {"approvals":{"mode":"smart","deny":["new"]},
                "model":{"base_url":"new"}})
            config = json.loads((home / "config.yaml").read_text())
            self.assertEqual(config["approvals"]["deny"], ["keep","new"])
            self.assertTrue(config["model"]["custom_setting"])
            self.assertEqual(config["model"]["base_url"],"new")
            self.assertEqual(len(list(home.glob("config.before-resume-*.json"))),1)


    def test_resume_native_yaml_preserves_state_and_backup(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            path = home / "config.yaml"
            original = b"# native Hermes config\r\nmodel:\r\n  base_url: old\r\n  custom_setting: true\r\napprovals:\r\n  deny: [keep]\r\nmemory:\r\n  enabled: true\r\n"
            path.write_bytes(original)
            (home / "scratch.txt").write_text("keep")
            # No-op must not reformat even a native YAML file.
            fleet.write_fleet_config(home, {"model": {"base_url": "old"}})
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(list(home.glob("config.before-resume-*")))
            update = {"model": {"base_url": "new"}, "approvals": {"mode": "smart", "deny": ["new", "keep"]}}
            fleet.write_fleet_config(home, update)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["model"], {"base_url": "new", "custom_setting": True})
            self.assertEqual(saved["approvals"]["deny"], ["keep", "new"])
            self.assertTrue(saved["memory"]["enabled"])
            self.assertEqual((home / "scratch.txt").read_text(), "keep")
            backups = list(home.glob("config.before-resume-*.yaml"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), original)
            self.assertEqual(backups[0].stat().st_mode & 0o777, 0o600)
            fleet.write_fleet_config(home, update)
            self.assertEqual(len(list(home.glob("config.before-resume-*"))), 1)

    def test_invalid_native_yaml_is_not_changed(self):
        for original in ("model: [broken", "- not a mapping", "model: one\nmodel: two\n",
                         "approvals:\n  deny: not-a-list\n", "custom:\n  1: value\n"):
            with self.subTest(original=original), tempfile.TemporaryDirectory() as temp:
                home = Path(temp)
                path = home / "config.yaml"
                path.write_text(original)
                with self.assertRaises(RuntimeError):
                    fleet.write_fleet_config(home, {"model": {"base_url": "new"}})
                self.assertEqual(path.read_text(), original)
                self.assertFalse(list(home.glob("config.before-resume-*")))

    def test_native_yaml_uses_hermes_runtime_if_bootstrap_lacks_dependency(self):
        with patch("importlib.util.find_spec", return_value=None), \
             patch("hermes_runtime_python.select_runtime", return_value=(sys.executable, dict(os.environ))) as select:
            owner = Path("/example/hermes")
            source = owner / "hermes-agent"
            self.assertEqual(fleet.decode_fleet_yaml("model:\n  default: local\n", owner, source),
                             {"model": {"default": "local"}})
            select.assert_called_once_with(source, owner, os.environ)

    def test_invalid_config_fails_before_ollama_provisioning(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            home = root / "fleet"
            home.mkdir(mode=0o700)
            (home / ".pushbutton-fleet").write_text("saved")
            path = home / "config.yaml"
            path.write_text("model: [broken")
            args = SimpleNamespace(gpus=1, port_base=32000, model="tiny", approval_model="tiny",
                context=65536, min_free_vram_mib=None, mtp=0, threads=1,
                log_dir=root, fleet_home=home, ollama_no_update=True, tui=False)
            with patch.object(fleet.shutil, "which", return_value="present"), \
                 patch.object(fleet.subprocess, "check_output", return_value="GPU-a\n"), \
                 patch.object(fleet, "gpu_memory_preflight", return_value=65536), \
                 patch.object(fleet, "lock_ports"), patch.object(fleet, "check_ports"), \
                 patch.object(fleet, "ensure_hermes", return_value="hermes"), \
                 patch.object(fleet, "legacy_gpu_arches") as arches, \
                 patch.object(fleet, "ensure_ollama") as ollama, \
                 patch.object(fleet, "start_worker") as worker, \
                 patch.dict(os.environ, {"OLLAMA_MODELS": str(root)}), ExitStack() as stack:
                with self.assertRaisesRegex(RuntimeError, "Invalid or unsupported fleet YAML"):
                    fleet.run(args, stack)
                arches.assert_not_called()
                ollama.assert_not_called()
                worker.assert_not_called()
                self.assertEqual(path.read_text(), "model: [broken")

    def test_sixteen_gpu_session(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def executable(name, script):
                path = root / name
                path.write_text("#!/usr/bin/env python3\n" + script)
                path.chmod(0o755)

            executable("nvidia-smi", "import sys\nfor i in range(16): print('GPU-' + str(i) + (', 570.1, 7.0' if 'driver_version' in ' '.join(sys.argv) else ', 32768, 32000' if 'memory.free' in ' '.join(sys.argv) else ''))")
            executable("ollama", """
import json, os, sys
if "--version" in sys.argv:
    print("ollama version is 0.40.21")
    sys.exit(0)
from http.server import BaseHTTPRequestHandler, HTTPServer
class Worker(BaseHTTPRequestHandler):
    def reply(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.reply({"models": [{"name": "qwen3.8:27b", "size": 42, "size_vram": 42, "context_length": int(os.environ["OLLAMA_CONTEXT_LENGTH"])}]})
    def do_POST(self):
        assert os.environ["OLLAMA_NUM_PARALLEL"] == "1"
        assert os.environ["OLLAMA_VULKAN"] == "0"
        assert os.environ["GGML_VK_VISIBLE_DEVICES"] == "-1"
        assert os.environ["OLLAMA_SCHED_SPREAD"] == "false"
        if self.path == "/api/generate":
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert request["prompt"] and request["stream"] is False
            assert request["options"]["num_predict"] == 1
        self.reply({"gpu": os.environ["CUDA_VISIBLE_DEVICES"]})
HTTPServer(("127.0.0.1", int(os.environ["OLLAMA_HOST"].split(":")[-1])), Worker).serve_forever()
""")
            executable("hermes", """
import os, json
from pathlib import Path
from urllib.request import urlopen
home = Path(os.environ["HERMES_HOME"])
config = json.loads((home / "config.yaml").read_text())
assert config["delegation"]["max_concurrent_children"] == 14
assert config["model"]["context_length"] == config["model"]["ollama_num_ctx"] == 65536
assert config["goals"]["max_turns"] == 1000000
assert config["display"]["busy_input_mode"] == "interrupt"
assert config["display"]["busy_ack_enabled"] is True
assert config["checkpoints"]["enabled"] is False
def query(url):
    return json.load(urlopen(url + "/chat/completions", data=b"{}"))["gpu"]
models = json.load(urlopen(config["delegation"]["base_url"] + "/models"))["data"]
assert models[0]["context_length"] == 65536
workers = {query(config["delegation"]["base_url"]) for _ in range(15)}
assert workers == {"GPU-" + str(i) for i in range(15)}
assert query(config["auxiliary"]["approval"]["base_url"]) == "GPU-15"
(home / "scratch-proof.txt").write_text("saved")
Path(os.environ["REPORT"]).write_text(str(home))
""")
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
                       REPORT=str(root / "report"), OLLAMA_MODELS=str(root / "models"),
                       OLLAMA_FLEET_INSTALL_DIR=str(root / "ollama-install"),
                       PUSHBUTTON_FLEET_STATE_DIR=str(root / "state"))
            env.pop("CUDA_VISIBLE_DEVICES", None)
            # Find a contiguous free range for 16 workers and their router.
            for base in range(32000, 60000, 17):
                sockets = []
                try:
                    for port in range(base, base + 17):
                        sock = socket.socket()
                        sockets.append(sock)
                        sock.bind(("127.0.0.1", port))
                    break
                except OSError:
                    continue
                finally:
                    for sock in sockets:
                        sock.close()
            else:
                self.fail("No free port range")
            command = [ROOT / "hermes-local", "--ollama-fleet", "qwen3.8:27b", "--port-base",
                       str(base), "--log-dir", str(root / "logs"), "--ollama-no-update"]
            subprocess.run(command, env=env, check=True, timeout=60)
            saved = Path((root / "report").read_text())
            self.assertEqual((saved / "scratch-proof.txt").read_text(), "saved")
            subprocess.run(command + ["--fleet-home", str(saved), "--resume", "latest"],
                           env=env, check=True, timeout=60)
            self.assertEqual(Path((root / "report").read_text()), saved)
            self.assertTrue((saved / "scratch-proof.txt").exists())
            for port in range(base, base + 17):
                with socket.socket() as sock:
                    self.assertNotEqual(sock.connect_ex(("127.0.0.1", port)), 0)
