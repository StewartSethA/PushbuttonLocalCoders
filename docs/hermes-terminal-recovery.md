# Hermes terminal recovery

This operator utility is independent of model inference. It does not edit the installed source checkout, SQLite state, or running GPU processes during status or prepare. It is intentionally not an autonomous restart watchdog.

```sh
python3 hermes-recover status
python3 hermes-recover prepare --baseline YOUR_VERIFIED_LOCAL_COMMIT
python3 tests/test_hermes_recover.py
```

The prepared Git commit must contain the capacity and cancellation repairs and both router regression tests. Prepare creates a separate, clean, detached worktree and runs the tests. Do not use a dirty INFRA candidate as the baseline. For the sivri incident, the operator reported commit 91537db2fdd5278263035d08134316ca7655cf7d as the revalidated local baseline; this commit must exist in the host's repository.

## Explicit maintenance only

Pause new admissions and checkpoint all active work (including external jobs), then run:

```sh
python3 hermes-recover activate --checkpointed
```

The utility refuses existing router-owned TCP connections unless the operator additionally supplies `--interrupt-active`. That flag explicitly accepts interruption of in-flight requests. A socket snapshot is not an atomic drain barrier. The existing fleet's service owns the GPU workers, so this migration is a real service restart, not a zero-downtime router reload. It preserves the production checkout and writes a private systemd user drop-in pointing at the verified release. It checks the effective ExecStart, rechecks process identity/connections and verifies the fresh router's capacity/cancellation telemetry. It records the previous override and command in a private activation manifest. If restart has begun, it deliberately does not automatically restore or restart potentially broken code. To roll back after a failed activation, select and validate a different known-good release, or inspect the activation manifest and service journal before restoring a previous override manually.

Gateway restart is separate:

```sh
python3 hermes-recover gateway --checkpointed
```

This calls the installed Hermes native detached restart if supported; supervisor ownership checks are left to Hermes. Never kill an orphan gateway based on PID alone. A native restart may be pending, and the router health check is not proof that inference or the standing goal recovered. Reattach to the original manager session and verify a successful turn and goal resumption. This command does not install or verify the separate Hermes source patch; that patch must be staged/tested in the Hermes checkout beforehand. No independent router hot-reload, exclusive manager reservation, or automatic standing-goal supervisor is implemented by this utility.

Global overrides (before subcommand): `--fleet-home PATH`, `--repo PATH`, `--router-port PORT`. Default paths match the persistent Pushbutton fleet. Rootless Linux/systemd user service only. No sudo, no process injection, no killing arbitrary processes.

If the gateway has failed to attach, `.fleet-ready` may be missing. Status and activation now discover the live router using the service's MainPID, its owned loopback listening socket and the router's health signature. Specify `--router-port PORT` before the subcommand if discovery is ambiguous. Neither a missing marker nor a healthy router establishes that the gateway works. Activation refuses a detected same-home gateway outside the service cgroup; resolve that ownership conflict before restarting. This process inventory is not a complete gateway identity or admission barrier. The separate native gateway command still requires a valid readiness record to identify its executable.

If checkpoints cannot be verified, an operator who explicitly accepts possible loss of uncheckpointed work can use `hermes-recover activate --accept-uncheckpointed --interrupt-active` instead of claiming `--checkpointed`. This does not checkpoint experiments. Back up durable state and stop any conflicting gateway through its supported lifecycle first. The same ownership and release tests still apply.

For a recurring external gateway ownership conflict, close all attached Hermes frontends first and explicitly authorize a cold maintenance handoff: `hermes-recover activate --accept-uncheckpointed --interrupt-active --cold-takeover`. This stops the fleet before attempting gateway shutdown, checks that the old supervisor is inactive, and may forcibly terminate a verified same-home gateway in a login-session scope using a Linux pidfd. It refuses service-owned or newly respawned gateways. It then starts the verified release and checks for stable router telemetry and a fleet-owned gateway with a current readiness marker. If handoff fails after the stop, the fleet stays stopped with its verified release override recorded; inspect the failure before starting it. No automatic rollback. This is not a permanent repair of other clients or supervisors which auto-launch external gateways.

An explicit stop can leave systemd reporting `failed` with `MainPID=0` when the old launcher exits with status 130. The utility now accepts `inactive` or `failed` only after checking zero main/control PIDs and no remaining owned processes in the fleet cgroup. If a cold activation has already installed the verified override and stopped the fleet, continue with `hermes-recover --router-port PORT continue --accept-uncheckpointed --interrupt-active`. This requires a matching activation manifest and effective verified-release override, finishes the gateway handoff, clears the failed state and starts the prepared release. It does not require a live old router. Close other auto-starting clients before proceeding.
