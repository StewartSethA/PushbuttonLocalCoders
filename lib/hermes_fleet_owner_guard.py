"""Single-owner gateway policy for saved Pushbutton fleets (Linux)."""
import hashlib
from pathlib import Path


def fleet_root(home):
    home = Path(home).expanduser().resolve()
    if (home / ".pushbutton-fleet").is_file():
        return home
    if home.parent.name == "profiles":
        root = home.parent.parent
        if (root / ".pushbutton-fleet").is_file():
            return root
    return None


def fleet_unit(root):
    return "pushbutton-hermes-" + hashlib.sha256(str(root).encode()).hexdigest()[:16] + ".service"


def gateway_allowed(home, cgroups=None):
    root = fleet_root(home)
    if root is None:
        return True
    if cgroups is None:
        try:
            cgroups = Path("/proc/self/cgroup").read_text()
        except OSError:
            return False
    unit = fleet_unit(root)
    return any(unit in line.split(":", 2)[-1].split("/")
               for line in cgroups.splitlines())


def refusal(home):
    root = fleet_root(home)
    if root is None:
        return ""
    return ("This saved Pushbutton fleet has one systemd gateway owner: "
            + fleet_unit(root) + ". Start or recover the fleet via hermes-recover; "
            "clients must not launch an unmanaged gateway.")
