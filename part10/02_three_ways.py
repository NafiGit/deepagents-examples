"""Same command, three places: plain host shell, `runsc do` defaults, GVisorSandbox."""
import os
import subprocess
from pathlib import Path

from deepagents.backends import LocalShellBackend
from gvisor_backend import GVisorSandbox

HERE = Path(__file__).resolve().parent
RUNSC = os.environ.get("RUNSC", "runsc")
ROOTFS = os.environ.get("ROOTFS", str(HERE / "rootfs"))
Path("/tmp/host-secret.txt").write_text("decoy: a host-only file the agent should never see\n")
CMD = "cat /tmp/host-secret.txt; uname -r"

print("1) LocalShellBackend (no isolation)")
print(LocalShellBackend(root_dir="/tmp").execute(CMD).output)

print("2) runsc do with defaults (host / mounted read-only + tmpfs overlay)")
p = subprocess.run([RUNSC, "--platform=systrap", "--network=none", "--ignore-cgroups",
                    "do", "/bin/sh", "-c", CMD], capture_output=True, text=True)
print(p.stdout + p.stderr)

print("3) GVisorSandbox (own read-only rootfs, only /workspace shared)")
print(GVisorSandbox(ROOTFS, "/tmp/agent-ws", runsc=RUNSC).execute(CMD).output)
