"""Call the GVisorSandbox backend directly, no agent yet."""
import os
from pathlib import Path

from gvisor_backend import GVisorSandbox

HERE = Path(__file__).resolve().parent
RUNSC = os.environ.get("RUNSC", "runsc")
ROOTFS = os.environ.get("ROOTFS", str(HERE / "rootfs"))
WS = os.environ.get("WS", "/tmp/agent-ws")

# A decoy "secret" on the host, outside the sandbox.
Path("/tmp/host-secret.txt").write_text("decoy: a host-only file the agent should never see\n")

sb = GVisorSandbox(ROOTFS, WS, runsc=RUNSC)
for cmd in [
    "uname -a",
    "cat /tmp/host-secret.txt",
    "ls /home",
    "echo hello > /workspace/hello.txt && cat /workspace/hello.txt",
    "touch /usr/bin/evil",
    "python3 -c 'import socket; socket.create_connection((\"1.1.1.1\", 80), timeout=3)'",
]:
    r = sb.execute(cmd)
    print(f"$ {cmd}\n{r.output.rstrip()}\n[exit_code={r.exit_code}]\n")

print("host sees:", sorted(os.listdir(WS)))
print("upload outside /workspace:", sb.upload_files([("/etc/passwd", b"x")])[0].error)
sb.close()
