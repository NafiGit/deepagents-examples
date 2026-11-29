"""A deep agent whose `execute` tool runs inside gVisor (scripted fake model).

The fake model replays fixed tool calls, so this shows the real wiring:
create_deep_agent -> FilesystemMiddleware -> GVisorSandbox.execute -> runsc.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from fake import FakeToolModel, ai, call  # noqa: E402

from deepagents import create_deep_agent  # noqa: E402
from gvisor_backend import GVisorSandbox  # noqa: E402

RUNSC = os.environ.get("RUNSC", "runsc")
ROOTFS = os.environ.get("ROOTFS", str(HERE / "rootfs"))
Path("/tmp/host-secret.txt").write_text("decoy: a host-only file the agent should never see\n")

backend = GVisorSandbox(ROOTFS, "/tmp/agent-ws", runsc=RUNSC)

model = FakeToolModel(responses=[
    ai("", call("execute", {"command": "uname -a"}, "c1")),
    ai("", call("execute", {"command": "cat /tmp/host-secret.txt"}, "c2")),
    ai("", call("write_file", {"file_path": "/workspace/squares.py",
                               "content": "print(sum(i * i for i in range(1_000_000)))\n"}, "c3")),
    ai("", call("execute", {"command": "python3 /workspace/squares.py"}, "c4")),
    ai("", call("read_file", {"file_path": "/workspace/squares.py"}, "c5")),
    ai("The sandbox runs gVisor, the host file is not visible, and the script printed its result."),
])

agent = create_deep_agent(model=model, backend=backend)
tool_names = sorted(t.name for t in agent.nodes["tools"].bound.tools_by_name.values())
print("tools the model sees:", tool_names)

result = agent.invoke({"messages": [{"role": "user", "content": "Check where you are running."}]})
for m in result["messages"]:
    if m.type == "tool":
        print(f"--- tool {m.name} (status={m.status}, artifact={m.artifact})")
        print(str(m.content).rstrip()[:400])
    elif m.type == "ai" and m.content:
        print("--- final answer:", m.content)
print("files on the host side of /workspace:", sorted(os.listdir("/tmp/agent-ws")))
