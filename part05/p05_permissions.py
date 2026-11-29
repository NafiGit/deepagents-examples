"""Part 5, run 5: permission rules. First match wins; no match means allow."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from deepagents import create_deep_agent, FilesystemPermission

rules = [
    FilesystemPermission(operations=["read", "write"], paths=["/secrets/**"], mode="deny"),
    FilesystemPermission(operations=["write"], paths=["/policy/**"], mode="deny"),
    FilesystemPermission(operations=["read"], paths=["/policy/**"], mode="allow"),
    FilesystemPermission(operations=["read", "write"], paths=["/workspace/**"], mode="allow"),
    FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
]
model = FakeToolModel(responses=[
    ai("", call("write_file", {"file_path": "/workspace/draft.md", "content": "hello\n"}, "c1")),
    ai("", call("read_file", {"file_path": "/policy/rules.md"}, "c2")),
    ai("", call("edit_file", {"file_path": "/policy/rules.md", "old_string": "Be kind.", "new_string": "Be fast."}, "c3")),
    ai("", call("read_file", {"file_path": "/secrets/api.txt"}, "c4")),
    ai("", call("write_file", {"file_path": "/etc/cron.txt", "content": "x\n"}, "c5")),
    ai("", call("ls", {"path": "/"}, "c6")),
    ai("Some calls were blocked."),
])
agent = create_deep_agent(model=model, permissions=rules)
out = agent.invoke({
    "messages": [{"role": "user", "content": "Try a few things."}],
    "files": {
        "/policy/rules.md": {"content": "Be kind.\n", "encoding": "utf-8"},
        "/secrets/api.txt": {"content": "sk-fake-000\n", "encoding": "utf-8"},
    },
})
for m in out["messages"]:
    if m.type == "tool":
        args = next(tc["args"] for a in out["messages"] if a.type == "ai" for tc in a.tool_calls if tc["id"] == m.tool_call_id)
        path = args.get("file_path") or args.get("path")
        print(f"[{m.name} {path}] {m.content}")
print("policy file after run:", out["files"]["/policy/rules.md"]["content"].strip())
