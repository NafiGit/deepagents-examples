"""Part 5, run 2: FilesystemBackend writes real files under a root folder."""
import sys, pathlib, tempfile, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

root = tempfile.mkdtemp(prefix="agent-root-")
model = FakeToolModel(responses=[
    ai("", call("write_file", {"file_path": "/report.md", "content": "# Report\nAll good.\n"}, "c1")),
    ai("", call("read_file", {"file_path": "/../../etc/passwd"}, "c2")),
    ai("", call("delete", {"file_path": "/report.md"}, "c3")),
    ai("Wrote, tried to escape, then cleaned up."),
])

agent = create_deep_agent(model=model, backend=FilesystemBackend(root_dir=root, virtual_mode=True))
out = agent.invoke({"messages": [{"role": "user", "content": "Write a report."}]})
for m in out["messages"]:
    if m.type == "tool":
        print(f"[{m.name}] {m.content}")
print("files in state:", list(out.get("files", {}).keys()))
print("on disk after run:", sorted(os.listdir(root)))

# Run once more without the delete, to show the real file on disk.
model2 = FakeToolModel(responses=[
    ai("", call("write_file", {"file_path": "/docs/report.md", "content": "# Report\nAll good.\n"}, "c1")),
    ai("Saved."),
])
agent2 = create_deep_agent(model=model2, backend=FilesystemBackend(root_dir=root, virtual_mode=True))
agent2.invoke({"messages": [{"role": "user", "content": "Write a report."}]})
p = pathlib.Path(root, "docs", "report.md")
print("real path:", p.relative_to(pathlib.Path(root).parent))
print("cat:", p.read_text().strip().replace("\n", " | "))
