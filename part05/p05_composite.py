"""Part 5, run 4: CompositeBackend routes paths to different backends."""
import sys, pathlib, tempfile, os
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend, FilesystemBackend
from langgraph.store.memory import InMemoryStore

root = tempfile.mkdtemp(prefix="project-")
store = InMemoryStore()
backend = CompositeBackend(
    default=StateBackend(),
    routes={
        "/memories/": StoreBackend(namespace=lambda rt: ("demo-user",)),
        "/project/": FilesystemBackend(root_dir=root, virtual_mode=True),
    },
)
model = FakeToolModel(responses=[
    ai("", call("write_file", {"file_path": "/scratch.md", "content": "temp notes\n"}, "c1"),
           call("write_file", {"file_path": "/memories/style.md", "content": "Use plain words.\n"}, "c2"),
           call("write_file", {"file_path": "/project/README.md", "content": "# Demo\n"}, "c3")),
    ai("", call("ls", {"path": "/"}, "c4")),
    ai("", call("glob", {"pattern": "**/*.md"}, "c5")),
    ai("Three files, three homes."),
])
agent = create_deep_agent(model=model, backend=backend, store=store)
out = agent.invoke({"messages": [{"role": "user", "content": "Save three files."}]})
for m in out["messages"]:
    if m.type == "tool":
        print(f"[{m.name}] {m.content}")
print("in graph state  :", list(out.get("files", {}).keys()))
print("in the store    :", [(i.namespace, i.key) for i in store.search(("demo-user",))])
print("on disk         :", [str(p.relative_to(root)) for p in pathlib.Path(root).rglob("*") if p.is_file()])
