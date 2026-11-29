"""Part 5, run 1: StateBackend (the default). Files live in LangGraph state.

Runs on a scripted fake model so the tool calls are deterministic.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from langgraph.checkpoint.memory import InMemorySaver

model = FakeToolModel(responses=[
    ai("", call("write_file", {"file_path": "/notes/plan.md", "content": "step 1: read\nstep 2: write\n"}, "c1")),
    ai("", call("edit_file", {"file_path": "/notes/plan.md", "old_string": "step 2: write", "new_string": "step 2: write the report"}, "c2")),
    ai("", call("ls", {"path": "/notes"}, "c3"),
            call("glob", {"pattern": "**/*.md"}, "c4"),
            call("grep", {"pattern": "report"}, "c5")),
    ai("", call("read_file", {"file_path": "/notes/plan.md"}, "c6")),
    ai("Done. The plan is in /notes/plan.md."),
    # second turn on the same thread
    ai("", call("read_file", {"file_path": "/notes/plan.md"}, "c7")),
    ai("Still there."),
])

agent = create_deep_agent(model=model, backend=StateBackend(), checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t1"}}

out = agent.invoke({"messages": [{"role": "user", "content": "Make a plan file."}]}, cfg)
for m in out["messages"]:
    if m.type == "tool":
        print(f"[{m.name}] {m.content!r}")
print("state['files'] keys:", list(out["files"].keys()))
print("stored record:", {k: v for k, v in out["files"]["/notes/plan.md"].items()})

out2 = agent.invoke({"messages": [{"role": "user", "content": "Is it still there?"}]}, cfg)
print("turn 2, same thread, read_file ->", out2["messages"][-2].content.splitlines()[0:3])

# A new thread starts with an empty filesystem.
model.i = 5  # replay the read_file script on a fresh thread
out3 = agent.invoke({"messages": [{"role": "user", "content": "Is it there?"}]}, {"configurable": {"thread_id": "t2"}})
print("new thread t2, read_file ->", out3["messages"][-2].content)
print("t2 files:", list(out3.get("files", {}).keys()))
