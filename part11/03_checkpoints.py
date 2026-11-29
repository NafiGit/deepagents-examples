"""Checkpointers, thread_id, state history and time travel (scripted fake model)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from fake import FakeToolModel, ai, call  # noqa: E402

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from deepagents import create_deep_agent  # noqa: E402

model = FakeToolModel(responses=[
    ai("", call("write_file", {"file_path": "/plan.md", "content": "1. outline\n2. draft\n"}, "w1")),
    ai("Plan saved to /plan.md."),
    ai("", call("read_file", {"file_path": "/plan.md"}, "r1")),
    ai("Step 1 is: outline."),
    ai("(replayed from a fork) Step 1 is still: outline."),
])
agent = create_deep_agent(model=model, checkpointer=InMemorySaver())

cfg = {"configurable": {"thread_id": "demo-1"}}
r1 = agent.invoke({"messages": [{"role": "user", "content": "Write a plan."}]}, cfg)
print("turn 1:", r1["messages"][-1].content)
r2 = agent.invoke({"messages": [{"role": "user", "content": "What is step 1?"}]}, cfg)
print("turn 2:", r2["messages"][-1].content, f"({len(r2['messages'])} messages in thread)")

other = agent.get_state({"configurable": {"thread_id": "demo-2"}})
print("a different thread_id starts empty:", other.values.get("messages", []))

snap = agent.get_state(cfg)
print("\nlatest checkpoint:", snap.config["configurable"]["checkpoint_id"])
print("files in state:", list(snap.values["files"]))
print("next nodes:", snap.next)

print("\nhistory (newest first):")
history = list(agent.get_state_history(cfg))
for s in history:
    m = s.values.get("messages", [])
    print(f"  step={s.metadata.get('step'):>3} source={s.metadata.get('source'):6s} "
          f"msgs={len(m):2d} next={s.next}")
print("checkpoints in thread:", len(history))

# Time travel: rewind to the checkpoint taken right before turn 2's model call.
target = next(s for s in history
              if s.next == ("model",) and len(s.values.get("messages", [])) == len(r1["messages"]) + 1)
print("\nforking from step", target.metadata["step"], "checkpoint", target.config["configurable"]["checkpoint_id"])
forked = agent.invoke(None, target.config)
print("fork answer:", forked["messages"][-1].content)
print("checkpoints in thread after fork:", len(list(agent.get_state_history(cfg))))
