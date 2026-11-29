"""Stream todo progress step by step (scripted fake model, no API key)."""
import _fakepath  # noqa: F401
from fake import FakeToolModel, ai, call
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

steps = ["Find sources", "Read sources", "Write report"]
def plan(done, active):
    return {"todos": [{"content": s, "status": "completed" if i < done else ("in_progress" if i == active else "pending")}
                      for i, s in enumerate(steps)]}

model = FakeToolModel(responses=[
    ai("", call("write_todos", plan(0, 0), id="a")),
    ai("", call("write_todos", plan(1, 1), id="b")),
    ai("", call("write_todos", plan(2, 2), id="c")),
    ai("", call("write_todos", plan(3, -1), id="d")),
    ai("Report: three sources read, findings written."),
])
agent = create_deep_agent(model=model, middleware=[TodoListMiddleware()])

for chunk in agent.stream({"messages": [{"role": "user", "content": "Research and report."}]}, stream_mode="updates"):
    for node, update in chunk.items():
        if update and "todos" in update:
            done = sum(t["status"] == "completed" for t in update["todos"])
            bar = " ".join({"completed": "[x]", "in_progress": "[>]", "pending": "[ ]"}[t["status"]] for t in update["todos"])
            print(f"{node:6} {bar}  {done}/{len(update['todos'])} done")
