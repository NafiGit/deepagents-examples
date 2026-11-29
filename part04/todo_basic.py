"""write_todos end to end on a scripted fake model (no API key)."""
import _fakepath  # noqa: F401  (adds code/common to sys.path)
from fake import FakeToolModel, ai, call
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

def todos(*statuses):
    names = ["Outline the post", "Draft the intro", "Write the summary file"]
    return {"todos": [{"content": n, "status": s} for n, s in zip(names, statuses)]}

model = FakeToolModel(responses=[
    ai("", call("write_todos", todos("in_progress", "pending", "pending"), id="t1")),
    ai("", call("write_todos", todos("completed", "in_progress", "pending"), id="t2")),
    ai("", call("write_todos", todos("completed", "completed", "in_progress"), id="t3")),
    ai("", call("write_file", {"file_path": "/summary.md", "content": "Intro and outline done.\n"}, id="w1")),
    ai("", call("write_todos", todos("completed", "completed", "completed"), id="t4")),
    ai("Summary saved to /summary.md. Outline: 3 sections. Intro: drafted."),
])

agent = create_deep_agent(model=model, middleware=[TodoListMiddleware()])
result = agent.invoke({"messages": [{"role": "user", "content": "Plan and write a short post summary."}]})

print("state keys:", sorted(result.keys()))
print("final todos:")
for t in result["todos"]:
    print(f"  [{t['status']}] {t['content']}")
print("\nwhat the model saw after the first write_todos:")
first_tool_msg = [m for m in result["messages"] if type(m).__name__ == "ToolMessage"][0]
print(" ", first_tool_msg.content)
print("\nfinal answer:", result["messages"][-1].content)
