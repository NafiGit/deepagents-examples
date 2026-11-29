"""Two write_todos calls in one turn are rejected (scripted fake model)."""
import _fakepath  # noqa: F401
from fake import FakeToolModel, ai, call
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

one = {"todos": [{"content": "A", "status": "in_progress"}]}
two = {"todos": [{"content": "B", "status": "in_progress"}]}
model = FakeToolModel(responses=[
    ai("", call("write_todos", one, id="x1"), call("write_todos", two, id="x2")),
    ai("", call("write_todos", one, id="x3")),
    ai("Done."),
])
agent = create_deep_agent(model=model, middleware=[TodoListMiddleware()])
result = agent.invoke({"messages": [{"role": "user", "content": "go"}]})
for m in result["messages"]:
    if type(m).__name__ == "ToolMessage":
        print(f"{m.tool_call_id}: status={m.status} | {m.content[:90]}")
print("final todos:", result["todos"])
