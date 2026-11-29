"""TodoListMiddleware is a LangChain middleware, so a plain create_agent can use it too (scripted fake)."""
import _fakepath  # noqa: F401
from fake import FakeToolModel, ai, call
from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware

model = FakeToolModel(responses=[
    ai("", call("write_todos", {"todos": [
        {"content": "Check the logs", "status": "in_progress"},
        {"content": "Write the fix", "status": "pending"}]}, id="p1")),
    ai("Logs checked. Next: the fix."),
])
agent = create_agent(model, tools=[], middleware=[TodoListMiddleware()])
result = agent.invoke({"messages": [{"role": "user", "content": "Fix the bug."}]})
print("state keys:", sorted(result.keys()))
print("todos:", result["todos"])
