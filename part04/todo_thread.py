"""Todos live in graph state, so a checkpointer keeps them across turns (scripted fake)."""
import _fakepath  # noqa: F401
from fake import FakeToolModel, ai, call
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware
from langgraph.checkpoint.memory import InMemorySaver

model = FakeToolModel(responses=[
    ai("", call("write_todos", {"todos": [
        {"content": "Collect data", "status": "completed"},
        {"content": "Write chart", "status": "in_progress"}]}, id="p")),
    ai("Data collected. Chart is next."),
    ai("Still working on the chart."),
])
agent = create_deep_agent(model=model, middleware=[TodoListMiddleware()], checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "demo-1"}}
agent.invoke({"messages": [{"role": "user", "content": "Start the job."}]}, cfg)
agent.invoke({"messages": [{"role": "user", "content": "Where are we?"}]}, cfg)
state = agent.get_state(cfg).values
print("turn 2 todos:", [(t["content"], t["status"]) for t in state["todos"]])
print("input schema has 'todos':", "todos" in agent.get_input_jsonschema().get("properties", {}))
print("output schema has 'todos':", "todos" in agent.get_output_jsonschema().get("properties", {}))
