"""How long is each built-in tool description? Scripted fake model, no API key."""
from recorder import RecordingFake, ai
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

for label, mw in [("default", []), ("with TodoListMiddleware", [TodoListMiddleware()])]:
    model = RecordingFake(responses=[ai("ok")])
    RecordingFake.seen_descriptions = []
    agent = create_deep_agent(model=model, middleware=mw)
    agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
    sizes = model.seen_descriptions[0]
    print(f"{label}: {len(sizes)} tools, {sum(sizes.values())} description chars")
    for name, n in sizes.items():
        print(f"  {name:12} {n:6} chars")
