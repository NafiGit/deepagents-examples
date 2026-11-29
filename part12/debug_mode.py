"""debug=True prints every graph step (tasks and their writes) to stdout."""
from agent_app import build_agent
from scripted import happy_path_model, TEXT

agent = build_agent(happy_path_model(), debug=True)
agent.invoke({"messages": [{"role": "user", "content": f"How many words: {TEXT}"}]})
