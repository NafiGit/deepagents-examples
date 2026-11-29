"""Run the agent on the scripted fake model with the local TraceLogger."""
import json
from agent_app import build_agent
from scripted import happy_path_model, TEXT
from trace_logger import TraceLogger

log = TraceLogger()
agent = build_agent(happy_path_model())
result = agent.invoke(
    {"messages": [{"role": "user", "content": f"How many words: {TEXT}"}]},
    config={"callbacks": [log]},
)
print("summary:", json.dumps(log.summary()))
print("\n--- message log ---")
for m in result["messages"]:
    m.pretty_print()
print("\n--- files ---")
for path, data in result["files"].items():
    print(path, "->", repr(data["content"]))
print("\n--- todos ---")
for t in result["todos"]:
    print(t["status"], "|", t["content"])
