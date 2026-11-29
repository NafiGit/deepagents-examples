"""What does create_deep_agent actually give the model? Runs on a scripted fake model."""
from recorder import RecordingFake, ai, call
from deepagents import create_deep_agent

model = RecordingFake(responses=[
    ai("", call("write_file", {"file_path": "/hello.md", "content": "# Hello\nWritten by a deep agent.\n"})),
    ai("Done. I wrote /hello.md."),
])

agent = create_deep_agent(model=model, system_prompt="You are a careful assistant.")
result = agent.invoke({"messages": [{"role": "user", "content": "Write a hello file."}]})

print("Tools the model was offered:")
print(model.seen_tools[0])

system = model.seen_requests[0][0]
text = system.content if isinstance(system.content, str) else "".join(
    b.get("text", "") for b in system.content if isinstance(b, dict))
print("\nSystem prompt type:", type(system).__name__, "| chars:", len(text))
print("System prompt text:")
print(text)

print("\nState keys:", sorted(result.keys()))
print("Messages:")
for m in result["messages"]:
    print(f"  {type(m).__name__:12} {str(m.content)[:60]!r} tool_calls={[c['name'] for c in getattr(m, 'tool_calls', [])]}")
print("\nFiles:", list(result["files"].keys()))
print(result["files"]["/hello.md"])
