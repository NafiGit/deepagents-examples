"""Run first_agent.py's agent on a scripted fake model so the wiring is visible without an API key."""
from recorder import RecordingFake, ai, call
from first_agent import build_agent, show

notes = "# LangGraph notes\n- (scripted fake content)\n"
model = RecordingFake(responses=[
    ai("", call("write_file", {"file_path": "/notes.md", "content": notes}, id="w")),
    ai("", call("read_file", {"file_path": "/notes.md"}, id="r")),
    ai("Saved /notes.md."),
])
agent = build_agent(model)
print(type(agent).__name__)
show(agent.invoke({"messages": [{"role": "user", "content": "Write /notes.md with three facts about LangGraph."}]}))
print("\nread_file result the model saw:")
print(model.seen_requests[2][-1].content)
