"""What happens if you set interrupt_on but forget the checkpointer?"""
import sys
from pathlib import Path
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call
from deepagents import create_deep_agent

model = FakeToolModel(responses=[ai("", call("write_file", {"file_path": "/a.md", "content": "hi"}, "c1")), ai("ok")])
agent = create_deep_agent(model=model, interrupt_on={"write_file": True})  # no checkpointer
try:
    r = agent.invoke({"messages": [{"role": "user", "content": "write a.md"}]})
    print("first invoke returned keys:", list(r))
    print("interrupt present:", "__interrupt__" in r)
    r = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}))
    print("resume returned keys:", list(r))
except Exception as e:
    print(type(e).__name__ + ":", str(e)[:300])
