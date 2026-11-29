"""What does an offloaded tool result look like? Scripted fake model, no API key."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call
from task_setup import build_plain, build_deep

script = lambda: FakeToolModel(responses=[
    ai("", call("read_module", {"name": "graph"}, id="c1")),
    ai("graph: builds the deep agent."),
])

for label, build in [("plain create_agent", build_plain), ("create_deep_agent", build_deep)]:
    out = build(script()).invoke({"messages": [{"role": "user", "content": "Read graph."}]})
    tool_msg = [m for m in out["messages"] if type(m).__name__ == "ToolMessage"][0]
    print(f"=== {label}")
    print(f"tool message in context: {len(str(tool_msg.content))} chars")
    print(str(tool_msg.content)[:700])
    print("files in state:", list(out.get("files", {}).keys()))
    print()
