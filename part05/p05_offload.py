"""Part 5, run 6: large tool results are offloaded to the filesystem."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from langchain_core.tools import tool
from deepagents import create_deep_agent


@tool
def fetch_logs(service: str) -> str:
    """Return the raw log dump for a service."""
    return "\n".join(f"2026-11-28T10:{i // 60 % 60:02d}:{i % 60:02d} {service} GET /api/items/{i} 200 12ms" for i in range(3000))


model = FakeToolModel(responses=[
    ai("", call("fetch_logs", {"service": "web"}, "c1")),
    ai("", call("ls", {"path": "/large_tool_results"}, "c2")),
    ai("", call("grep", {"pattern": "items/2999", "path": "/large_tool_results", "output_mode": "content"}, "c3")),
    ai("Found the last request."),
])
agent = create_deep_agent(model=model, tools=[fetch_logs])
out = agent.invoke({"messages": [{"role": "user", "content": "Check the web logs."}]})

raw = fetch_logs.invoke({"service": "web"})
print("raw tool output chars:", len(raw))
for m in out["messages"]:
    if m.type == "tool":
        c = m.content if isinstance(m.content, str) else str(m.content)
        print(f"--- [{m.name}] {len(c)} chars in context")
        print(c[:1400])
for path, fd in out["files"].items():
    print("file in state:", path, len(fd["content"]), "chars")

# Token counts with tiktoken's o200k_base encoding (a stand-in tokenizer).
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
first_tool_msg = next(m for m in out["messages"] if m.type == "tool")
print("tokens, raw tool output     :", len(enc.encode(raw)))
print("tokens, message in context  :", len(enc.encode(first_tool_msg.content)))
