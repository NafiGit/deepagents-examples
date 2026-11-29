"""Watch SummarizationMiddleware compact a conversation (scripted fake models).

We replace the default summarization middleware (same name, so it swaps in)
with one that triggers after 6 messages instead of 85% of the context window.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from fake import FakeToolModel, ai, call  # noqa: E402

from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from deepagents import create_deep_agent  # noqa: E402
from deepagents.backends import StateBackend  # noqa: E402
from deepagents.middleware.summarization import SummarizationMiddleware  # noqa: E402

seen = []  # what the main model was actually sent, per call


class RecordingFake(FakeToolModel):
    def _generate(self, messages, *args, **kwargs):
        seen.append([(m.type, str(m.content)) for m in messages if m.type != "system"])
        return super()._generate(messages, *args, **kwargs)


model = RecordingFake(responses=[
    ai("", call("write_file", {"file_path": "/a.md", "content": "alpha " * 200}, "w1")),
    ai("", call("write_file", {"file_path": "/b.md", "content": "beta " * 200}, "w2")),
    ai("", call("write_file", {"file_path": "/c.md", "content": "gamma " * 200}, "w3")),
    ai("", call("ls", {"path": "/"}, "l1")),
    ai("Wrote three files."),
])
summarizer = FakeToolModel(responses=[AIMessage(content="SUMMARY: user asked for files; a.md and b.md written.")])

summ = SummarizationMiddleware(
    model=model,
    backend=StateBackend(),
    trigger=("messages", 6),
    keep=("messages", 2),
    summarizer=summarizer,
)
agent = create_deep_agent(model=model, middleware=[summ], checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "s1"}}
out = agent.invoke({"messages": [{"role": "user", "content": "Write a.md, b.md, c.md."}]}, cfg)

print("messages kept in state:", len(out["messages"]))
for i, s in enumerate(seen, 1):
    print(f"model call {i}: sent {len(s)} messages: {[t for t, _ in s]}")
    if "SUMMARY:" in s[0][1]:
        print("     first message is now the summary:", s[0][1][:400].replace("\n", " | "))
print("files:", sorted(out["files"]))
hist = [p for p in out["files"] if p.startswith("/conversation_history/")]
if hist:
    body = out["files"][hist[0]]
    text = body["content"] if isinstance(body, dict) else str(body)
    text = "\n".join(text) if isinstance(text, list) else text
    print(f"offloaded history {hist[0]}: {len(text)} chars, first lines:")
    print("\n".join(ln[:120] for ln in text.splitlines()[:5]))
