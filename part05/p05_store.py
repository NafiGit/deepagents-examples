"""Part 5, run 3: StoreBackend keeps files across threads in a LangGraph store."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call

from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import InMemorySaver

store = InMemoryStore()
model = FakeToolModel(responses=[
    # thread A
    ai("", call("write_file", {"file_path": "/prefs.md", "content": "User likes short answers.\n"}, "c1")),
    ai("Saved your preference."),
    # thread B
    ai("", call("read_file", {"file_path": "/prefs.md"}, "c2")),
    ai("You like short answers."),
])

agent = create_deep_agent(
    model=model,
    backend=StoreBackend(namespace=lambda rt: ("demo-user", "filesystem")),
    store=store,
    checkpointer=InMemorySaver(),
)
agent.invoke({"messages": [{"role": "user", "content": "Remember I like short answers."}]},
             {"configurable": {"thread_id": "A"}})
out = agent.invoke({"messages": [{"role": "user", "content": "What do I like?"}]},
                   {"configurable": {"thread_id": "B"}})
print("thread B read_file ->", out["messages"][-2].content.replace("\n", " | "))
print("files key in thread B state:", list(out.get("files", {}).keys()))
for item in store.search(("demo-user", "filesystem")):
    print("store item:", item.namespace, item.key, {k: item.value[k] for k in ("content",) if k in item.value})
