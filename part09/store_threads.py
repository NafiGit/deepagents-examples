"""Long-term memory: /memories/ goes to a LangGraph store, everything else stays per thread."""
import sys
from dataclasses import dataclass
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recording import RecordingFake, ai, call
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend


@dataclass
class Ctx:
    user_id: str


store = InMemoryStore()  # use a database-backed store in production
backend = CompositeBackend(
    default=StateBackend(),  # scratch files: live in the thread's checkpoint
    routes={"/memories/": StoreBackend(namespace=lambda rt: (rt.context.user_id, "memories"))},
)
model = RecordingFake(responses=[
    # thread A, user alice
    ai("", call("write_file", {"file_path": "/memories/prefs.md", "content": "Prefers metric units.\n"}, "a1"),
           call("write_file", {"file_path": "/scratch.md", "content": "temp notes"}, "a2")),
    ai("Saved."),
    # thread B, user alice
    ai("", call("ls", {"path": "/"}, "b1"), call("read_file", {"file_path": "/memories/prefs.md"}, "b2"),
           call("read_file", {"file_path": "/scratch.md"}, "b3")),
    ai("You prefer metric units."),
    # thread C, user bob
    ai("", call("read_file", {"file_path": "/memories/prefs.md"}, "c1")),
    ai("I have no saved preferences for you."),
])
agent = create_deep_agent(model=model, backend=backend, checkpointer=InMemorySaver(),
                          store=store, context_schema=Ctx)


def run(thread, user, text):
    r = agent.invoke({"messages": [{"role": "user", "content": text}]},
                     {"configurable": {"thread_id": thread}}, context=Ctx(user_id=user))
    print(f"\n=== thread {thread}, user {user}")
    for m in r["messages"]:
        if m.type == "tool":
            print(f"tool {m.name}: {str(m.content).strip()[:120]}")
    print("thread files in state:", sorted(r.get("files", {})))


run("A", "alice", "Remember I like metric units.")
run("B", "alice", "What do you know about me?")
run("C", "bob", "What do you know about me?")
print("\nstore namespaces:", store.list_namespaces())
for ns in store.list_namespaces():
    for item in store.search(ns):
        print(ns, item.key, "->", item.value["content"].strip())
