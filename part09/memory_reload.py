"""When does an AGENTS.md edit reach the prompt? Same thread vs new thread."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recording import RecordingFake, ai, call, system_text
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend

store = InMemoryStore()
store.put(("demo-user", "memories"), "/AGENTS.md",
          {"content": "# Prefs\n- Short answers.\n", "encoding": "utf-8"})

model = RecordingFake(responses=[
    ai("", call("edit_file", {"file_path": "/memories/AGENTS.md", "old_string": "- Short answers.\n",
                              "new_string": "- Short answers.\n- Uses pytest.\n"}, "c1")),
    ai("Saved."),
    ai("Hello again (turn 2, same thread)."),
    ai("Hello (new thread)."),
])
agent = create_deep_agent(
    model=model,
    backend=CompositeBackend(default=StateBackend(),
                             routes={"/memories/": StoreBackend(namespace=lambda rt: ("demo-user", "memories"))}),
    memory=["/memories/AGENTS.md"],
    checkpointer=InMemorySaver(),
    store=store,
)
say = lambda text: {"messages": [{"role": "user", "content": text}]}
agent.invoke(say("Remember I use pytest."), {"configurable": {"thread_id": "t1"}})
agent.invoke(say("Hi again"), {"configurable": {"thread_id": "t1"}})
agent.invoke(say("Hi"), {"configurable": {"thread_id": "t2"}})
labels = ["t1 turn 1, call 1", "t1 turn 1, call 2", "t1 turn 2", "t2 turn 1"]
for label, msgs in zip(labels, model.prompts):
    print(f"{label:18} prompt has 'Uses pytest': {'Uses pytest' in system_text(msgs)}")
print("store now holds:", store.get(("demo-user", "memories"), "/AGENTS.md").value["content"].strip().splitlines())
