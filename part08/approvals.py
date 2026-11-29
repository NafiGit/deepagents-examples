"""interrupt_on + checkpointer: pause before a risky tool, then approve, edit or reject."""
import json, sys
from pathlib import Path
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call
from deepagents import create_deep_agent

OUTBOX = []


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a customer."""
    OUTBOX.append({"to": to, "subject": subject})
    return f"sent to {to}"


def make_agent(after_tool_text: str):
    model = FakeToolModel(responses=[
        ai("", call("send_email", {"to": "all-customers@example.com", "subject": "Price change",
                                   "body": "Prices go up 40% tomorrow."}, "c1")),
        ai(after_tool_text),
    ])
    return create_deep_agent(
        model=model,
        tools=[send_email],
        interrupt_on={
            "send_email": {"allowed_decisions": ["approve", "edit", "reject"]},
            "write_file": True,   # all decisions allowed
            "read_file": False,   # never pause
        },
        checkpointer=InMemorySaver(),  # required: the paused run is saved here
    )


def show(label, result):
    print(f"\n=== {label}")
    for m in result["messages"][1:]:
        extra = f" calls={[(c['name'], c['args']) for c in m.tool_calls]}" if getattr(m, "tool_calls", None) else ""
        name = f" ({m.name})" if getattr(m, "name", None) else ""
        print(f"{m.type}{name}: {m.content!s}{extra}")
    print("outbox:", OUTBOX)


user = {"messages": [{"role": "user", "content": "Tell customers about the price change."}]}

# 1) First call pauses. Look at the interrupt payload.
agent = make_agent("Email sent.")
cfg = {"configurable": {"thread_id": "approve-1"}}
result = agent.invoke(user, cfg)
intr = result["__interrupt__"][0]
print("interrupt id:", intr.id)
print("interrupt value:", json.dumps(intr.value, indent=2))
print("outbox while paused:", OUTBOX)
print("next node:", agent.get_state(cfg).next)

# Resume with approve.
result = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg)
show("approve", result)

# 2) Edit: the human rewrites the arguments before the tool runs.
OUTBOX.clear()
agent = make_agent("Sent the edited email to the test list.")
cfg = {"configurable": {"thread_id": "edit-1"}}
agent.invoke(user, cfg)
result = agent.invoke(Command(resume={"decisions": [{
    "type": "edit",
    "edited_action": {"name": "send_email", "args": {
        "to": "qa-team@example.com", "subject": "DRAFT: Price change", "body": "Draft for review."}},
}]}), cfg)
show("edit", result)

# 3) Reject with a reason. The tool never runs; the model gets the reason.
OUTBOX.clear()
agent = make_agent("Understood, I did not send it. Want a softer draft?")
cfg = {"configurable": {"thread_id": "reject-1"}}
agent.invoke(user, cfg)
result = agent.invoke(Command(resume={"decisions": [{
    "type": "reject", "message": "Do not email all customers. Legal must review first."}]}), cfg)
show("reject", result)
