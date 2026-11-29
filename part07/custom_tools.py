"""Three ways to define a custom tool, and what the model actually sees."""
import json, sys
from pathlib import Path
from typing import Literal

from langchain_core.tools import StructuredTool, tool
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call  # scripted model, no API key
from deepagents import create_deep_agent


# 1. Plain function with type hints and a docstring.
@tool
def get_exchange_rate(base: str, quote: str) -> str:
    """Get a demo exchange rate between two currency codes, like USD and INR."""
    rates = {("USD", "INR"): 84.0, ("EUR", "USD"): 1.1}
    rate = rates.get((base.upper(), quote.upper()))
    return f"1 {base.upper()} = {rate} {quote.upper()}" if rate else "unknown pair"


# 2. Explicit Pydantic args schema, with field descriptions and enums.
class TicketInput(BaseModel):
    title: str = Field(description="One-line summary of the problem")
    priority: Literal["low", "medium", "high"] = Field(default="medium", description="How urgent it is")


@tool("create_ticket", args_schema=TicketInput)
def create_ticket(title: str, priority: str = "medium") -> str:
    """Open a ticket in the issue tracker. Use only when the user asks to file a bug."""
    return f"TICKET-101 created: [{priority}] {title}"


# 3. StructuredTool.from_function, handy for wrapping an existing function.
def _days_between(start: str, end: str) -> int:
    from datetime import date
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


days_between = StructuredTool.from_function(
    _days_between,
    name="days_between",
    description="Count the days between two ISO dates (YYYY-MM-DD).",
)

for t in (get_exchange_rate, create_ticket, days_between):
    print(f"--- {t.name}")
    print("description:", t.description)
    print("schema sent to the model:", json.dumps(t.tool_call_schema.model_json_schema()))

# Wire them into a deep agent. The scripted model calls two tools, then answers.
model = FakeToolModel(responses=[
    ai("", call("get_exchange_rate", {"base": "usd", "quote": "inr"}, "c1"),
           call("create_ticket", {"title": "Rate widget shows stale USD/INR", "priority": "high"}, "c2")),
    ai("Rate is 84.0 INR per USD. I filed TICKET-101."),
])
agent = create_deep_agent(model=model, tools=[get_exchange_rate, create_ticket, days_between])
result = agent.invoke({"messages": [{"role": "user", "content": "Check USD to INR and file a bug about the stale widget."}]})
print("\n--- message log")
for m in result["messages"]:
    extra = f" calls={[c['name'] for c in m.tool_calls]}" if getattr(m, "tool_calls", None) else ""
    name = f" ({m.name})" if getattr(m, "name", None) else ""
    print(f"{m.type}{name}: {m.content!s}{extra}")
