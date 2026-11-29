"""What create_deep_agent really returns: a compiled LangGraph graph."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
from fake import FakeToolModel, ai  # noqa: E402

from deepagents import create_deep_agent  # noqa: E402

agent = create_deep_agent(model=FakeToolModel(responses=[ai("hi")]))
print("type:", type(agent).__name__)
print("nodes:")
for name in agent.nodes:
    print("  ", name)
g = agent.get_graph()
print("edges:")
for e in g.edges:
    print(f"   {e.source} -> {e.target}{' (conditional)' if e.conditional else ''}")
print("config defaults:", {k: v for k, v in agent.config.items() if k == "recursion_limit"})
