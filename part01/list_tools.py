"""List the tools and middleware a default deep agent gets (deepagents 0.7.42)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai
from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware
import deepagents

agent = create_deep_agent(model=FakeToolModel(responses=[ai("ok")]),
                          middleware=[TodoListMiddleware()])
print("deepagents", deepagents.__version__)
tools = agent.get_graph().nodes["tools"].data.tools_by_name
print("tools:", sorted(tools))
print("nodes:", [n for n in agent.get_graph().nodes])
