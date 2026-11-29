"""Entry point for Agent Server (langgraph.json -> ./graph.py:agent).
Do not pass a checkpointer here: the server injects its own."""
from agent_app import build_agent

agent = build_agent("anthropic:claude-sonnet-4-6")
