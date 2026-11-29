"""Middleware that turns list-of-blocks tool results into one plain string.

MCP tools return content blocks like [{'type': 'text', 'text': ...}].
Some OpenAI-compatible endpoints only accept string message content.
"""
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage


def _flat(msg):
    if isinstance(msg, ToolMessage) and isinstance(msg.content, list):
        parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in msg.content]
        msg.content = "\n".join(parts)
    return msg


class FlattenToolText(AgentMiddleware):
    def wrap_tool_call(self, request, handler):
        return _flat(handler(request))

    async def awrap_tool_call(self, request, handler):
        return _flat(await handler(request))
