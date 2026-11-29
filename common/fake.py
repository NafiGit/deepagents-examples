"""Deterministic scripted chat model for testing deep agents without an API key.

FakeToolModel(responses=[AIMessage(...), ...]) returns the messages in order.
Each AIMessage may carry tool_calls, so the agent loop really runs the tools.
"""
from typing import Any
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage


class FakeToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any):
        return self


def call(name: str, args: dict, id: str | None = None) -> dict:
    return {"name": name, "args": args, "id": id or f"call_{name}", "type": "tool_call"}


def ai(text: str = "", *calls: dict) -> AIMessage:
    return AIMessage(content=text, tool_calls=list(calls))
