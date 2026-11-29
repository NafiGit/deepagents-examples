"""Build deep agents from different provider strings and model objects.

No model is called here, so placeholder keys are enough to construct the
clients. Set real keys in your shell before you invoke an agent.
"""
import os
os.environ.setdefault("ANTHROPIC_API_KEY", "placeholder")
os.environ.setdefault("OPENAI_API_KEY", "placeholder")

from deepagents import create_deep_agent
from deepagents._models import resolve_model  # what create_deep_agent uses for strings
from langchain.chat_models import init_chat_model
from langchain_anthropic import ChatAnthropic

choices = {
    "string, Anthropic": "anthropic:claude-sonnet-4-6",
    "string, OpenAI": "openai:gpt-5.4",
    "init_chat_model": init_chat_model("anthropic:claude-sonnet-4-6", temperature=0, max_tokens=4000),
    "provider class": ChatAnthropic(model_name="claude-sonnet-4-6"),
}
for label, model in choices.items():
    agent = create_deep_agent(model=model)
    m = resolve_model(model)
    name = getattr(m, "model", None) or getattr(m, "model_name", None)
    extra = f" responses_api={m.use_responses_api}" if hasattr(m, "use_responses_api") else ""
    print(f"{label:18} -> {type(m).__name__}({name}){extra}  agent={type(agent).__name__}")
