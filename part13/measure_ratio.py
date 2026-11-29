"""Measure prompt characters of the Part 12 agent's first request with the
char-counting fake, to compare with the real token count Llama 4 Scout reported
for the same request (logs/part12-logger-real.txt, call 1: in=4074)."""
import sys
sys.path.insert(0, "../part12")
from research_agent.fake_models import FakeToolModel, ai
from research_agent.trace_logger import TraceLogger
from agent_app import build_agent
from scripted import TEXT

log = TraceLogger()
build_agent(FakeToolModel(responses=[ai("ok")])).invoke(
    {"messages": [{"role": "user", "content": f"How many words: {TEXT}"}]},
    config={"callbacks": [log]})
chars = log.events[0]["prompt_chars"]
print("first request chars:", chars, "| real input tokens: 4074 | chars per token:", round(chars / 4074, 2))
