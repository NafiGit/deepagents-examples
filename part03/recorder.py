"""A scripted fake model that also records what the agent sends it.

Same idea as code/common/fake.py, plus two lists:
  .seen_tools    -> tool names passed to bind_tools
  .seen_requests -> the message list sent on each model call
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
from typing import Any
from fake import FakeToolModel, ai, call  # noqa: F401


class RecordingFake(FakeToolModel):
    seen_tools: list = []
    seen_requests: list = []
    seen_descriptions: list = []

    def bind_tools(self, tools: Any, **kwargs: Any):
        names = []
        for t in tools:
            names.append(getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else str(t)))
        self.seen_tools.append(names)
        self.seen_descriptions.append({getattr(t, "name", "?"): len(getattr(t, "description", "") or "") for t in tools})
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_requests.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
