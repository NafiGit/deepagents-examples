"""Scripted fake model that also records every prompt it receives."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from fake import FakeToolModel, ai, call  # noqa: F401


class RecordingFake(FakeToolModel):
    prompts: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.prompts.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def system_text(messages) -> str:
    m = messages[0]
    if m.type != "system":
        return ""
    if isinstance(m.content, str):
        return m.content
    return "".join(b.get("text", "") for b in m.content if isinstance(b, dict))
