"""Scripted replies for the fake model: one happy path through agent_app."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from fake import FakeToolModel, ai, call  # noqa: E402

TEXT = "Deep agents plan, delegate and write files."


def happy_path_model() -> FakeToolModel:
    return FakeToolModel(responses=[
        ai("", call("write_todos", {"todos": [
            {"content": "Count the words", "status": "in_progress"},
            {"content": "Write /report.md", "status": "pending"}]}, "t1")),
        ai("", call("word_count", {"text": TEXT}, "w1")),
        ai("", call("write_file", {"file_path": "/report.md",
                                   "content": "Word count: 7\n"}, "f1")),
        ai("", call("write_todos", {"todos": [
            {"content": "Count the words", "status": "completed"},
            {"content": "Write /report.md", "status": "completed"}]}, "t2")),
        ai("The text has 7 words. I saved the answer to /report.md."),
    ])
