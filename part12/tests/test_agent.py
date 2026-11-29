"""Deterministic evals: the fake model makes the run repeatable, so we can
assert on the trajectory (which tools, in what order, with what args) and on
the final state (files and todos)."""
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent_app import build_agent
from scripted import happy_path_model, TEXT
from fake import FakeToolModel, ai, call


def run(model):
    agent = build_agent(model)
    return agent.invoke({"messages": [{"role": "user", "content": f"How many words: {TEXT}"}]})


@pytest.fixture(scope="module")
def result():
    return run(happy_path_model())


def tool_calls(result):
    return [c for m in result["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]


def test_plans_before_acting(result):
    assert tool_calls(result)[0]["name"] == "write_todos"


def test_word_count_called_with_the_user_text(result):
    calls = [c for c in tool_calls(result) if c["name"] == "word_count"]
    assert len(calls) == 1
    assert calls[0]["args"] == {"text": TEXT}


def test_report_file_written(result):
    assert "/report.md" in result["files"]
    assert "7" in result["files"]["/report.md"]["content"]


def test_every_todo_completed(result):
    assert result["todos"], "agent never wrote a plan"
    assert {t["status"] for t in result["todos"]} == {"completed"}


def test_no_tool_errors(result):
    errors = [m for m in result["messages"] if isinstance(m, ToolMessage) and m.status == "error"]
    assert errors == []


def test_relative_path_is_normalized():
    """Found by the first test run: 'report.md' is stored as '/report.md'."""
    model = FakeToolModel(responses=[
        ai("", call("write_file", {"file_path": "report.md", "content": "x"}, "rel")),
        ai("Done."),
    ])
    assert list(run(model)["files"]) == ["/report.md"]


@pytest.mark.parametrize("args", [
    {"file_path": "/../secret.md", "content": "x"},   # path traversal
    {"file_path": "/notes.md"},                        # missing content
])
def test_bad_tool_args_become_readable_errors(args):
    """A bad tool argument must come back to the model as an error, not crash the run."""
    model = FakeToolModel(responses=[
        ai("", call("write_file", args, "bad")),
        ai("I could not write that file."),
    ])
    out = run(model)
    tm = [m for m in out["messages"] if isinstance(m, ToolMessage)][0]
    print("\n  tool said:", tm.status, "|", tm.content[:120].replace("\n", " "))
    assert tm.status == "error"
    assert out["files"] == {}
