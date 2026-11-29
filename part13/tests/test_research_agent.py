"""Deterministic evals for the capstone on the scripted fake models."""
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from research_agent.agent import build_research_agent
from research_agent import fake_models as fm
from research_agent.run import run, QUESTION


@pytest.fixture(scope="module")
def approved(tmp_path_factory):
    result, summary = run(fm.main_model(), fm.researcher_model(), fm.critic_model(),
                          approve=lambda a: {"type": "approve"},
                          out_dir=str(tmp_path_factory.mktemp("out")))
    return result, summary


def test_all_three_files_written(approved):
    _, s = approved
    assert s["files"] == ["/draft.md", "/final_report.md", "/notes/research.md"]


def test_paused_exactly_once_for_the_final_write(approved):
    assert approved[1]["approval_pauses"] == 1


def test_todos_all_completed(approved):
    assert [t["status"] for t in approved[1]["todos"]] == ["completed"] * 4


def test_both_subagents_used(approved):
    calls = [c for m in approved[0]["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
    assert [c["args"]["subagent_type"] for c in calls if c["name"] == "task"] == ["researcher", "critic"]


def test_every_report_line_has_a_source(approved):
    lines = [l for l in approved[0]["files"]["/final_report.md"]["content"].splitlines()
             if l and not l.startswith("#")]
    assert all("https://" in l for l in lines)


def test_reject_keeps_final_report_off_disk():
    agent = build_research_agent(fm.main_model(), fm.researcher_model(), fm.critic_model())
    cfg = {"configurable": {"thread_id": "reject-test"}}
    out = agent.invoke({"messages": [{"role": "user", "content": QUESTION}]}, config=cfg)
    assert out["__interrupt__"]
    out = agent.invoke(Command(resume={"decisions": [
        {"type": "reject", "message": "Not yet."}]}), config=cfg)
    assert "/final_report.md" not in out["files"]
    rejected = [m for m in out["messages"] if isinstance(m, ToolMessage) and m.name == "write_file"][-1]
    print("\n  tool message after reject:", rejected.status, "|", rejected.content[:100])
