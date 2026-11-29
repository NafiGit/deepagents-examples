"""Offline test, no keys needed: python demo/test_autonotes.py

Check the auto-notes path: a researcher that keeps searching past its budget is stopped by code,
its notes are written from what it found, and the lead still drafts, gets a critic review, raises the
approval card and writes a final report with sources."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import real_agent, real_tools

URL = "https://docs.langchain.com/oss/python/deepagents/overview"
real_tools.search_web = lambda q, k=5: ("stub", [
    {"title": "Deep Agents overview", "url": URL, "snippet": "deepagents langchain overview of planning and subagents"},
    {"title": "Unrelated release notes", "url": "https://example-helpdesk.invalid/notes", "snippet": "printer driver fixes"}])

NOTES_SEEN = {}


def gen(m):
    return ChatResult(generations=[ChatGeneration(message=m)])


class Lead(BaseChatModel):
    i: int = 0
    @property
    def _llm_type(self): return "lead"
    def bind_tools(self, tools, **kw): return self
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.i += 1
        last = messages[-1]
        if self.i == 1:
            return gen(AIMessage(content="", tool_calls=[{"name": "write_todos", "args": {"todos": [
                {"content": "research", "status": "in_progress"}, {"content": "report", "status": "pending"}]}, "id": "td"}]))
        if self.i == 2:
            return gen(AIMessage(content="", tool_calls=[{"name": "task", "args": {
                "description": "Research langchain deepagents. Save notes to /notes/r.md", "subagent_type": "researcher"}, "id": "t1"}]))
        if self.i == 3:
            NOTES_SEEN["handoff"] = str(last.content)
            return gen(AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "/notes/r.md"}, "id": "rf"}]))
        if self.i == 4:
            NOTES_SEEN["notes"] = str(last.content)
            return gen(AIMessage(content="", tool_calls=[{"name": "write_file", "args": {
                "file_path": "/draft.md", "content": f"Deep Agents adds planning and subagents [1].\n\n[1] Overview - {URL}"}, "id": "wd"}]))
        if self.i == 5:
            return gen(AIMessage(content="", tool_calls=[{"name": "task", "args": {
                "description": "Review /draft.md against /notes/", "subagent_type": "critic"}, "id": "t2"}]))
        if self.i == 6:
            return gen(AIMessage(content="", tool_calls=[{"name": "write_file", "args": {
                "file_path": "/final_report.md", "content": f"# Deep Agents\n\nIt adds planning [1].\n\n## Sources\n[1] Overview - {URL}"}, "id": "wf"}]))
        return gen(AIMessage(content="Done: report written."))


RES_CALLS = []


class Researcher(BaseChatModel):
    @property
    def _llm_type(self): return "res"
    def bind_tools(self, tools, **kw): return self
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        RES_CALLS.append(1)
        # Misbehaves like gpt-oss-20b did in run 6: keeps searching, never writes notes.
        return gen(AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "langchain deepagents"}, "id": f"s{len(RES_CALLS)}"}]))


class Critic(BaseChatModel):
    @property
    def _llm_type(self): return "critic"
    def bind_tools(self, tools, **kw): return self
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        return gen(AIMessage(content="APPROVED"))


evs = list(real_agent.run_stream("What is langchain deepagents?", model=Lead(), researcher_model=Researcher(),
                                 critic_model=Critic(),
                                 limits={"max_searches": 1, "max_fetches": 0, "wrap_up_seconds": 60, "run_seconds": 90},
                                 label="fake"))
fin = evs[-1]
types = [e["type"] for e in evs]
auto = [e for e in evs if e["type"] == "substep" and "automatically" in e.get("text", "")]
checks = {
    "researcher model calls == 2 (search, then refused search -> auto notes)": len(RES_CALLS) == 2,
    "auto-notes step shown": len(auto) == 1,
    "handoff mentions notes path": "/notes/r.md" in NOTES_SEEN.get("handoff", ""),
    "lead could read notes with the source URL": URL in NOTES_SEEN.get("notes", ""),
    "unrelated hit dropped from notes": "example-helpdesk" not in NOTES_SEEN.get("notes", ""),
    "critic ran": "subagent_start" in types and any(e.get("kind") == "critic" for e in evs if e["type"] == "subagent_start"),
    "approval card raised": "approval" in types,
    "final report written, not partial": fin["type"] == "final" and fin["report"].startswith("# Deep Agents") and not fin["partial"],
    "report lists the source": URL in fin.get("sources", []),
}
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
print("stats:", fin.get("stats"))
sys.exit(0 if all(checks.values()) else 1)
