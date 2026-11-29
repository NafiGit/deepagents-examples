"""Offline test, no keys needed: python demo/test_followups.py

Checks three guards seen in live runs on free-tier models:
1. The researcher is not cut off by its first over-budget search: one refused call is let through, so page
   reads still in budget get used. The second refused call ends it with auto notes.
2. An empty critic reply reaches the lead as "Critic returned no findings." instead of a blank result.
3. A lead that stops with "I will now write the final report" without writing it is nudged once, then
   raises the approval card and writes /final_report.md with sources."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import real_agent, real_tools

URL = "https://docs.langchain.com/oss/python/deepagents/overview"
real_tools.search_web = lambda q, k=5: ("stub", [
    {"title": "Deep Agents overview", "url": URL, "snippet": "deepagents langchain overview of planning and subagents"}])


class FakeResp:
    status_code = 200
    headers = {"content-type": "text/plain"}
    url = URL
    text = "Deep Agents adds planning, a virtual filesystem and subagents to LangChain agents."


real_tools._get = lambda url, params=None, headers=None: FakeResp()

SEEN = {}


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
            return gen(AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "/notes/r.md"}, "id": "rf"}]))
        if self.i == 4:
            SEEN["notes"] = str(last.content)
            return gen(AIMessage(content="", tool_calls=[{"name": "write_file", "args": {
                "file_path": "/draft.md", "content": f"Deep Agents adds planning [1].\n\n[1] Overview - {URL}"}, "id": "wd"}]))
        if self.i == 5:
            return gen(AIMessage(content="", tool_calls=[{"name": "task", "args": {
                "description": "Review /draft.md against /notes/", "subagent_type": "critic"}, "id": "t2"}]))
        if self.i == 6:
            SEEN["critic_result"] = str(last.content) if isinstance(last, ToolMessage) else None
            # Misbehaves like the lead in run 7: promises the report, writes nothing.
            return gen(AIMessage(content="I will now revise the draft accordingly and produce the final report."))
        if self.i == 7:
            SEEN["nudge"] = str(last.content) if isinstance(last, HumanMessage) else None
            return gen(AIMessage(content="", tool_calls=[{"name": "write_file", "args": {
                "file_path": "/final_report.md", "content": f"# Deep Agents\n\nIt adds planning [1].\n\n## Sources\n[1] Overview - {URL}"}, "id": "wf"}]))
        return gen(AIMessage(content="Done: report written."))


RES = []


class Researcher(BaseChatModel):
    @property
    def _llm_type(self): return "res"
    def bind_tools(self, tools, **kw): return self
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        RES.append(1)
        n = len(RES)
        if n == 3:  # after one refused search, it reads a page that is still in budget
            return gen(AIMessage(content="", tool_calls=[{"name": "fetch_page", "args": {"url": URL}, "id": f"f{n}"}]))
        return gen(AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "langchain deepagents"}, "id": f"s{n}"}]))


class Critic(BaseChatModel):
    @property
    def _llm_type(self): return "critic"
    def bind_tools(self, tools, **kw): return self
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        return gen(AIMessage(content=""))  # empty reply, like run 7


evs = list(real_agent.run_stream("What is langchain deepagents?", model=Lead(), researcher_model=Researcher(),
                                 critic_model=Critic(),
                                 limits={"max_searches": 1, "max_fetches": 2, "wrap_up_seconds": 60, "run_seconds": 120},
                                 label="fake"))
fin = evs[-1]
types = [e["type"] for e in evs]
checks = {
    "researcher calls == 4 (search, refused search, page read, 2nd refused -> auto notes)": len(RES) == 4,
    "one page read used after the first refusal": fin.get("stats", {}).get("fetches") == 1,
    "notes include the page that was read": "## Pages read" in SEEN.get("notes", ""),
    "empty critic reply became 'Critic returned no findings.'": SEEN.get("critic_result") == real_agent.NO_FINDINGS,
    "lead was nudged once": bool(SEEN.get("nudge")) and "final_report.md" in SEEN["nudge"],
    "approval card raised": types.count("approval") == 1,
    "final report written, not partial": fin["type"] == "final" and fin["report"].startswith("# Deep Agents") and not fin["partial"],
    "report lists the source": URL in fin.get("sources", []),
}
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
print("stats:", fin.get("stats"))
sys.exit(0 if all(checks.values()) else 1)
