"""Offline test, no keys needed: python demo/test_readpages.py

Run 8 finished end to end but its researcher read no pages: every call went to searches, the notes were
search snippets only, and the report said no version came out after v0.6 when a v0.7 page existed. These
checks cover the guards added for that:
A. After 2 searches, a 3rd search is refused until a page is read; the refusal names result URLs to open,
   and the refused search does not use up the search budget.
B. A researcher that only ever searches: on its second refused call the code itself opens the 2 most
   relevant results (skipping unrelated hits and blocked addresses) and the notes carry [page text] lines.
C. A researcher that writes snippet-only notes without reading anything: the code opens the top results
   and appends their page text to the notes it is writing.
D. The critic prompt checks claims of absence and version/date claims, with today's date."""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import real_agent
import real_tools

REL = "https://github.com/langchain-ai/deepagents/releases"
BLOG = "https://www.langchain.com/blog/deep-agents-v0-7"
META = "http://169.254.169.254/latest/deepagents-langchain-release"
JUNK = "https://help.example-printer.invalid/notes"
HITS = [
    {"title": "deepagents releases langchain", "url": META, "snippet": "deepagents langchain release notes"},
    {"title": "Printer driver notes", "url": JUNK, "snippet": "printer fixes"},
    {"title": "Releases - langchain-ai/deepagents", "url": REL, "snippet": "deepagents langchain releases"},
    {"title": "Deep Agents v0.7 - LangChain blog", "url": BLOG, "snippet": "langchain deepagents v0.7 release"},
]
real_tools.search_web = lambda q, k=5: ("stub", [dict(h) for h in HITS])
PAGES = {REL: "deepagents 0.7.11 released November 2026. Fixes subagent streaming.",
         BLOG: "Deep Agents v0.7 adds async subagents and a new todo middleware."}
FETCHED = []


class FakeResp:
    status_code = 200
    headers = {"content-type": "text/plain"}

    def __init__(self, url):
        self.url, self.text = url, PAGES.get(url, "")


def fake_get(url, params=None, headers=None):
    err = real_tools._check_url(url)  # keep the real blocked-address rule
    if err:
        raise ValueError(err)
    FETCHED.append(url)
    return FakeResp(url)


real_tools._get = fake_get


def gen(m):
    return ChatResult(generations=[ChatGeneration(message=m)])


class Lead(BaseChatModel):
    i: int = 0
    seen: dict = {}

    @property
    def _llm_type(self): return "lead"
    def bind_tools(self, tools, **kw): return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.i += 1
        last = messages[-1]
        steps = {
            1: AIMessage(content="", tool_calls=[{"name": "write_todos", "args": {"todos": [
                {"content": "research", "status": "in_progress"}]}, "id": "td"}]),
            2: AIMessage(content="", tool_calls=[{"name": "task", "args": {
                "description": "Research what changed in langchain deepagents releases. Save notes to /notes/r.md",
                "subagent_type": "researcher"}, "id": "t1"}]),
            3: AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"file_path": "/notes/r.md"}, "id": "rf"}]),
        }
        if self.i == 4:
            self.seen["notes"] = str(last.content) if isinstance(last, ToolMessage) else ""
            return gen(AIMessage(content="", tool_calls=[{"name": "write_file", "args": {
                "file_path": "/final_report.md", "content": f"# Deepagents\n\n0.7.11 [1].\n\n## Sources\n[1] Releases - {REL}"},
                "id": "wf"}]))
        if self.i in steps:
            return gen(steps[self.i])
        return gen(AIMessage(content="Done."))


def researcher(script):
    calls = []

    class R(BaseChatModel):
        @property
        def _llm_type(self): return "res"
        def bind_tools(self, tools, **kw): return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            calls.append(str(messages[-1].content) if isinstance(messages[-1], ToolMessage) else "")
            return gen(script(len(calls)))
    return R(), calls


def search(n): return AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "langchain deepagents releases"}, "id": f"s{n}"}])
def fetch(n, url): return AIMessage(content="", tool_calls=[{"name": "fetch_page", "args": {"url": url}, "id": f"f{n}"}])
def write(n, body): return AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"file_path": "/notes/r.md", "content": body}, "id": f"w{n}"}])


def run(script):
    FETCHED.clear()
    lead = Lead()
    lead.seen = {}
    res, calls = researcher(script)
    evs = list(real_agent.run_stream("What changed in langchain deepagents releases?", model=lead, researcher_model=res,
                                     critic_model=None,
                                     limits={"max_searches": 3, "max_fetches": 3, "wrap_up_seconds": 60, "run_seconds": 120},
                                     label="fake"))
    return evs[-1], lead.seen.get("notes", ""), calls, evs


checks = {}

# A: polite researcher, gets refused once, then reads.
def script_a(n):
    if n <= 3:
        return search(n)
    if n == 4:
        return fetch(n, REL)
    if n == 5:
        return write(n, f"- deepagents 0.7.11 released November 2026 ({REL}) (page text)")
    return AIMessage(content="Saved 1 finding to /notes/r.md.")
fin, notes, calls, _ = run(script_a)
checks["A: 3rd search refused with 'read a page first'"] = "read a page first" in calls[3]
checks["A: refusal lists a result URL to open"] = REL in calls[3] or BLOG in calls[3]
checks["A: refused search did not use the search budget"] = fin["stats"]["searches"] == 2
checks["A: researcher then read the releases page"] = fin["stats"]["pages_read_urls"] == [REL]
checks["A: no code reads needed"] = FETCHED == [REL]

# B: stubborn researcher, searches forever.
fin, notes, calls, evs = run(lambda n: search(n))
checks["B: researcher ended after its 2nd refused search"] = len(calls) == 4
checks["B: code read 2 pages"] = fin["stats"]["pages_read"] == 2
checks["B: blocked 169.254.169.254 address never fetched"] = META not in FETCHED
checks["B: unrelated printer page never fetched"] = JUNK not in FETCHED
checks["B: notes have [page text] for both pages"] = notes.count("[page text]") >= 2 and "0.7.11" in notes and "v0.7" in notes
checks["B: notes tag unopened hits [snippet only]"] = "[snippet only]" in notes
checks["B: page shows the code's reads as steps"] = sum("opened by the code" in str(e.get("text", "")) for e in evs) == 2
checks["B: final report written"] = not fin["partial"] and fin["report"].startswith("# Deepagents")

# C: researcher writes snippet-only notes straight after one search.
def script_c(n):
    return search(n) if n == 1 else (write(n, "- deepagents latest is v0.6 (snippet only)") if n == 2 else AIMessage(content="Saved 1 finding."))
fin, notes, calls, _ = run(script_c)
checks["C: researcher's own note kept"] = "v0.6 (snippet only)" in notes
checks["C: code appended 'Pages read by code' with page text"] = "Pages read by code" in notes and "0.7.11" in notes
checks["C: 2 pages read"] = fin["stats"]["pages_read"] == 2

# E: refusal still lists URLs when the refused query shares no words with the results (run 9 showed an empty list)
b = real_tools.RunBudget(searches=3, fetches=3, seconds=30)
b.record("Releases", REL, "deepagents releases")
msg = b.read_first_message("totally different words here")
checks["E: read-first refusal falls back to listing result URLs"] = REL in msg

# D: critic prompt
cp = real_agent.critic_prompt()
checks["D: critic checks claims of absence"] = "Claims of absence" in cp and "Snippet-only notes cannot prove absence" in cp
checks["D: critic checks versions/dates with today's date"] = "newer version" in cp and dt.date.today().isoformat() in cp

for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
sys.exit(0 if all(checks.values()) else 1)
