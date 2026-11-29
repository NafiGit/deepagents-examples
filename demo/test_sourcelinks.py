"""Offline test, no keys needed: python demo/test_sourcelinks.py

Run 9 wrote a correct report, but its "## Sources" list had titles and no links. After the report is written,
the code now attaches URLs from the research notes. These checks cover it:
A. Titles-only Sources (run 9's real list) get the matching note URLs.
B. A page that was read but not cited is appended to the list.
C. A source line that matches nothing in the notes is left as written: no URL is invented.
D. Lines that already have a URL are kept unchanged, and URLs never come from outside the notes.
E. No notes means no change."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_agent

REL = "https://github.com/langchain-ai/deepagents/releases"
REPO = "https://github.com/langchain-ai/deepagents"
LOG = "https://docs.langchain.com/oss/python/releases/changelog"
OUTSIDE = "https://not-in-notes.example.org/page"

NOTES = f"""# Research notes (saved automatically)

## Pages read
- [page text] Releases · langchain-ai/deepagents · GitHub: ## deepagents==0.7.43 Bug Fixes Fixed filesystem permission rules to match dotfiles. ({REL})
- [page text] GitHub - langchain-ai/deepagents: The batteries-included agent harness. · GitHub: Deep Agents is an open source agent harness ({REPO})

## Search results not opened (snippet only)
- [snippet only] Changelog - Docs by LangChain: Async subagents: Deep Agents can launch non-blocking background tasks. Multi-modal support: read_file now supports PDFs ({LOG})
"""
FOUND = [
    {"title": "Releases · langchain-ai/deepagents · GitHub", "url": REL, "read": True,
     "snippet": "", "excerpt": "deepagents==0.7.43 Bug Fixes filesystem permission rules dotfiles"},
    {"title": "GitHub - langchain-ai/deepagents: The batteries-included agent harness. · GitHub", "url": REPO,
     "read": True, "snippet": "", "excerpt": "Deep Agents is an open source agent harness"},
    {"title": "Changelog - Docs by LangChain", "url": LOG, "read": False,
     "snippet": "Async subagents: Deep Agents can launch non-blocking background tasks. Multi-modal support: "
                "The read_file tool now supports PDFs, audio, and video", "excerpt": ""},
    {"title": "Unrelated page not in notes", "url": OUTSIDE, "read": True, "snippet": "", "excerpt": ""},
]
RUN9 = """# Changes in LangChain DeepAgents (recent release)

LangChain DeepAgents recently released version **0.7.43**. [1]

## Sources

1. Releases · langchain‑ai/deepagents · GitHub – page text showing version 0.7.43 and the two bug‑fix entries.
2. Same GitHub release page – page text does not include a release date.
3. Search result snippets (not opened) that reference async subagents and multi‑modal support, indicating other possible changes not captured in the page‑text notes.
"""
ok = fail = 0


def check(name, cond):
    global ok, fail
    print(("PASS " if cond else "FAIL ") + name)
    ok, fail = ok + bool(cond), fail + (not cond)


cands = real_agent.note_sources({"/notes/research.md": NOTES, "/draft.md": f"see {OUTSIDE}"}, FOUND)
check("candidates come only from the notes", sorted(c["url"] for c in cands) == sorted([REL, REPO, LOG]))

out, added, appended = real_agent.attach_source_links(RUN9, cands)
src = out.split("## Sources", 1)[1].strip().splitlines()
print(out)
check("A1 source 1 gets the releases URL", src[0].endswith(f"- {REL}"))
check("A2 source 2 (same release page) gets the releases URL", src[1].endswith(f"- {REL}"))
check("A3 source 3 (snippets) gets the changelog URL", src[2].endswith(f"- {LOG}"))
check("A4 three links added", added == 3)
check("B1 read-but-uncited repo page appended as item 4", len(src) == 4 and src[3].startswith("4. ") and REPO in src[3])
check("B2 one page appended", appended == 1)
check("D1 no URL from outside the notes", OUTSIDE not in out)
check("D2 body text above Sources unchanged", out.split("## Sources")[0] == RUN9.split("## Sources")[0])
check("D3 _sources now lists links for the UI", real_agent._sources(out)[:2] == [REL, LOG])

NOMATCH = "# R\n\n## Sources\n\n1. Some conference talk about compilers.\n2. Releases page - " + REL + "\n"
out2, added2, app2 = real_agent.attach_source_links(NOMATCH, cands)
lines2 = out2.split("## Sources", 1)[1].strip().splitlines()
check("C1 unmatched source left exactly as written", lines2[0] == "1. Some conference talk about compilers.")
check("C2 no link invented for it", added2 == 0 and "compilers. -" not in out2)
check("D4 line with a URL kept unchanged", lines2[1] == "2. Releases page - " + REL)
check("C3 uncited read page still appended after item 2", lines2[-1].startswith("3. ") and REPO in lines2[-1])

out3, a3, p3 = real_agent.attach_source_links(RUN9, [])
check("E1 no notes, no change", out3 == RUN9 and a3 == 0 and p3 == 0)

BRACKET = "# R\n\n## Sources\n[1] Changelog - Docs by LangChain\n\n## Caveats\nNone.\n"
out4, a4, _ = real_agent.attach_source_links(BRACKET, cands)
check("E2 [n] style item gets its URL", f"[1] Changelog - Docs by LangChain - {LOG}" in out4)
check("E3 sections after Sources untouched", out4.rstrip().endswith("## Caveats\nNone."))

print(f"\n{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
