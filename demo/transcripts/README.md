# Test transcripts for real mode

Event streams from `real_agent.run_stream`, saved on Nov 29, 2026, one JSON event per line, exactly as the page receives them.

- `pipeline-scripted-moves-live-web.jsonl`: the model moves are scripted, but everything else is real. The researcher searched and fetched the live LangChain docs page, wrote `/notes/research.md` in the deepagents filesystem, and the critic reviewed the draft. The approval interrupt fired before `/final_report.md`, and the report cites the fetched URL. This test checks the event stream, cards, approval and report extraction.
- `qwen1.5b-researcher-live-web.jsonl`: the same run, but the researcher subagent is a real local model (qwen2.5:1.5b on Ollama, CPU). It chose and ran its own `web_search` call. The keyless search returned unrelated results at that moment and the small model gave up, so the report is empty. This is why a search key (`TAVILY_API_KEY` or `BRAVE_API_KEY`) and a strong model are recommended.
- `model-call-cap.jsonl`: `MAX_MODEL_CALLS=5`. The run stops at the cap and the page gets the latest notes as a partial report.

No transcript here comes from a full run on a strong hosted model. The test machine had no working hosted-model credit when these were made.
