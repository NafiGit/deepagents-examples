"""Run the same trajectory checks on a recorded TraceLogger event list (JSON).
Usage: python check_trajectory.py events.json"""
import json, sys

events = json.load(open(sys.argv[1]))
tools = [e["name"] for e in events if e["kind"] == "tool"]
checks = {
    "plans before acting": bool(tools) and tools[0] == "write_todos",
    "word_count called exactly once": tools.count("word_count") == 1,
    "report written": "write_file" in tools,
    "no tool errors": all(e.get("status") != "error" for e in events if e["kind"] == "tool"),
}
print("tool order:", tools)
for name, ok in checks.items():
    print(("PASS " if ok else "FAIL ") + name)
