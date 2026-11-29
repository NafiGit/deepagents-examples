"""A local trace logger for deep agents. No account, no network.

Attach it with config={"callbacks": [TraceLogger()]}. It records every model
call and tool call with its duration, token usage and which agent made it
(deepagents writes the subagent name to the `lc_agent_name` metadata key).
"""
from __future__ import annotations

import json
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


class TraceLogger(BaseCallbackHandler):
    def __init__(self, echo: bool = True, jsonl_path: str | None = None):
        self.echo = echo
        self.jsonl_path = jsonl_path
        self.events: list[dict[str, Any]] = []
        self._open: dict[UUID, dict[str, Any]] = {}
        self._t0 = time.perf_counter()

    # ---- helpers -------------------------------------------------------
    def _start(self, run_id: UUID, kind: str, name: str, metadata: dict | None) -> None:
        agent = (metadata or {}).get("lc_agent_name") or "main"
        self._open[run_id] = {"kind": kind, "name": name, "agent": agent,
                              "start": time.perf_counter()}

    def _end(self, run_id: UUID, **extra: Any) -> None:
        ev = self._open.pop(run_id, None)
        if ev is None:
            return
        ev["ms"] = round((time.perf_counter() - ev.pop("start")) * 1000, 1)
        ev["step"] = len(self.events) + 1
        ev.update(extra)
        self.events.append(ev)
        if self.jsonl_path:
            with open(self.jsonl_path, "a") as f:
                f.write(json.dumps(ev) + "\n")
        if self.echo:
            if ev["kind"] == "model":
                u = ev.get("usage") or {}
                print(f"[{ev['step']:>2}] model  {ev['agent']:<12} {ev['ms']:>8.1f} ms "
                      f"in={u.get('input_tokens', '-')} out={u.get('output_tokens', '-')} "
                      f"chars={ev.get('prompt_chars', '-')} "
                      f"calls={ev.get('tool_calls')}")
            else:
                print(f"[{ev['step']:>2}] tool   {ev['agent']:<12} {ev['ms']:>8.1f} ms "
                      f"{ev['name']} -> {ev.get('status')}")

    # ---- model calls ---------------------------------------------------
    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        self._start(run_id, "model", (serialized or {}).get("name", "chat_model"), metadata)

    def on_llm_end(self, response, *, run_id, **kw):
        msg = response.generations[0][0].message
        usage = getattr(msg, "usage_metadata", None)
        calls = [c["name"] for c in getattr(msg, "tool_calls", [])]
        chars = (getattr(msg, "response_metadata", None) or {}).get("prompt_chars")
        self._end(run_id, usage=dict(usage) if usage else None, tool_calls=calls,
                  prompt_chars=chars)

    def on_llm_error(self, error, *, run_id, **kw):
        self._end(run_id, error=repr(error)[:200])

    # ---- tool calls ----------------------------------------------------
    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, **kw):
        self._start(run_id, "tool", (serialized or {}).get("name", "tool"), metadata)

    def on_tool_end(self, output, *, run_id, **kw):
        status = getattr(output, "status", "success")
        self._end(run_id, status=status)

    def on_tool_error(self, error, *, run_id, **kw):
        self._end(run_id, status="error", error=repr(error)[:200])

    # ---- summary -------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        models = [e for e in self.events if e["kind"] == "model"]
        tools = [e for e in self.events if e["kind"] == "tool"]
        tin = sum((e.get("usage") or {}).get("input_tokens", 0) for e in models)
        tout = sum((e.get("usage") or {}).get("output_tokens", 0) for e in models)
        return {
            "model_calls": len(models),
            "tool_calls": len(tools),
            "input_tokens": tin,
            "output_tokens": tout,
            "model_ms": round(sum(e["ms"] for e in models), 1),
            "tool_ms": round(sum(e["ms"] for e in tools), 1),
            "wall_ms": round((time.perf_counter() - self._t0) * 1000, 1),
        }
