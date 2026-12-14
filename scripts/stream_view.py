"""Live, compact view of a `claude -p --output-format stream-json` team run (reads stdin)."""
from __future__ import annotations

import json
import sys

agents: dict[str, str] = {}   # tool_use_id of an Agent call -> subagent name


def short(s, n=140):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


for line in sys.stdin:
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        continue
    who = agents.get(ev.get("parent_tool_use_id") or "", "orchestrator")
    t = ev.get("type")
    if t == "system" and ev.get("subtype") == "init":
        print(f"[init] session {ev.get('session_id')} model {ev.get('model')}", flush=True)
    elif t == "assistant":
        for c in ev.get("message", {}).get("content", []):
            if c.get("type") == "text" and c["text"].strip():
                print(f"[{who}] {short(c['text'], 220)}", flush=True)
            elif c.get("type") == "tool_use":
                inp = c.get("input", {})
                if c["name"] in ("Agent", "Task"):
                    agents[c["id"]] = inp.get("subagent_type", "subagent")
                    print(f"\n>>> [{who}] hands off to {agents[c['id']]}: {short(inp.get('description', ''))}", flush=True)
                else:
                    arg = inp.get("command") or inp.get("file_path") or inp.get("pattern") or inp.get("skill") or ""
                    print(f"    [{who}] {c['name']}: {short(arg)}", flush=True)
    elif t == "user":
        for c in ev.get("message", {}).get("content", []) if isinstance(ev.get("message", {}).get("content"), list) else []:
            if c.get("type") == "tool_result" and c.get("is_error"):
                txt = c.get("content")
                txt = txt if isinstance(txt, str) else json.dumps(txt)
                print(f"    [{who}] !! {short(txt, 200)}", flush=True)
            if c.get("type") == "tool_result" and c.get("tool_use_id") in agents:
                print(f"<<< {agents[c['tool_use_id']]} finished\n", flush=True)
    elif t == "result":
        print(f"[result] {ev.get('subtype')} turns={ev.get('num_turns')} "
              f"duration={round((ev.get('duration_ms') or 0) / 60000, 1)} min cost=${ev.get('total_cost_usd')}", flush=True)
