"""Render a Claude Code transcript (stream-json from `claude -p`, or a session .jsonl) as Markdown.

usage: python scripts/transcript_to_md.py <transcript.jsonl> > transcript.md
"""
from __future__ import annotations

import json
import sys

MAX_IN, MAX_OUT = 2500, 2000


def clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n] + f"\n… [{len(s) - n} more characters]"


def main(path: str) -> None:
    agents: dict[str, str] = {}
    print(f"# Transcript: `{path.split('/')[-1]}`\n")
    for line in open(path):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("type")
        who = agents.get(ev.get("parent_tool_use_id") or "", "orchestrator")
        if ev.get("isSidechain") or ev.get("agentId"):
            who = ev.get("agentId", "subagent")
        msg = ev.get("message") or {}
        if not isinstance(msg, dict):
            msg = {"content": str(msg)}
        content = msg.get("content")
        if t == "system" and ev.get("subtype") == "init":
            print(f"_session `{ev.get('session_id')}`, model `{ev.get('model')}`_\n")
        elif t == "result":
            print(f"\n---\n**Result:** {ev.get('subtype')}, {ev.get('num_turns')} turns, "
                  f"{round((ev.get('duration_ms') or 0) / 60000, 1)} min, cost ${ev.get('total_cost_usd')}\n")
            if ev.get("result"):
                print(clip(str(ev["result"]), 6000))
        elif t in ("assistant", "user") and content:
            if isinstance(content, str):
                print(f"\n**[{who}] {t}:**\n\n{clip(content, MAX_OUT)}\n")
                continue
            for c in content:
                ct = c.get("type")
                if ct == "text" and c.get("text", "").strip():
                    print(f"\n**[{who}] {t}:**\n\n{clip(c['text'], 6000)}\n")
                elif ct == "tool_use":
                    inp = c.get("input", {})
                    if c["name"] in ("Agent", "Task"):
                        agents[c["id"]] = inp.get("subagent_type", "subagent")
                        print(f"\n### ▶ {who} → {agents[c['id']]}: {inp.get('description', '')}\n")
                    print(f"<details><summary>[{who}] tool call: <code>{c['name']}</code></summary>\n\n```json\n"
                          f"{clip(json.dumps(inp, indent=1), MAX_IN)}\n```\n</details>\n")
                elif ct == "tool_result":
                    res = c.get("content")
                    if isinstance(res, list):
                        res = "\n".join(x.get("text", "") for x in res if isinstance(x, dict))
                    flag = " ⚠️ error/blocked" if c.get("is_error") else ""
                    print(f"<details><summary>[{who}] result{flag}</summary>\n\n```\n{clip(str(res), MAX_OUT)}\n```\n"
                          f"</details>\n")


if __name__ == "__main__":
    main(sys.argv[1])
