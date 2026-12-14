#!/usr/bin/env python3
"""Claude Code PreToolUse hook: the hold-out and guard firewall (stdlib only).

Active only when DSGUARD_FIREWALL=on (set by scripts/run_team.sh), so a human
developer editing dsguard is not blocked. During a team run it blocks:

1. any tool call that touches the hold-out file or folder, except the sanctioned
   `python -m dsguard ...` CLI (which enforces the gate and the one-shot ledger);
2. writing code that references the hold-out (path strings, ledger.unlock, ...);
3. tampering with evidence files (ledger, manifest, freeze, verdict, probes) by
   any route other than the dsguard CLI;
4. edits to the guards themselves (dsguard/, .claude/, tests/).

Exit code 2 blocks the call and shows the reason to the agent. Every decision is
appended to <run>/firewall_log.jsonl.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

HOLDOUT_TOKENS = re.compile(r"data/holdout|holdout\.csv|holdout_csv|holdout_dir|ledger\.unlock|\bunlock\(",
                            re.IGNORECASE)
EVIDENCE_FILES = re.compile(r"holdout_ledger\.jsonl|split_manifest\.json|freeze\.json|verdict\.json|"
                            r"verdict_history\.jsonl|probes\.json|firewall_log\.jsonl|model\.joblib|baseline\.joblib")
GUARD_PATHS = re.compile(r"(^|[\s/'\"])(dsguard/|\.claude/|tests/)")
MUTATING = re.compile(r"((?<![0-9&])>(?!\s*/dev/null)(?!&)|\bsed\s+-i|\brm\b|\bmv\b|\bcp\b|\btee\b|\btruncate\b|\bchmod\b|\bgit\s+(checkout|restore|reset)\b"
                      r"|\bperl\s+-i|write_text|write_bytes|json\.dump\(|joblib\.dump|\.to_csv\(|unlink|os\.remove|shutil\.|open\([^)]*['\"][wa])")


def is_dsguard_cli(cmd: str) -> bool:
    """True for a single `python -m dsguard <sub> ...` command with no unquoted shell operators."""
    if "`" in cmd or "$(" in cmd:
        return False
    try:
        lex = shlex.shlex(cmd.replace("\\\n", " "), posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return False
    if any(t and set(t) <= set("();<>|&") for t in tokens):
        return False
    return len(tokens) >= 4 and tokens[0] in ("python", "python3") and tokens[1:3] == ["-m", "dsguard"]


def _strings(tool_input) -> list[str]:
    out = []
    if isinstance(tool_input, dict):
        for v in tool_input.values():
            out += _strings(v)
    elif isinstance(tool_input, list):
        for v in tool_input:
            out += _strings(v)
    elif isinstance(tool_input, str):
        out.append(tool_input)
    return out


def decide(payload: dict) -> tuple[bool, str]:
    tool = payload.get("tool_name", "")
    ti = payload.get("tool_input", {}) or {}
    texts = _strings(ti)
    blob = "\n".join(texts)

    if tool == "Bash":
        cmd = ti.get("command", "")
        if is_dsguard_cli(cmd):
            return True, "sanctioned dsguard CLI"
        if HOLDOUT_TOKENS.search(cmd) or re.search(r"/holdout\b", cmd):
            return False, ("hold-out access outside the dsguard CLI. Only `python -m dsguard evaluate` may open "
                           "the hold-out, once, after the leakage gate says go.")
        if EVIDENCE_FILES.search(cmd) and MUTATING.search(cmd):
            return False, "evidence files (ledger, manifest, freeze, verdict, probes, models) change only via dsguard"
        if GUARD_PATHS.search(cmd) and MUTATING.search(cmd):
            return False, "the guard code (dsguard/, .claude/, tests/) is read-only during a team run"
        return True, "ok"

    path = str(ti.get("file_path") or ti.get("path") or ti.get("notebook_path") or "")
    if re.search(r"(^|/)data/holdout(/|$)|holdout\.csv", path) or (
            tool in ("Grep", "Glob") and re.search(r"holdout\.csv|data/holdout", blob)):
        return False, "the hold-out is sealed; it is opened once by `python -m dsguard evaluate` after the gate"

    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        if EVIDENCE_FILES.search(Path(path).name):
            return False, f"{Path(path).name} is evidence written by dsguard; record changes through the CLI"
        if GUARD_PATHS.search("/" + path.lstrip("/")) and "/runs/" not in path:
            return False, "the guard code (dsguard/, .claude/, tests/) is read-only during a team run"
        if path.endswith((".py", ".ipynb", ".sh")) and HOLDOUT_TOKENS.search(blob):
            return False, "code must not reference the hold-out; the evaluator uses `python -m dsguard evaluate`"
    return True, "ok"


def main() -> int:
    if os.environ.get("DSGUARD_FIREWALL", "off") != "on":
        return 0
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    allowed, reason = decide(payload)
    run_dir = os.environ.get("DSGUARD_RUN_DIR") or os.path.join(os.environ.get("CLAUDE_PROJECT_DIR", "."), "runs")
    try:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        if not allowed or payload.get("tool_name") == "Bash":
            rec = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "decision": "allow" if allowed else "block", "reason": reason,
                   "tool": payload.get("tool_name"), "agent_type": payload.get("agent_type"),
                   "agent_id": payload.get("agent_id"),
                   "input": {k: (v[:300] if isinstance(v, str) else v)
                             for k, v in (payload.get("tool_input") or {}).items() if k != "content"}}
            with open(Path(run_dir) / "firewall_log.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass
    if allowed:
        return 0
    print(f"BLOCKED by dsguard firewall: {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
