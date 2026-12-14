"""Copy the subagent transcripts of a headless team run into the run folder and render them.

Claude Code stores each session under ~/.claude/projects/<project>/<session_id>[.jsonl|/...].
usage: python scripts/collect_subagent_transcripts.py <team_run.jsonl> <dest_dir>
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


def session_id(stream_path: str) -> str | None:
    for line in open(stream_path):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("session_id"):
            return ev["session_id"]
    return None


def main(stream_path: str, dest: str) -> None:
    sid = session_id(stream_path)
    if not sid:
        print("no session id in stream")
        return
    base = Path.home() / ".claude" / "projects"
    found = [p for p in base.glob(f"*/{sid}/**/*.jsonl")]
    out = Path(dest) / "subagents"
    out.mkdir(parents=True, exist_ok=True)
    for p in found:
        target = out / p.name
        shutil.copy(p, target)
        md = subprocess.run([sys.executable, str(Path(__file__).with_name("transcript_to_md.py")), str(target)],
                            capture_output=True, text=True).stdout
        target.with_suffix(".md").write_text(md)
        print(f"collected {p.name}")
    print(f"{len(found)} subagent transcript(s) for session {sid}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
