"""Report honesty check: every decimal number in a report must trace to a JSON artifact.

Stops the reporter from rounding up, inventing a metric, or quoting a number it
never computed. The check is context-aware: when a line (or the header of the
markdown-table column a number sits in) names a metric, the number must match a
JSON value stored under that metric's key, not just any number somewhere.
Lines containing "(external)" are skipped (for cited literature values).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NUM_RE = re.compile(r"(?<![\w.])([-+−]?\d+\.\d+)(\s?%)?")

# alias regex (on lowercased text) -> predicate on a JSON key-path component
METRIC_ALIASES: list[tuple[str, re.Pattern, callable]] = [
    ("balanced_accuracy", re.compile(r"balanced[ _-]?acc"), lambda k: k == "balanced_accuracy"),
    ("accuracy", re.compile(r"(?<!balanced )(?<!balanced_)\baccuracy\b"), lambda k: k == "accuracy"),
    ("average_precision", re.compile(r"pr[ _-]?auc|average[ _]precision"), lambda k: k == "average_precision"),
    ("roc_auc", re.compile(r"roc[ _-]?auc|\bauc\b"), lambda k: "auc" in k),
    ("precision", re.compile(r"(?<!average )(?<!average_)\bprecision\b"), lambda k: k == "precision"),
    ("recall", re.compile(r"\brecall\b|\btpr\b|true positive rate"), lambda k: k in ("recall", "tpr") or k.endswith("_tpr")),
    ("f1", re.compile(r"\bf1\b"), lambda k: k.startswith("f1") or k.endswith("f1")),
    ("brier", re.compile(r"brier"), lambda k: "brier" in k),
]


def _leaves(obj, path: tuple, out: list[tuple[tuple, float]]):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append((path, float(obj)))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _leaves(v, path + (str(k).lower(),), out)
    elif isinstance(obj, list):
        for v in obj:
            _leaves(v, path, out)


def known_numbers(run_dir) -> list[tuple[tuple, float]]:
    vals: list[tuple[tuple, float]] = []
    for p in Path(run_dir).rglob("*.json"):
        if p.name == "report_check.json":
            continue
        try:
            _leaves(json.loads(p.read_text()), (p.stem.lower(),), vals)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return vals


def metrics_in(text: str) -> list[str]:
    t = text.lower()
    return [name for name, rx, _ in METRIC_ALIASES if rx.search(t)]


def _pool(known, metric_names):
    if not metric_names:
        return [v for _, v in known]
    preds = [pred for name, _, pred in METRIC_ALIASES if name in metric_names]
    return [v for path, v in known if any(pred(k) for k in path for pred in preds)]


def _matches(value: float, decimals: int, pct: bool, pool: list[float]) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    targets = [(value / 100, tol / 100)] if pct else [(value, tol), (value / 100, tol / 100)]
    return any(abs(abs(k) - abs(c)) <= t for c, t in targets for k in pool)


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def report_numbers_match(report_path, run_dir) -> dict:
    known = known_numbers(run_dir)
    unmatched, checked = [], 0
    header: list[str] | None = None
    for lineno, line in enumerate(Path(report_path).read_text().splitlines(), 1):
        is_table = line.strip().startswith("|")
        if not is_table:
            header = None
        elif header is None:
            header = _split_row(line)
            continue
        elif set(line.replace("|", "").strip()) <= set("-: "):
            continue
        if "(external)" in line:
            continue
        cells = _split_row(line) if is_table else [line]
        for j, cell in enumerate(cells):
            table_ctx = ""
            if is_table:
                col_head = header[j] if header and j < len(header) else ""
                table_ctx = f"{col_head} {cells[0]}"
            prev_end = 0
            for m in NUM_RE.finditer(cell):
                # context = text since the previous number (so "AUC 0.86, accuracy 0.97" checks each
                # number against its own metric), falling back to the table column / row header
                segment = cell[prev_end:m.start()]
                prev_end = m.end()
                names = metrics_in(segment) or metrics_in(table_ctx)
                raw, pct = m.group(1).replace("−", "-"), bool(m.group(2))
                checked += 1
                if not _matches(float(raw), len(raw.split(".")[1]), pct, _pool(known, names)):
                    unmatched.append({"line": lineno, "number": m.group(0).strip(), "metric_context": names,
                                      "context": line.strip()[:160]})
    return {"report": str(report_path), "numbers_checked": checked, "unmatched": unmatched,
            "status": "pass" if not unmatched else "fail"}
