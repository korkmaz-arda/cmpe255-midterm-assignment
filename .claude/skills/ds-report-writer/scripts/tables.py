"""Print the report's markdown tables straight from a run's JSON artifacts.

usage: python .claude/skills/ds-report-writer/scripts/tables.py --run runs/adult [--out runs/adult/07_report/tables.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PANEL = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "brier_score"]
LABEL = {"roc_auc": "ROC-AUC", "average_precision": "PR-AUC", "accuracy": "Accuracy",
         "balanced_accuracy": "Balanced accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
         "brier_score": "Brier score"}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def split_table(m) -> str:
    rows = [("Source", m["source"]), ("Rows (raw)", m["n_raw_rows"]),
            ("Exact duplicates removed", m["n_exact_duplicates_removed"]), ("Train rows", m["n_train"]),
            ("Hold-out rows", m["n_holdout"]), ("Positive rate, train", f"{m['pos_rate_train']:.4f}"),
            ("Positive rate, hold-out", f"{m['pos_rate_holdout']:.4f}"), ("Seed", m["seed"]),
            ("Stratified on", m["stratified_on"])]
    return "| Split | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)


def cv_table(cv) -> str:
    key = {"brier_score": "brier_score"}
    head = "| Candidate (CV, train, 5-fold) | " + " | ".join(LABEL[m] for m in PANEL) + " |"
    sep = "|---|" + "---|" * len(PANEL)
    lines = [head, sep]
    chosen = (cv.get("selection") or {}).get("chosen")
    for name in cv["complexity_order"]:
        c = cv["candidates"][name]["metrics"]
        cells = []
        for m in PANEL:
            k = key.get(m, m)
            v = c.get(k)
            cells.append(f"{v['mean']:.3f} ± {v['std']:.3f}" if v else "n/a")
        label = f"**{name}** (chosen)" if name == chosen else name
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def holdout_table(h) -> str:
    lines = ["| Metric (hold-out) | Model | 95% CI | Dummy baseline | Lift |", "|---|---|---|---|---|"]
    for m in PANEL:
        ci = h["metrics_ci95"][m]
        lines.append(f"| {LABEL[m]} | {h['metrics'][m]:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | "
                     f"{h['baseline']['metrics'][m]:.3f} | {h['lift_over_baseline'][m]:+.3f} |")
    g = h.get("cv_vs_holdout")
    if g:
        lines += ["", f"CV vs hold-out ROC-AUC: CV {g['cv_mean']:.3f} ± {g['cv_std']:.3f}, hold-out "
                      f"{g['holdout']:.3f}, gap {g['gap_in_cv_std']:+.2f} CV std: {g['flag']}."]
    lines += [f"Threshold {h['threshold']:.2f} (source: {h['threshold_source']}). "
              f"Calibration: Brier score {h['calibration']['brier_score']:.3f}, ECE {h['calibration']['ece_10_bins']:.3f}."]
    return "\n".join(lines)


def slice_tables(h) -> str:
    out = []
    for col, s in h["slices"].items():
        out.append(f"**Slice: {col}** (hold-out). Equal-opportunity gap (TPR max-min): "
                   f"{s['equal_opportunity_gap_tpr']}; selection-rate ratio (min/max): {s['selection_rate_ratio_min_over_max']}")
        out.append("")
        out.append("| Group | n | Base rate | Selection rate | TPR | FPR | Precision | Accuracy | ROC-AUC |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for g, v in sorted(s["groups"].items(), key=lambda kv: -kv[1]["n"]):
            if "note" in v:
                out.append(f"| {g} | {v['n']} | {v['note']} |||||||")
                continue
            f = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
            out.append(f"| {g} | {v['n']} | {f(v['base_rate'])} | {f(v['selection_rate'])} | {f(v['tpr'])} | "
                       f"{f(v['fpr'])} | {f(v['precision'])} | {f(v['accuracy'])} | {f(v['roc_auc'])} |")
        out.append("")
    return "\n".join(out)


def probe_table(p) -> str:
    lines = ["| Probe | Status |", "|---|---|"]
    lines += [f"| {x['probe']} | {x['status']} |" for x in p["probes"]]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = Path(a.run)
    parts = []
    if (m := load(r / "data" / "split_manifest.json")):
        parts += ["### Split", split_table(m)]
    if (cv := load(r / "04_model" / "cv_results.json")):
        parts += ["### Cross-validation (train only)", cv_table(cv)]
    if (p := load(r / "05_gate" / "probes.json")):
        parts += ["### Leakage probes", probe_table(p)]
    if (h := load(r / "06_holdout" / "holdout_metrics.json")):
        parts += ["### Hold-out", holdout_table(h), "### Slices", slice_tables(h)]
    text = "\n\n".join(parts) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
