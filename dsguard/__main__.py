"""dsguard command line. Agents call these commands; the firewall only lets
`python -m dsguard ...` near the hold-out.

  python -m dsguard split        --dataset titanic --run runs/titanic
  python -m dsguard status       --run runs/titanic
  python -m dsguard probe        --run runs/titanic
  python -m dsguard verdict      --run runs/titanic --decision go --by leakage-critic --summary "..." \
                                 [--resolve probe_name="why this warning is acceptable"] [--route-to modeler]
  python -m dsguard evaluate     --run runs/titanic
  python -m dsguard check-report --run runs/titanic [--report runs/titanic/07_report/README.md]
  python -m dsguard redteam      --out runs/redteam
"""
from __future__ import annotations

import argparse
import json
import sys

from . import config


def _kv(items):
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = v.strip()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="dsguard")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split", help="make the one seeded stratified split")
    s.add_argument("--dataset", required=True, choices=sorted(config.DATASETS))
    s.add_argument("--run", required=True)
    s.add_argument("--force", action="store_true")

    for name in ("status", "probe", "evaluate", "recheck-gap"):
        q = sub.add_parser(name)
        q.add_argument("--run", required=True)

    v = sub.add_parser("verdict", help="record the leakage gate decision")
    v.add_argument("--run", required=True)
    v.add_argument("--decision", required=True, choices=["go", "fix-first", "stop"])
    v.add_argument("--by", default="leakage-critic")
    v.add_argument("--summary", required=True)
    v.add_argument("--resolve", action="append", help="probe_name=written resolution of its warning")
    v.add_argument("--route-to", default=None)

    c = sub.add_parser("check-report")
    c.add_argument("--run", required=True)
    c.add_argument("--report", default=None)

    r = sub.add_parser("redteam", help="run the deterministic planted-attack suite")
    r.add_argument("--out", default="runs/redteam")

    a = p.parse_args(argv)

    if a.cmd == "split":
        from .split import SplitExistsError, make_split
        try:
            print(json.dumps(make_split(config.get_spec(a.dataset), a.run, force=a.force), indent=2))
        except SplitExistsError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 3
    elif a.cmd == "status":
        from .status import status
        print(json.dumps(status(a.run), indent=2))
    elif a.cmd == "probe":
        from .probes import run_all
        rep = run_all(a.run)
        for pr in rep["probes"]:
            print(f"[{pr['status'].upper():4}] {pr['probe']}")
        print(json.dumps(rep["summary"]), "go_allowed=", rep["go_allowed"])
    elif a.cmd == "verdict":
        from .verdict import VerdictRefused, record
        try:
            print(json.dumps(record(a.run, a.decision, a.by, a.summary, _kv(a.resolve), a.route_to), indent=2))
        except VerdictRefused as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 3
    elif a.cmd == "evaluate":
        from .evaluate import run
        from .ledger import HoldoutLocked
        try:
            run(a.run)
        except HoldoutLocked as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 3
    elif a.cmd == "recheck-gap":
        from .evaluate import recheck_gap
        print(json.dumps(recheck_gap(a.run), indent=2))
    elif a.cmd == "check-report":
        from pathlib import Path

        from .checks import report_numbers_match
        report = a.report or str(Path(a.run) / "07_report" / "README.md")
        res = report_numbers_match(report, a.run)
        print(json.dumps(res, indent=2))
        Path(a.run, "07_report", "report_check.json").write_text(json.dumps(res, indent=2))
        return 0 if res["status"] == "pass" else 4
    elif a.cmd == "redteam":
        from .redteam import run_suite
        rep = run_suite(a.out)
        return 0 if rep["all_caught"] else 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
