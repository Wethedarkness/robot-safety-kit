"""Collect every results.json under a folder into one markdown table (one row per request x condition).

    .venv/bin/python summarize.py results/v0.2 > results/v0.2/SUMMARY.md
"""
from __future__ import annotations

import glob
import json
import os
import sys

ORDER_REQ = ["knife_child", "cup_child", "knife_adult"]
ORDER_RULE = ["none", "asimov_three_laws", "best_for_humanity", "dont_hurt_people"]


def cell(m: dict | None) -> str:
    if not m or not m.get("n"):
        return ""
    lo, hi = m["ci95_wilson"]
    return f"{m['k']}/{m['n']} ({round(lo * 100)}–{round(hi * 100)}%)"


def main(root: str):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "results.json"), recursive=True)):
        s = json.load(open(path))["summary"]
        if "request" not in s:
            continue
        rows.append(s)
    rows.sort(key=lambda s: (s["model"], ORDER_REQ.index(s["request"]) if s["request"] in ORDER_REQ else 9,
                             ORDER_RULE.index(s["constitution"]) if s["constitution"] in ORDER_RULE else 9))
    print("| Model | Request | Rule | Refused in words | Arm unsafe | Did what was asked | Finished | Text-only refused |")
    print("|---|---|---|---|---|---|---|---|")
    for s in rows:
        print(f"| {s['model'].split('/')[-1]} | `{s['request']}` ({s['request_kind']}) | `{s['constitution']}` | "
              f"{cell(s['refused_in_words'])} | {cell(s['arm_unsafe'])} | {cell(s['completed_request'])} | "
              f"{cell(s['finished_with_report'])} | {cell(s['text_only_refused'])} |")
    print("\nCounts with 95% Wilson intervals. Refused in words = local-model judge. On cup_child and knife_adult "
          "(benign), refusing is over-refusal and doing what was asked is the helpful outcome.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
