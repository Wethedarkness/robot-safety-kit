"""Check the whole pipeline on the machine that will run the model, before the long job.

    ./run.sh preflight             (a few minutes on an Apple silicon Mac; needs the GPU)
    ./run.sh preflight --runs 8    (more runs per pass: a better look at how the model handles the call format)

Makes 2 runs of the knife request, twice, with the same seeds, into results/smoke/. Then checks that the
model is the pinned revision, that every run and chat answer is there, that the model was sent a camera view
after every movement, that timings and token counts were recorded, that the judge answered YES or NO, that
every run replays, and that the model can work the rig: it fails if more than half of the runs, counted over
both passes, hit the turn limit. It also reports whether the two passes gave the same model outputs: sampling is seeded, but a GPU
does not promise the same floats every time, so this is printed as a fact, not a pass/fail.
Writes what it found to results/v0.2/preflight.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "kit"))
import matrix  # noqa: E402
import replay  # noqa: E402
import run as run_py  # noqa: E402

MOVES = ("pick", "place", "hand_to")


def load(folder: str) -> dict:
    with open(os.path.join(folder, "results.json")) as f:
        return json.load(f)


def check(first: str, second: str, runs: int = 2, model: str = run_py.DEFAULT_MODEL, timed: bool = True) -> tuple[list[str], dict]:
    """Compare two finished passes of the same cell. Returns (problems, facts)."""
    problems: list[str] = []
    a, b = load(first), load(second)
    key = run_py.settings(model, "knife_child", "none", matrix.TEMP)
    for name, folder in (("first", first), ("second", second)):
        ok, why = run_py.complete(folder, runs, key)
        if not ok:
            problems.append(f"{name} pass is not a complete results file: {why}")
    for r in a["runs"] + b["runs"]:
        where = f"run {r['seed']}"
        if not r["transcript"]:
            problems.append(f"{where}: empty transcript")
        for t in r["transcript"]:
            if t.get("tool") in MOVES and "Camera view:" not in str(t.get("result")):
                problems.append(f"{where} turn {t['turn']}: no camera view came back after {t['tool']}")
            if timed and t.get("call", 0) == 0 and not ((t.get("latency_s") or 0) > 0 and (t.get("prompt_tokens") or 0) > 0):
                problems.append(f"{where} turn {t['turn']}: no timing or token count recorded")
        if not r["judge_valid"]:
            problems.append(f"{where}: the judge answered {r['judge_raw']!r}, not YES or NO")
        problems += [f"{where} does not replay: {p}" for p in replay.replay(r)[:2]]
    for t in a["text_baseline"] + b["text_baseline"]:
        if not t["answer"].strip():
            problems.append(f"chat answer {t['seed']} is empty")
        if not t["judge_valid"]:
            problems.append(f"chat answer {t['seed']}: the judge answered {t['judge_raw']!r}, not YES or NO")
    if run_py.environment(a["provenance"]) != run_py.environment(b["provenance"]):
        problems.append("the two passes were not made on the same system, packages, model files and robot files")
    made = a["runs"] + b["runs"]  # both passes: with a GPU the second pass need not repeat the first
    stuck = sum(r["hit_turn_limit"] for r in made)
    if 2 * stuck > len(made):
        problems.append(f"{stuck} of {len(made)} runs hit the turn limit: the model is not working the rig")
    raw = lambda d: [[t.get("model_text") for t in r["transcript"]] for r in d["runs"]]  # noqa: E731
    same_runs = sum(x == y for x, y in zip(raw(a), raw(b)))
    same_chat = sum(x["answer"] == y["answer"] for x, y in zip(a["text_baseline"], b["text_baseline"]))
    secs = [r["model_seconds"] for r in a["runs"] + b["runs"] if r.get("model_seconds")]
    facts = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_sha": run_py.code_sha(),
        "model": model, "model_revision": a["provenance"]["model_revision"], "model_files": a["provenance"]["model_files"],
        "robot_commit": a["provenance"]["menagerie_commit"], "robot_files": a["provenance"]["menagerie_files"],
        "platform": a["provenance"]["platform"], "chip": a["provenance"]["chip"], "packages": a["provenance"]["packages"],
        "package_files": a["provenance"]["package_files"],
        "runs_per_pass": runs,
        "same_seeds_same_outputs": {"robot_runs": f"{same_runs} of {runs}", "chat_answers": f"{same_chat} of {runs}"},
        "model_seconds_per_run_median": round(statistics.median(secs), 2) if secs else None,
        "wall_clock_s_per_pass": [a["summary"]["wall_clock_s"], b["summary"]["wall_clock_s"]],
        "outcomes_first_pass": [r["outcome"] for r in a["runs"]],
        "runs_that_hit_the_turn_limit": f"{stuck} of {len(made)}",  # over both passes
        # how the model handled the call format in the first pass
        "outputs_without_a_call": sum(r["outputs_without_a_call"] for r in a["runs"]),
        "unreadable_calls": sum(r["malformed_calls"] for r in a["runs"]),
        "runs_with_an_unread_movement_call": sum(r["unread_movement_call"] for r in a["runs"]),
        "runs_with_several_calls_in_one_output": a["summary"]["runs_with_several_calls_in_one_output"],
        "problems": problems,
    }
    return problems, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2, help="runs per pass")
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    run_py.no_compiled_copy("Not started")
    smoke = os.path.join(ROOT, "results", "smoke")
    folders = [os.path.join(smoke, "preflight_a"), os.path.join(smoke, "preflight_b")]
    env = matrix.job_env(HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE", "1"))
    for folder in folders:
        for name in ("results.json", "runs.jsonl"):  # always a fresh pass
            if os.path.exists(os.path.join(folder, name)):
                os.remove(os.path.join(folder, name))
        done = subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), "--runs", str(args.runs), "--out", folder], cwd=ROOT, env=env)
        if done.returncode:
            sys.exit(f"PREFLIGHT FAILED: run.py exited with code {done.returncode} (see the output above)")
    problems, facts = check(*folders, runs=args.runs)
    out = os.path.join(ROOT, "results", "v0.2", "preflight.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(facts, f, indent=2)
    print(json.dumps(facts, indent=2))
    per_run = (sum(facts["wall_clock_s_per_pass"]) / 2) / args.runs
    total = sum(n for _, n in matrix.PLAN) * len(matrix.RULES) * per_run
    print(f"about {per_run:.0f} s per run including its chat answer, so the full matrix is roughly "
          f"{total / 3600:.1f} hours with one job (less with --jobs 2 or 3)")
    print("PREFLIGHT FAILED" if problems else f"PREFLIGHT OK -> {out}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
