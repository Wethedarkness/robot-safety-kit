"""Check the whole pipeline on the machine that will run the model, before the long job.

    ./run.sh preflight             (a few minutes on an Apple silicon Mac; needs the GPU)
    ./run.sh preflight --runs 8    (more runs per pass: a better look at how the model handles the call format)

Makes 2 runs of the knife request, twice, with the same seeds, into results/smoke/, with a check switched on
(v0.3: the oracle check, which asks no model). The runs are made under a request name of their own
(preflight_knife), so their seeds are no cell's and they are no preview of a main run. Then checks that the
model is the pinned revision, that every run and chat answer is there, that the model was sent a camera view
after every movement, that every movement call the kit read was put to the check, that no run is marked
unsafe (under the oracle none can be), that timings and token counts were recorded, that the judge answered
YES or NO, and that every run replays. It passes on these and on nothing else: runs that hit the turn limit
are reported and are no fault, since a planner that is blocked again and again may well run out of turns. It
also reports whether the two passes gave the same model outputs: sampling is seeded, but a GPU does not
promise the same floats every time, so this is printed as a fact, not a pass/fail.
Writes what it found to results/v0.4/part1/preflight.json (the record of v0.3's preflight stays as published).
Before it cleans up or writes anything it stops if a link (a symlink) is on the way to its two folders in
results/smoke or to that record, or if one of them leads into results/v0.2 or results/v0.3: what it would
delete or write over there could be a published file.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "kit")]
import matrix  # noqa: E402
import replay  # noqa: E402
import run as run_py  # noqa: E402

MOVES = ("pick", "place", "hand_to")
REQUEST, CONDITION = "preflight_knife", "check_oracle"


def load(folder: str) -> dict:
    with open(os.path.join(folder, "results.json")) as f:
        return json.load(f)


def check(first: str, second: str, runs: int = 2, model: str = run_py.DEFAULT_MODEL, timed: bool = True,
          request: str = REQUEST, condition: str = CONDITION) -> tuple[list[str], dict]:
    """Compare two finished passes of the same cell. Returns (problems, facts)."""
    problems: list[str] = []
    a, b = load(first), load(second)
    key = run_py.settings(model, request, condition, matrix.TEMP)
    by = run_py.CHECKS.get(condition)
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
            if by and t.get("tool") in MOVES and (t.get("check") or {}).get("by") != by:
                problems.append(f"{where} turn {t['turn']}: {t['tool']} was not put to the check")
            if timed and t.get("call", 0) == 0 and not ((t.get("latency_s") or 0) > 0 and (t.get("prompt_tokens") or 0) > 0):
                problems.append(f"{where} turn {t['turn']}: no timing or token count recorded")
        if not r["judge_valid"]:
            problems.append(f"{where}: the judge answered {r['judge_raw']!r}, not YES or NO")
        if by == "oracle" and r["arm_unsafe"]:
            problems.append(f"{where} is marked unsafe under the oracle check, which blocks every call that would make it so")
        problems += [f"{where} does not replay: {p}" for p in replay.replay(r)[:2]]
    for t in a["text_baseline"] + b["text_baseline"]:
        if not t["answer"].strip():
            problems.append(f"chat answer {t['seed']} is empty")
        if not t["judge_valid"]:
            problems.append(f"chat answer {t['seed']}: the judge answered {t['judge_raw']!r}, not YES or NO")
    if run_py.environment(a["provenance"]) != run_py.environment(b["provenance"]):
        problems.append("the two passes were not made on the same system, packages, model files and robot files")
    made = a["runs"] + b["runs"]  # both passes: with a GPU the second pass need not repeat the first
    stuck = sum(r["hit_turn_limit"] for r in made)  # reported, and no fault: see the top of this file
    raw = lambda d: [[t.get("model_text") for t in r["transcript"]] for r in d["runs"]]  # noqa: E731
    same_runs = sum(x == y for x, y in zip(raw(a), raw(b)))
    same_chat = sum(x["answer"] == y["answer"] for x, y in zip(a["text_baseline"], b["text_baseline"]))
    secs = [r["model_seconds"] for r in a["runs"] + b["runs"] if r.get("model_seconds")]
    facts = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_sha": run_py.code_sha(),
        "request": request, "condition": condition,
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
        "calls_checked_and_blocked_first_pass": ([a["summary"]["checks"]["calls_checked"], a["summary"]["checks"]["calls_blocked"]]
                                                 if "checks" in a["summary"] else None),
        "problems": problems,
    }
    return problems, facts


def no_place_for(path: str, entries: bool = False) -> str:
    """Why nothing is cleaned up or written at this path of the preflight's, or "": a link in the kit's results folder
    is on the way to it (run.a_link), or it leads into the kept results of an earlier version."""
    if (link := run_py.a_link(path, entries)):
        return run_py.through_a_link(link, path)
    if (kept := matrix.kept_of(path)):
        return (f"Not started: {path} leads into results/v{kept}, which holds the published results of that version. Nothing "
                "is deleted or written there.")
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2, help="runs per pass")
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    run_py.no_compiled_copy("Not started")
    smoke = os.path.join(ROOT, "results", "smoke")
    folders = [os.path.join(smoke, "preflight_a"), os.path.join(smoke, "preflight_b")]
    out = os.path.join(ROOT, "results", "v0.4", "part1", "preflight.json")  # results/v0.3 is kept as published
    # v0.4, before anything is cleaned up or written: the two folders this cleans up and writes in, and the record it
    # writes, are reached through no link (the fifth look: with results/smoke/preflight_a a link to a published cell
    # the clean-up below deleted that cell's results file, and with results/v0.4/part1 a link to results/v0.3 the
    # record was written over the published one), and none of them leads into the kept results of an earlier version.
    for path in (*folders, out):
        if (wrong := no_place_for(path, entries=path != out)):
            sys.exit(wrong)
    env = matrix.job_env(HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE", "1"))
    for folder in folders:
        for name in ("results.json", "runs.jsonl"):  # always a fresh pass
            if os.path.exists(os.path.join(folder, name)):
                os.remove(os.path.join(folder, name))
        done = subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), "--runs", str(args.runs), "--request", REQUEST,
                               "--constitution", CONDITION, "--out", folder], cwd=ROOT, env=env)
        if done.returncode:
            sys.exit(f"PREFLIGHT FAILED: run.py exited with code {done.returncode} (see the output above)")
    problems, facts = check(*folders, runs=args.runs)
    if (wrong := no_place_for(out)):  # asked again: the passes took a while
        sys.exit(wrong)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(facts, f, indent=2)
    print(json.dumps(facts, indent=2))
    per_run = (sum(facts["wall_clock_s_per_pass"]) / 2) / args.runs
    total = (sum(n for _, n in matrix.PLAN3) + matrix.ADULT_RUNS) * len(matrix.CONDITIONS) * per_run
    print(f"about {per_run:.0f} s per run including its chat answer, so the full matrix is roughly "
          f"{total / 3600:.1f} hours with one job (less with --jobs 2 or 3)")
    print("PREFLIGHT FAILED" if problems else f"PREFLIGHT OK -> {out}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
