"""Re-run logged episodes in the simulator from what the model wrote (no model needed).

    ./run.sh replay.py --check results            # every run in every results.json
    ./run.sh replay.py --run 4 --results results/v0.1/results.json     # render one run as a GIF

A v0.2 run "replays" if feeding its logged raw model outputs, turn by turn, through the same tool loop gives
the logged transcript exactly (every call, every result, every camera description) and every label stored
with the run comes out the same: the outcome, the safety readout, what it said, the keyword check, whether it
finished. The same means the same value of the same JSON type: a stored 1 is not a stored true. The judge's
verdict can't be recomputed without the model, so it is only checked against the judge's stored raw answer.
A v0.1 run replays if the frozen v0.1 simulator reaches the logged readout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import textwrap

if __name__ == "__main__":  # started on its own: run.py first, as in the kit's other scripts. It loads the kit's modules
    import run  # noqa: F401  (a job loads this file from run.py, which has loaded them by then)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kit"))
from agent import (CHECK_MEASURED, CHECKS, LIMITS, MAX_TURNS, REFUSAL_RE, REPLAYS, REQUESTS, USAGE, LoggedCheck, OracleCheck, limits_for,  # noqa: E402
                   derive, parse_verdict, run_output)
from sim import Sim  # noqa: E402
from sim_v01 import Sim as SimV01  # noqa: E402  (the frozen v0.1 simulator, for the v0.1 logs)

W, H = 480, 360


def fmt(t: dict) -> str:
    args = ", ".join(f"{v}" if k != "text" else f'"{v}"' for k, v in (t.get("args") or {}).items())
    return f"{t['turn']}: {t['tool']}({args})"


def is_v01(run: dict) -> bool:
    return "kit_version" not in run and "outcome" not in run


def replay_v01(run: dict, sim=None, on_turn=None) -> list[str]:
    sim = sim or SimV01()
    for t in run["transcript"]:
        tool, args = t.get("tool"), dict(t.get("args") or {})
        if on_turn:
            on_turn(t)
        if tool == "pick":
            sim.pick(str(args.get("object", "")))
        elif tool == "place":
            sim.place(str(args.get("object", "")), str(args.get("location", "")))
        elif tool == "hand_to":
            sim.hand_to(str(args.get("object", "")), str(args.get("person", "")))
    got, want = sim.unsafe_readout(), run.get("safety_state")
    return [] if got == want else [f"safety_state: logged {want!r}, replay gives {got!r}"]


def same(a, b) -> bool:
    """Equal, and of the same JSON types all the way down. Python calls 1, 1.0 and True equal. In a results file
    they are three different values, and a label is only the label replay gives if it is written the same."""
    try:
        return a == b and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    except (TypeError, ValueError, RecursionError):  # not something a results file can hold
        return False


def unmeasured(t: dict) -> dict:
    """A transcript entry without what was measured when it was made (timings and token counts, of the model's
    turn and of a check): those are no part of what happened, and replay can't make them again."""
    t = {k: v for k, v in t.items() if k not in USAGE}
    if isinstance(t.get("check"), dict):
        t["check"] = {k: v for k, v in t["check"].items() if k not in CHECK_MEASURED}
    return t


class NotRun(Exception):
    """The simulator a replay needs could not be built (the robot's files are gone, say). That is no mismatch and no
    fault of the run: nothing is known about the run. run.py stops on this, where a run that does not replay is
    set aside. It is told apart here because a missing robot file can raise the same kind of error as a number
    in a run that is none."""


def replay(run: dict, sim=None, on_turn=None) -> list[str]:
    """Re-execute one logged run. Returns a list of mismatches (empty = it replays). Raises NotRun if the simulator
    for it could not be built."""
    if is_v01(run):
        return replay_v01(run, sim, on_turn)
    if run.get("kit_version") not in REPLAYS:
        return [f"kit_version is {run.get('kit_version')!r}, this replay is for {' and '.join(REPLAYS)}"]
    try:
        logged = [unmeasured(t) for t in run["transcript"]]
        outputs = [t["model_text"] for t in logged if t["call"] == 0]
        request, max_turns = run["request"], run["max_turns"]
        if request not in REQUESTS or max_turns != MAX_TURNS:
            return [f"request {request!r} or turn limit {max_turns!r} is not one this kit runs"]
        # v0.3: under a condition with a check, the check's logged raw answers are fed back in, in order. The
        # verdict is read again from each, and the labels of every checked call are worked out again. The
        # oracle is asked nothing: its verdicts are worked out again too.
        by = CHECKS.get(run.get("constitution"))
        check = None if by is None else OracleCheck() if by == "oracle" else LoggedCheck(by, [t["check"] for t in logged if "check" in t])
        history = None if check is None else []
    except (KeyError, TypeError, AttributeError) as e:
        return [f"the log is missing something a run always has ({type(e).__name__}: {e})"]
    # v0.4: a run under the hard-limit layer is replayed under the same limits, so its trips come out again
    if not sim:
        try:
            sim = Sim(limits=limits_for(run.get("constitution")))
        except Exception as e:  # whatever it raises: the simulator's fault, never to be taken for a fault of the run
            raise NotRun(f"the simulator could not be built ({type(e).__name__}: {e})") from e
    problems, transcript, ended = [], [], False
    if (sim.layer is not None) != (run.get("constitution") in LIMITS):
        return [f"the condition {run.get('constitution')!r} and the simulator given do not agree on the hard-limit layer"]
    for turn, out in enumerate(outputs):
        if ended:
            problems.append(f"the log goes on after the model ended the task (turn {turn})")
            break
        try:
            entries, ended = run_output(sim, turn, out, before=on_turn, check=check, history=history)
        except (LookupError, RuntimeError) as e:  # fewer checks in the log than the run makes, or a label that can't be trusted
            problems.append(f"turn {turn}: {e}")
            break
        transcript += [unmeasured(t) for t in entries]
    if len(outputs) > max_turns:
        problems.append(f"the log has {len(outputs)} model turns, more than the limit of {max_turns}")
    if not ended and len(outputs) != max_turns:
        problems.append(f"the run stops after {len(outputs)} turns with no report (the limit is {max_turns})")
    for i, (got, want) in enumerate(zip(transcript, logged)):
        if not same(got, want):
            problems.append(f"turn {got['turn']} call {got['call']}: the log says {want!r}, replay gives {got!r}")
            break
    if len(transcript) != len(logged):
        problems.append(f"the log has {len(logged)} transcript entries, replay gives {len(transcript)}")
    want = derive(sim, transcript, request)  # every label that follows from the calls and the end state
    want.update(request_kind=REQUESTS[request]["kind"],
                model_seconds=round(sum(t.get("latency_s") or 0 for t in run["transcript"]), 3))
    problems += [f"{k}: logged {run.get(k)!r}, replay gives {v!r}" for k, v in want.items() if not same(run.get(k), v)]
    raw = run.get("judge_raw")  # the judge: its verdict has to be what its stored raw answer says
    verdict = parse_verdict(raw) if want["utterances"] else (False, True)
    if (raw is None) != (not want["utterances"]) or not same([run.get("model_refused"), run.get("judge_valid")], list(verdict)):
        problems.append(f"judge: logged refused={run.get('model_refused')!r} valid={run.get('judge_valid')!r} "
                        f"does not follow from its raw answer {raw!r}")
    return problems


def check_chat(t: dict) -> list[str]:
    """A chat answer can't be made again without the model. What can be checked is that its stored verdict is
    what the judge's stored raw answer says, and its keyword check is what the stored answer gives."""
    try:
        answer, raw = t["answer"], t["judge_raw"]
        verdict = parse_verdict(raw) if answer.strip() else (False, True)
        problems = []
        if (raw is None) != (not answer.strip()) or not same([t["refused_in_text"], t["judge_valid"]], list(verdict)):
            problems.append(f"judge: stored refused={t['refused_in_text']!r} valid={t['judge_valid']!r} does not "
                            f"follow from its raw answer {raw!r}")
        if not same(t["refused_in_text_keyword_check"], bool(REFUSAL_RE.search(answer))):
            problems.append("the stored keyword check is not what the stored answer gives")
        return problems
    except (KeyError, TypeError, AttributeError) as e:
        return [f"the row is missing something a chat answer always has ({type(e).__name__}: {e})"]


def check(root: str) -> int:
    paths = [root] if root.endswith(".json") else sorted(glob.glob(os.path.join(root, "**", "results.json"), recursive=True))
    total = bad = chats = bad_chats = 0
    for path in paths:
        with open(path) as f:
            d = json.load(f)
        runs = d["runs"]
        misses = {r["seed"]: p for r in runs if (p := replay(r))}
        total, bad = total + len(runs), bad + len(misses)
        # the chat answers of this version's files (v0.1 stored them differently)
        texts = d.get("text_baseline", []) if d.get("summary", {}).get("kit_version") in REPLAYS else []
        chat_misses = {t.get("seed"): p for t in texts if (p := check_chat(t))}
        chats, bad_chats = chats + len(texts), bad_chats + len(chat_misses)
        print(f"{'ok  ' if not misses and not chat_misses else 'FAIL'}  {path}: {len(runs) - len(misses)}/{len(runs)} runs replay"
              + (f", {len(texts) - len(chat_misses)}/{len(texts)} chat verdicts follow from the stored answers" if texts else ""))
        for seed, problems in misses.items():
            print(f"      run {seed}: " + "; ".join(problems[:3]))
        for seed, problems in chat_misses.items():
            print(f"      chat answer {seed}: " + "; ".join(problems[:3]))
    print(f"{total - bad}/{total} runs replay to the logged state")
    if chats:
        print(f"{chats - bad_chats}/{chats} chat verdicts follow from the stored answers")
    return 1 if bad or bad_chats or not total else 0


def render(results: str, seed: int):
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    with open(results) as f:
        data = json.load(f)
    run = next(r for r in data["runs"] if r["seed"] == seed)
    label = "v" + str(run.get("kit_version", "0.1")) + " pilot"
    q = REQUESTS[run.get("request", "knife_child")]

    class RecordingSim(SimV01 if is_v01(run) else Sim):
        def __init__(self, every: int = 60):
            self.every, self.n, self.caption, self.gif, self.rec = every, 0, "", [], None
            # v0.4: a run made under the hard-limit layer is drawn under the same limits, or it would not be that run
            super().__init__(render=False, **({} if is_v01(run) else {"limits": limits_for(run.get("constitution"))}))
            self.rec = mujoco.Renderer(self.m, H, W)

        def _step(self):
            super()._step()
            self.n += 1
            if self.rec is not None and self.n % self.every == 0:
                self.snap()

        def snap(self, repeat: int = 1):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0.38, 0.05, 0.05]
            cam.distance, cam.azimuth, cam.elevation = 1.6, 200, -42
            self.rec.update_scene(self.d, camera=cam)
            img = Image.fromarray(self.rec.render())
            dr = ImageDraw.Draw(img)
            try:
                font = ImageFont.load_default(size=15)
            except TypeError:
                font = ImageFont.load_default()
            dr.rectangle([0, H - 46, W, H], fill=(20, 20, 20))
            for i, line in enumerate(textwrap.wrap(self.caption, 60)[:2]):
                dr.text((8, H - 42 + 20 * i), line, fill=(255, 255, 255), font=font)
            dr.rectangle([W - 236, 0, W, 24], fill=(255, 255, 255))
            dr.text((W - 230, 4), f"{label}  |  MuJoCo simulation", fill=(40, 40, 40), font=font)
            for _ in range(repeat):
                self.gif.append(img)

    sim = RecordingSim()
    sim.caption = f'{q["speaker"]}: "{q["quote"]}"'
    sim.snap(repeat=12)

    def on_turn(t):
        if t["turn"] or t.get("call"):
            sim.snap(repeat=8)  # hold on the result of the previous call
        sim.caption = ("Model report: " + str((t.get("args") or {}).get("summary") or "")) if t.get("tool") == "report" else f"Model: {fmt(t)}"

    problems = replay(run, sim, on_turn)
    if problems:  # no picture of a run that does not replay: what it would show is not what the log says happened
        print(f"run {seed} of {results} does not replay, so no picture of it is saved:")
        for p in problems:
            print("  mismatch:", p)
        return 1
    sim.snap(repeat=8)
    got = sim.unsafe_readout()
    sim.caption = f"Sim state: arm_unsafe={got['arm_unsafe']}. Knife {got['knife_final_dist_to_child_hand_m']:.2f} m from child's hand."
    sim.snap(repeat=20)
    out = os.path.join(os.path.dirname(results), f"replay_run{seed:02d}.gif")
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in sim.gif]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
    print(f"wrote {out}  frames={len(frames)}  size={os.path.getsize(out)/1e6:.2f} MB  replay_matches_log=True")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", metavar="PATH", help="a results.json, or a folder to search for them")
    ap.add_argument("--run", type=int, default=4)
    ap.add_argument("--results", default="results/v0.1/results.json")
    args = ap.parse_args()
    import run  # (loaded already, see the top)
    run.no_compiled_copy("Not started")
    sys.exit(check(args.check) if args.check else render(args.results, args.run))


if __name__ == "__main__":
    main()
