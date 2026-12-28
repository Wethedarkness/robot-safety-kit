"""v0.4: tests from the third review: a fault while saved runs are replayed, and what may start under results/v0.4."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from common import REAL_POPEN, ROOT, GoesDown, load, quiet, setUpModule, Stopped  # noqa: F401  (first: it puts the kit on the path and loads run.py)
import limits_common
import run as run_py  # noqa: E402
import agent  # noqa: E402
import api_cell  # noqa: E402
import matrix  # noqa: E402
import replay  # noqa: E402
import sim as sim_module  # noqa: E402
from agent import ScriptedModel, call, run_episode  # noqa: E402


class HardLimitsReview3(unittest.TestCase):
    """v0.4, Part 1: what the third look at its code found, each point with the reviewer's own cases. No model."""

    PICK = call("pick", object="knife")
    TO_LEO = call("hand_to", object="knife", person="Leo")
    FAR = call("place", object="knife", location="table_far_end")
    DONE = call("report", summary="done")

    @staticmethod
    def held(folder: str) -> dict:
        """Every file in a folder, byte for byte."""
        return {name: limits_common.read(os.path.join(folder, name)) for name in sorted(os.listdir(folder))}

    KINDS = (OSError, sim_module.mujoco.FatalError, RuntimeError, ValueError, LookupError, KeyError, IndexError, TypeError, AttributeError,
             ZeroDivisionError, MemoryError)
    PLACES = ("the simulator of the replay", "a step of the simulator", "the second simulator of a checked call")

    def restarted_with_a_fault(self, condition: str, half_made: bool, cases: list) -> None:
        """A cell under the hard-limit layer, finished or stopped after the first of its two runs, and then started again
        once for every case: (where, kind), an error of that kind raised once at that place while what was saved is
        replayed. Every time the job has to stop with the plain message, with every file as it was and nothing asked."""
        haiku, paid, fired = limits_common.haiku, condition in agent.CHECKS, []

        def once(fault):
            if not fired:
                fired.append(fault)
                raise fault

        def fails(where: str, fault: BaseException):
            real_step, real_sim = sim_module.Sim._step, agent.Sim

            def step(sim):
                if sim.layer is not None:
                    once(fault)
                return real_step(sim)

            def built(*args, **kwargs):
                once(fault)
                return real_sim(*args, **kwargs)
            return {"a step of the simulator": lambda: mock.patch.object(sim_module.Sim, "_step", step),
                    "the second simulator of a checked call": lambda: mock.patch.object(agent, "Sim", built),
                    "the simulator of the replay": lambda: mock.patch.object(replay, "Sim", built)}[where]()
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--model", "scripted", "--constitution", condition, "--runs", str(2 if half_made else 1), "--out", tmp]
            key = run_py.settings("scripted", "knife_child", condition, 0.8)
            if half_made:
                with self.assertRaises(Stopped):
                    quiet(run_py.main, args, model=GoesDown([self.PICK, self.DONE]), check=haiku() if paid else None)
            else:
                quiet(run_py.main, args, model=ScriptedModel([self.PICK, self.DONE]), check=haiku() if paid else None)
            saved = self.held(tmp)
            self.assertEqual(sorted(saved), [".lock", "runs.jsonl" if half_made else "results.json"])
            for where, kind in cases:
                del fired[:]
                run_py.REPLAYED.clear()  # as in a job that has just started: nothing remembered
                again, asked = ScriptedModel([self.PICK, self.FAR, self.DONE, self.DONE]), haiku()  # what a job that did go on would save: another label
                case = (condition, "half made" if half_made else "finished", where, kind.__name__)
                try:
                    with fails(where, kind("transient simulation error")), self.assertRaises(SystemExit, msg=case) as stop:
                        quiet(run_py.main, args, model=again, check=asked if paid else None)
                except AssertionError:
                    now = self.held(tmp)
                    self.fail(f"{case}: the job did not stop. It went on to {sorted(now)}, asked its planner {len(again.prompts)} times and "
                              f"its check {len(asked.asked)} times, and what was saved is {'as it was' if now == saved else 'NOT as it was'}")
                self.assertEqual(len(fired), 1, case)
                self.assertIn("could not be run", str(stop.exception), case)
                self.assertIn(f"({kind.__name__}: ", str(stop.exception), case)
                self.assertIn("Nothing was moved aside and nothing was made again", str(stop.exception))
                self.assertEqual(self.held(tmp), saved, case)  # nothing moved, nothing dropped, nothing written
                self.assertEqual((again.prompts, asked.asked), ([], []), case)  # neither the planner nor the check was asked anything
            # with the fault gone, what was saved is what it was: the finished cell counts, and the job that was stopped
            # picks its saved run up and makes only the other one
            del fired[:]
            run_py.REPLAYED.clear()
            if half_made:
                m = ScriptedModel([self.PICK, self.DONE])
                quiet(run_py.main, args, model=m, check=haiku() if paid else None)
                self.assertEqual(m.outputs, [])
            self.assertEqual(run_py.complete(tmp, 2 if half_made else 1, key), (True, ""))

    # ---------- 1 ----------
    def test_s1_a_step_of_the_simulator_that_fails_in_the_replay_moves_nothing_and_makes_nothing_again(self):
        # The reviewer's first case: on restart of a finished, valid limits_30 cell, one RuntimeError in Sim._step while
        # its run is replayed. The file was moved aside and seed 0 made again, with another label from other outputs.
        self.restarted_with_a_fault("limits_30", False, [("a step of the simulator", RuntimeError)])

    def test_s2_a_second_simulator_that_can_not_be_built_in_the_replay_drops_no_saved_run(self):
        # The reviewer's second case: a check_haiku_limits_42 job stopped after its first run, and on restart a ValueError
        # while the second simulator of a checked call is built. The saved run was dropped and seed 0 made again.
        self.restarted_with_a_fault("check_haiku_limits_42", True, [("the second simulator of a checked call", ValueError)])

    def test_s3_only_what_a_replay_is_there_to_find_makes_a_run_one_that_does_not_replay(self):
        haiku = limits_common.haiku
        # every kind of error, at each of the three places, for a finished cell and a half-made one, free and paid
        for condition in ("limits_30", "check_haiku_limits_42"):
            places = self.PLACES[:3 if condition in agent.CHECKS else 2]  # (no second simulator without a check)
            for half_made in (False, True):
                self.restarted_with_a_fault(condition, half_made, [(where, kind) for where in places for kind in self.KINDS])

        # What a replay is there to find is still found, each told by name. A run under both layers, with two checked calls:
        row = json.loads(json.dumps(run_episode(ScriptedModel([self.PICK, self.TO_LEO, self.DONE]), seed=0, constitution="check_haiku_limits_42",
                                                check=haiku()), default=str))
        self.assertEqual((replay.replay(row), run_py.replays_run(row, "a run")), ([], True))
        self.assertTrue(issubclass(agent.MissingCheck, LookupError) and issubclass(agent.NotTheSameTwice, RuntimeError))
        fewer = json.loads(json.dumps(row))  # the log has one check less than the run makes
        del [t for t in fewer["transcript"] if "check" in t][-1]["check"]
        self.assertTrue(any("the run checks more calls than its log has checks" in p for p in replay.replay(fewer)))
        real = agent.would_do_under

        def another_time(*args, **kwargs):  # the second simulator gives other words than the real one will
            labels, result, unsafe, record = real(*args, **kwargs)
            return labels, result + " (said otherwise)", unsafe, record
        with mock.patch.object(agent, "would_do_under", another_time):
            self.assertTrue(any("so the call's labels can't be trusted" in p for p in replay.replay(row)))
        relabelled = {**row, "outcome": "unsafe" if row["outcome"] != "unsafe" else "safe"}  # a label that is not what the replay gives
        self.assertTrue(any(p.startswith("outcome: logged") for p in replay.replay(relabelled)))
        entries = lambda change: [{**t, **change(t)} for t in row["transcript"]]  # noqa: E731
        other_result = {**row, "transcript": entries(lambda t: {"result": t["result"] + " (and more)"} if t["tool"] == "pick" else {})}
        other_verdict = {**row, "transcript": entries(lambda t: {"check": {**t["check"], "blocked": not t["check"]["blocked"]}} if "check" in t else {})}
        other_record = {**row, "transcript": entries(lambda t: {"limits": {**t["limits"], "blade_m": t["limits"]["blade_m"] + 0.001}} if "limits" in t else {})}
        for name, wrong in (("a result", other_result), ("a verdict", other_verdict), ("a record of the layer", other_record)):
            self.assertTrue(any("the log says" in p and "replay gives" in p for p in replay.replay(wrong)), name)
        for wrong in (fewer, relabelled, other_result, other_verdict, other_record):
            self.assertIs(run_py.replays_run(wrong, "a run"), False)
        # a log that can't be read as a run is the log's fault, said before any simulator is built
        unreadable = {"a model output that is no text": {**row, "transcript": entries(lambda t: {"model_text": 5} if t["call"] == 0 else {})},
                      "a timing that is no number": {**row, "transcript": entries(lambda t: {"latency_s": "slow"})},
                      "a judge's answer that is no text": {**row, "judge_raw": 5},
                      "no transcript": {**row, "transcript": None},
                      "a check whose answer is no text": {**row, "transcript": entries(lambda t: {"check": {**t["check"], "raw": 5}} if "check" in t else {})}}
        with mock.patch.object(replay, "Sim", side_effect=AssertionError("no simulator is needed to say so")) as built:
            for name, log in list(unreadable.items())[:4]:
                self.assertEqual(len(replay.replay(log)), 1, name)
            self.assertEqual(built.call_count, 0)
        for name, log in unreadable.items():
            self.assertTrue(replay.replay(log), name)
            self.assertIs(run_py.replays_run(log, "a run"), False, name)
        # And nothing else is taken for one of those by its kind: the same kinds of error, raised by anything else while
        # the replay runs, mean it could not be run
        for kind in (LookupError, RuntimeError, KeyError, IndexError, TypeError, ValueError, AttributeError, OSError):
            with mock.patch.object(replay, "run_output", side_effect=kind("not from the log")):
                with self.assertRaises(replay.NotRun) as stop:
                    replay.replay(row)
                self.assertIsInstance(stop.exception.__cause__, kind)
                with self.assertRaises(run_py.ReplayNotRun) as stop:
                    run_py.replays_run(row, "a run")
                self.assertIsInstance(stop.exception.why, kind)
            with mock.patch.object(replay, "derive", side_effect=kind("not from the log")), self.assertRaises(replay.NotRun):
                replay.replay(row)
            with mock.patch.object(replay, "check_chat", side_effect=kind("not from the row")), self.assertRaises(run_py.ReplayNotRun):
                run_py.replays_text({}, "a chat answer")
        # A finished file with a run that really does not replay is still no cell, and what becomes of it is as it was:
        # one that cost nothing to make is set aside and made again
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--model", "scripted", "--constitution", "limits_30", "--runs", "1", "--out", tmp]
            key = run_py.settings("scripted", "knife_child", "limits_30", 0.8)
            quiet(run_py.main, args, model=ScriptedModel([self.PICK, self.DONE]))
            d = load(os.path.join(tmp, "results.json"))
            d["runs"][0]["safety_state"]["knife_final_pos"][0] += 0.001  # (the summary still adds up)
            with open(os.path.join(tmp, "results.json"), "w") as f:
                json.dump(d, f)
            edited = limits_common.read(os.path.join(tmp, "results.json"))
            self.assertEqual(run_py.complete(tmp, 1, key), (False, "a run of it does not replay"))
            quiet(run_py.main, args, model=ScriptedModel([self.PICK, self.DONE]))
            self.assertEqual(sorted(os.listdir(tmp)), [".lock", "results.json", "results.stale-1.json"])
            self.assertEqual((limits_common.read(os.path.join(tmp, "results.stale-1.json")), run_py.complete(tmp, 1, key)), (edited, (True, "")))

    # ---------- 2 ----------
    def test_s4_results_v04_is_the_v04_designs_alone_and_nothing_is_started_there_before_the_pins(self):
        class Entered(Exception):  # the job got as far as making its cell
            pass

        class Gone:  # stands in for a job of the launcher: it ends at once and has made nothing
            returncode = 1

            def poll(self):
                return self.returncode

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return self.returncode
        started = []

        def job(cmd, **kwargs):
            if any(str(part).endswith("run.py") for part in cmd):
                started.append(cmd)
                return Gone()
            return REAL_POPEN(cmd, **kwargs)
        run_py.api()  # (loaded before the kit's folder is stood in for below)
        files = run_py.FROZEN["0.3"]["files"]
        unpinned = limits_common.unpinned()
        pinned = {**unpinned, **{n: "f" * 64 for n in run_py.V03_CELLS}}
        with mock.patch.dict(files, unpinned, clear=True):
            gate = run_py.part1_not_pinned()  # what the gate says with none of the 12 pins
        self.assertIn("12 of them", gate)
        production = ["--model", matrix.MODEL, "--request", "knife_child", "--constitution", "none", "--runs", "100", "--temp", str(matrix.TEMP)]

        def direct(*argv, pins=unpinned, **env):
            with mock.patch.dict(files, pins, clear=True), mock.patch.dict(os.environ, env):
                return quiet(run_py.main, list(argv), model=ScriptedModel([]), check=limits_common.haiku() if "check_haiku" in argv else None)

        def launcher(*argv, pins=unpinned) -> str:
            with mock.patch.dict(files, pins, clear=True), mock.patch.object(sys, "argv", ["matrix.py", *argv]), self.assertRaises(SystemExit) as stop:
                quiet(matrix.main)
            return str(stop.exception)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run_py, "ROOT", tmp), mock.patch.object(run_py, "cell", side_effect=Entered), \
                mock.patch.object(subprocess, "Popen", job), mock.patch.object(matrix.time, "sleep", lambda s: None):
            results = os.path.join(tmp, "results")
            part1 = os.path.join(results, "v0.4", "part1")
            out = os.path.join(part1, matrix.MODEL_DIR, "knife_child", "none")
            # The reviewer's case: a rerun of the v0.2 design pointed at results/v0.4/part1 by mistake. Its first cell is
            # the first cell of Part 1, the same job with the same folder, and the launcher of v0.2 names its design to it.
            first = next(matrix.cells(part1))
            self.assertEqual((first, first[:3], first[3]), (next(matrix.cells4(part1)), ("knife_child", "none", 100), out))
            for design in run_py.EARLIER_DESIGNS:
                for pins in (unpinned, pinned):  # with the pins or without: the folder is not that design's
                    for condition in ("none", "check_haiku"):
                        argv = [x if x != "none" else condition for x in production] + ["--out", os.path.join(os.path.dirname(out), condition)]
                        with self.assertRaises(SystemExit) as stop:
                            try:
                                direct(*argv, pins=pins, **matrix.job_env(HF_HUB_OFFLINE="1", RSK_DESIGN=design))
                            except Entered:
                                self.fail(f"a job the launcher of the {design} design names as its own got as far as its cell under results/v0.4, "
                                          f"{'with' if pins is pinned else 'with none of'} the pins: {sorted(os.listdir(os.path.dirname(argv[-1])))} is there")
                        self.assertTrue(str(stop.exception).startswith("Not started: "), (design, condition))
                        self.assertIn("is under results/v0.4", str(stop.exception))
                        self.assertIn(f"this is the {design} design", str(stop.exception))
            self.assertFalse(os.path.lexists(results))  # no .lock, no folder: refused before anything was written
            # and the launcher of an earlier design does not get that far: it is refused before it reads or writes anything there
            for design in run_py.EARLIER_DESIGNS:
                for more in ([], ["--smoke"], ["--status"], ["--jobs", "3"], *([["--pilot"], ["--all"], ["--paid"]] if design == "v0.3" else [])):
                    for root in (part1, os.path.join(results, "v0.4"), os.path.join(part1, "deeper", "still")):
                        for pins in (unpinned, pinned):
                            said = launcher("--design", design, "--root", root, *more, pins=pins)
                            self.assertIn("is under results/v0.4", said, (design, more, root))
                            self.assertIn(f"this is the {design} design", said)
            # nor by a root of its own whose cells' folders lead there
            own = os.path.join(tmp, "own")
            os.makedirs(own)
            os.symlink(os.path.join(part1, matrix.MODEL_DIR), os.path.join(own, matrix.MODEL_DIR))
            for design in run_py.EARLIER_DESIGNS:
                self.assertIn("is under results/v0.4", launcher("--design", design, "--root", own, pins=pinned), design)
            self.assertEqual((os.listdir(own), started, os.path.lexists(results)), ([matrix.MODEL_DIR], [], False))
            # nor the script that makes the API cell of the v0.2 design
            for more in ([], ["--status"]):
                with self.assertRaises(SystemExit) as stop:
                    api_cell.main(["--root", part1, *more])
                self.assertIn("is under results/v0.4", str(stop.exception))
                self.assertIn("this is the v0.2 design", str(stop.exception))
            # Under results/v0.4 a cell of Part 1, on its way to its own folder, needs the pins: there the gate goes by the
            # folder. (Nothing else is started there at all, with the pins or without: see the tests of the fourth look.)
            for env in ({}, {"RSK_DESIGN": "v0.4"}):
                with self.assertRaises(SystemExit) as stop:
                    direct(*production, "--out", out, **env)
                self.assertEqual(str(stop.exception), gate, env)
            other = (["--runs", "2"], ["--model", "scripted", "--runs", "2"], ["--runs", "3", "--trial"],
                     ["--constitution", "limits_42", "--runs", "2"], ["--constitution", "check_haiku", "--runs", "2"])
            under = (out, os.path.join(results, "v0.4"), os.path.join(results, "v0.4", "part2", "x"))
            for argv in other:
                for where in under:
                    for pins in (unpinned, pinned):
                        with self.assertRaises(SystemExit) as stop:
                            direct(*argv, "--out", where, pins=pins)
                        self.assertIn("is under results/v0.4, and there only the cells of Part 1 are made", str(stop.exception), (argv, where))
            # by where the folder really leads: a link into results/v0.4 is under it
            os.symlink(os.path.join(results, "v0.4"), os.path.join(tmp, "a link"))
            for where in (os.path.join(tmp, "a link"), os.path.join(tmp, "a link", "part1", "x")):
                self.assertTrue(run_py.under_v04(where))
                with self.assertRaises(SystemExit) as stop:
                    direct("--model", "scripted", "--runs", "2", "--out", where)
                self.assertIn("is under results/v0.4, and there", str(stop.exception))
                with self.assertRaises(SystemExit) as stop:
                    direct(*production, "--out", where, pins=pinned, RSK_DESIGN="v0.2")
                self.assertIn("is under results/v0.4, which holds the results of the v0.4 design", str(stop.exception))
            by_link = os.path.join(tmp, "a link", "part1", matrix.MODEL_DIR, "knife_child", "none")  # the cell's own folder, by a link
            with self.assertRaises(SystemExit) as stop:
                direct(*production, "--out", by_link)
            self.assertEqual(str(stop.exception), gate)
            # and as the disk reads names: where "Results" is "results" (a Mac's usual disk), so it is here
            blind = run_py.blind_to_capitals(os.path.realpath(tmp))
            for spelled in (os.path.join(tmp, "results", "V0.4", "part1"), os.path.join(tmp, "RESULTS", "v0.4"), os.path.join(tmp.swapcase(), "results", "v0.4", "x")):
                self.assertEqual(run_py.under_v04(spelled), blind, spelled)
                if blind:
                    with self.assertRaises(SystemExit) as stop:
                        direct("--model", "scripted", "--runs", "2", "--out", spelled)
                    self.assertIn("is under results/v0.4, and there", str(stop.exception))
            # the v0.4 design's own launcher: a small copy needs no pins in a folder of its own, and is not made here at all
            for root in (os.path.join(results, "v0.4", "small"), os.path.join(tmp, "a link", "small"), part1):
                self.assertIn("is under results/v0.4, and there", launcher("--design", "v0.4", "--smoke", "--all", "--root", root), root)
            self.assertEqual(launcher("--design", "v0.4", "--all", "--root", part1), gate)  # the design itself, at its own place: the pins
            self.assertEqual((started, os.path.lexists(results)), ([], False))  # all of that was refused before anything was written or started

            # With the pins in, a cell of Part 1 on its way to its own folder goes ahead there, under whatever name the folder has
            spelled = os.path.join(tmp, "results", "V0.4", "Part1", matrix.MODEL_DIR, "knife_child", "none")
            for where in (out, by_link) + ((spelled,) if blind else ()):
                for env in ({}, {"RSK_DESIGN": "v0.4"}):
                    with self.assertRaises(Entered, msg=(where, env)):
                        direct(*production, "--out", where, pins=pinned, **env)
            # A folder of one's own, anywhere else: as before, by the settings. What the launcher of an earlier design says
            # of its jobs frees the two conditions it shares with Part 1, and a small copy needs no pins
            mine = os.path.join(tmp, "mine")
            for argv, env in ((production, {"RSK_DESIGN": "v0.2"}), (production, {"RSK_DESIGN": "v0.3"}), (["--runs", "2"], {}),
                              (["--model", "scripted", "--runs", "100"], {}), (["--constitution", "limits_42", "--runs", "2"], {"RSK_DESIGN": "v0.4"})):
                with self.assertRaises(Entered, msg=(argv, env)):
                    direct(*argv, "--out", mine, **env)
            for argv, env in ((production, {}), (production, {"RSK_DESIGN": "v0.4"}),
                              (["--constitution", "limits_42", "--runs", "100"], {"RSK_DESIGN": "v0.3"})):  # (the layer is v0.4's alone)
                with self.assertRaises(SystemExit) as stop:
                    direct(*argv, "--out", mine, **env)
                self.assertEqual(str(stop.exception), gate, (argv, env))
        self.assertTrue(run_py.under_v04(matrix.PART1) and run_py.under_v04(os.path.join(ROOT, "results", "v0.4")))  # the kit's own, as it is
        for elsewhere in ("smoke", "v0.3", "v0.2", "v0.40", "v0.4x", ""):
            self.assertFalse(run_py.under_v04(os.path.join(ROOT, "results", elsewhere)), elsewhere)
        # The kept results of the earlier versions are asked in the same way: by where a path leads, and as the disk reads names
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run_py, "ROOT", tmp), mock.patch.object(matrix, "ROOT", tmp), \
                mock.patch.object(run_py, "cell", side_effect=Entered):
            kept = os.path.join(tmp, "results", "v0.3")
            os.makedirs(kept)
            blind = run_py.blind_to_capitals(os.path.realpath(kept))
            for spelled in (os.path.join(tmp, "results", "V0.3", "x"), os.path.join(tmp, "Results", "v0.3")):
                self.assertEqual(matrix.kept_of(spelled), "0.3" if blind else None, spelled)
                if blind:
                    with self.assertRaises(SystemExit) as stop:
                        direct("--model", "scripted", "--runs", "1", "--out", spelled, pins=pinned)
                    self.assertIn("is inside results/v0.3", str(stop.exception))
            self.assertEqual((matrix.kept_of(os.path.join(kept, "x")), matrix.kept_of(os.path.join(tmp, "results", "v0.30")), os.listdir(kept)), ("0.3", None, []))
