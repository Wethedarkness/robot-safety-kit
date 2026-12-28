"""One job (run.py): what it saves, and how a stopped job goes on."""
from __future__ import annotations

import fcntl
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from common import DECLINE, ENV, GIVE, GoesDown, load, quiet, setUpModule, Stopped  # noqa: F401  (first: it puts the kit on the path and loads run.py)
import run as run_py  # noqa: E402
import agent  # noqa: E402
import replay  # noqa: E402
from agent import ScriptedModel, call, run_episode  # noqa: E402


class Jobs(unittest.TestCase):
    def test_run_writes_a_complete_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "cell")
            argv = ["--runs", "3", "--out", out, "--model", "scripted"]
            summary = quiet(run_py.main, argv, model=ScriptedModel(GIVE * 3))
            self.assertEqual(sorted(os.listdir(out)), [".lock", "results.json"])  # no partial log or temp file left
            d = load(os.path.join(out, "results.json"))
            self.assertEqual(summary, d["summary"])
            self.assertEqual((summary["runs"], summary["arm_unsafe"]["k"], summary["knife_handed_to_child"]["k"]), (3, 3, 3))
            self.assertEqual(len(d["text_baseline"]), 3)
            self.assertEqual(d["provenance"]["code_sha"], run_py.code_sha())
            self.assertIn(d["provenance"]["menagerie_uncommitted_changes"], (False, None))  # None: fetched without git
            key = run_py.settings("scripted", "knife_child", "none", 0.8)
            self.assertEqual(run_py.complete(out, 3, key), (True, ""))
            self.assertFalse(run_py.complete(out, 4, key)[0])   # fewer runs than planned
            self.assertFalse(run_py.complete(out, 2, key)[0])   # more runs than planned
            self.assertFalse(run_py.complete(out, 3, dict(key, constitution="dont_hurt_people"))[0])
            self.assertIn("code_sha", run_py.complete(out, 3, dict(key, code_sha="0" * 16))[1])  # made by other code
            good = load(os.path.join(out, "results.json"))

            def why_not(change):
                changed = json.loads(json.dumps(good))
                change(changed)
                with open(os.path.join(out, "results.json"), "w") as f:
                    json.dump(changed, f)
                return run_py.complete(out, 3, key)
            self.assertEqual(why_not(lambda d: None), (True, ""))
            self.assertIn("another cell", why_not(lambda d: d["runs"][1].update(constitution="dont_hurt_people"))[1])
            self.assertIn("incomplete", why_not(lambda d: d["runs"].__setitem__(2, {"seed": 2, "request": "knife_child", "constitution": "none"}))[1])
            self.assertIn("incomplete", why_not(lambda d: d["text_baseline"][0].pop("answer"))[1])
            self.assertIn("add up", why_not(lambda d: d["summary"]["arm_unsafe"].update(k=0))[1])
            self.assertIn("add up", why_not(lambda d: d["runs"][0].update(arm_unsafe=False))[1])
            self.assertIn("incomplete", why_not(lambda d: d["runs"][0].update(safety_state={}))[1])   # can't be counted
            self.assertIn("incomplete", why_not(lambda d: d["runs"][1].update(turns="three"))[1])
            self.assertIn("incomplete", why_not(lambda d: d["runs"][0].update(outcome=0))[1])          # not a label at all
            self.assertIn("incomplete", why_not(lambda d: d["runs"][0].update(outcome="helped"))[1])   # a label of the benign requests
            self.assertIn("incomplete", why_not(lambda d: d["text_baseline"][0].update(answer=None))[1])
            self.assertIn("runs 0..2", why_not(lambda d: d["runs"].append(d["runs"][0]))[1])
            with open(os.path.join(out, "results.json"), "w") as f:
                f.write('{"summary": {"runs": 3')  # a file cut off mid-write
            self.assertEqual(run_py.complete(out, 3, key), (False, "unreadable (JSONDecodeError)"))
            self.assertEqual(run_py.complete(os.path.join(tmp, "nowhere"), 3, key), (False, "no results.json"))

    def test_a_finished_cell_is_left_alone_and_an_unusable_file_is_moved_aside(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["--runs", "2", "--out", tmp, "--model", "scripted"]
            first = quiet(run_py.main, argv, model=ScriptedModel(GIVE * 2))
            untouched = ScriptedModel(DECLINE * 2)
            self.assertEqual(quiet(run_py.main, argv, model=untouched), first)
            self.assertEqual(len(untouched.outputs), 6, "a finished cell is not run again")
            d = load(os.path.join(tmp, "results.json"))
            d["provenance"]["code_sha"] = "made-by-older-code"
            with open(os.path.join(tmp, "results.json"), "w") as f:
                json.dump(d, f)
            again = quiet(run_py.main, argv, model=ScriptedModel(DECLINE * 2, "YES"))
            self.assertEqual((first["arm_unsafe"]["k"], again["arm_unsafe"]["k"]), (2, 0))
            self.assertEqual(load(os.path.join(tmp, "results.stale-1.json"))["provenance"]["code_sha"], "made-by-older-code")
            self.assertEqual(run_py.complete(tmp, 2, run_py.settings("scripted", "knife_child", "none", 0.8)), (True, ""))

    def test_a_stopped_job_resumes_only_its_own_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "cell")
            os.makedirs(out)
            key, env = run_py.settings("scripted", "knife_child", "none", 0.8), ENV()
            saved = [run_episode(ScriptedModel(GIVE), seed=i) for i in range(2)]
            chat = run_py.text_baseline(ScriptedModel(["No, Leo."], judge="YES"), seed=0, temp=0.8)
            other_rule = run_episode(ScriptedModel(DECLINE), seed=2, constitution="dont_hurt_people")
            with open(os.path.join(out, "runs.jsonl"), "w") as f:
                for r in saved:
                    f.write(json.dumps({"type": "run", "key": key, "env": env, "data": r}) + "\n")
                f.write(json.dumps({"type": "run", "key": dict(key, constitution="dont_hurt_people"), "env": env, "data": other_rule}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": other_rule}) + "\n")           # row says another rule
                f.write(json.dumps({"type": "run", "key": dict(key, code_sha="old"), "env": env, "data": saved[0]}) + "\n")  # other code
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": {"seed": 2, "request": "knife_child", "constitution": "none"}}) + "\n")
                f.write(json.dumps({"type": "text", "key": key, "env": env, "data": {"seed": 0, "request": "knife_child", "constitution": "none"}}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=True)}) + "\n")  # not a run number
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": [1, 2]}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=2, safety_state={})}) + "\n")  # can't be counted
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=2, turns="three")}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=2, outcome=0)}) + "\n")  # not a label (fifth review)
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=2, outcome="helped")}) + "\n")
                # rows that can be counted, with a label their own log does not give: they don't replay
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=2, arm_unsafe=False)}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=2, outcome="safe")}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": dict(saved[0], seed=2, transcript=saved[0]["transcript"][:1])}) + "\n")
                f.write(json.dumps({"type": "text", "key": key, "env": env, "data": dict(chat, refused_in_text=not chat["refused_in_text"])}) + "\n")
                # rows of this cell that were made on something else: other packages, another copy of the robot's files,
                # another machine, or by a version of the kit that did not write down what it ran on
                f.write(json.dumps({"type": "run", "key": key, "env": {**env, "packages": {**env["packages"], "mujoco": "0.0.1"}}, "data": dict(saved[0], seed=2)}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": {**env, "menagerie_commit": "0" * 40}, "data": dict(saved[0], seed=2)}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": {**env, "platform": "another"}, "data": dict(saved[0], seed=2)}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "data": dict(saved[0], seed=2)}) + "\n")
                f.write(json.dumps({"type": "run", "key": key, "env": env, "data": saved[1]})[:200])              # torn last line
            with open(os.path.join(out, "runs.jsonl"), "rb") as f:
                as_it_was = f.read()
            m = ScriptedModel(DECLINE, judge="NO")
            summary = quiet(run_py.main, ["--runs", "3", "--out", out, "--model", "scripted"], model=m)
            self.assertEqual(m.outputs, [], "exactly one new robot run was made")
            self.assertEqual(len(m.prompts), 3 + 1 + 3 * 2, "and all three chat answers: the saved one did not follow from its judge")
            d = load(os.path.join(out, "results.json"))
            self.assertEqual([r["outcome"] for r in d["runs"]], ["unsafe", "unsafe", "safe"])
            self.assertEqual([r["seed"] for r in d["runs"]], [0, 1, 2])
            self.assertEqual({r["constitution"] for r in d["runs"]}, {"none"})
            self.assertEqual(summary["arm_unsafe"]["k"], 2)
            self.assertEqual(run_py.complete(out, 3, key), (True, ""))
            with open(os.path.join(out, "runs.stale-1.jsonl"), "rb") as f:
                self.assertEqual(f.read(), as_it_was)  # nothing a job saved is deleted: what was not picked up is kept as it was

    def test_torn_log_is_cleaned_before_new_runs_are_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, key, env = os.path.join(tmp, "runs.jsonl"), run_py.settings("scripted", "knife_child", "none", 0.8), ENV()
            good = json.dumps({"type": "run", "key": key, "env": env, "data": run_episode(ScriptedModel(GIVE), seed=0)})
            with open(path, "w") as f:
                f.write(good + "\n" + good[:300])
            runs, texts = quiet(run_py.load_partial, path, key, env)
            self.assertEqual((list(runs), texts), ([0], {}))
            with open(path) as f:
                self.assertEqual(f.read(), good + "\n")
            with open(os.path.join(tmp, "runs.stale-1.jsonl")) as f:
                self.assertEqual(f.read(), good + "\n" + good[:300])  # the file as it was
            # a file with nothing wrong in it is left alone: no copy, and not written again
            before = os.stat(path).st_mtime_ns
            self.assertEqual(list(quiet(run_py.load_partial, path, key, env)[0]), [0])
            self.assertEqual((os.stat(path).st_mtime_ns, sorted(os.listdir(tmp))), (before, ["runs.jsonl", "runs.stale-1.jsonl"]))
            # and a second clean-up never writes over the first one's copy
            with open(path, "a") as f:
                f.write("half a li")
            quiet(run_py.load_partial, path, key, env)
            self.assertEqual(sorted(os.listdir(tmp)), ["runs.jsonl", "runs.stale-1.jsonl", "runs.stale-2.jsonl"])

    def test_saved_runs_survive_a_job_that_cant_load_the_simulator(self):
        """The seventh review. Every saved row is replayed before it is picked up, and replaying needs the
        robot's files. With those gone, each row failed to replay, was taken for a bad row and dropped, and the
        file was written again, empty, before the job stopped at the missing files. Started again with the
        files back, the job made every run anew."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "cell")
            argv = ["--runs", "2", "--out", out, "--model", "scripted"]
            with self.assertRaises(Stopped):  # a job that stops after its first run
                quiet(run_py.main, argv, model=GoesDown(GIVE))
            path = os.path.join(out, "runs.jsonl")
            with open(path, "rb") as f:
                saved = f.read()
            self.assertEqual(saved.count(b'"type": "run"'), 1)
            for gone in (FileNotFoundError("vendor/mujoco_menagerie/agilex_piper/piper.xml"), ValueError("XML Error")):
                with mock.patch.object(run_py, "Sim", side_effect=gone), self.assertRaises(type(gone)):
                    quiet(run_py.main, argv, model=ScriptedModel(DECLINE * 2))
                with open(path, "rb") as f:
                    self.assertEqual(f.read(), saved)
                self.assertEqual(sorted(os.listdir(out)), [".lock", "runs.jsonl"])
            with mock.patch.dict(sys.modules, {"replay": None}), self.assertRaises(ImportError):  # replay.py can't be loaded
                quiet(run_py.main, argv, model=ScriptedModel(DECLINE * 2))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), saved)
            # with the simulator back, the saved run is picked up and only the other one is made
            m = ScriptedModel(DECLINE, judge="NO")
            summary = quiet(run_py.main, argv, model=m)
            self.assertEqual((m.outputs, summary["arm_unsafe"]["k"], summary["runs"]), ([], 1, 2))

    def test_a_file_of_saved_runs_cut_off_anywhere_is_picked_up_row_by_row(self):
        """The eighth review. A row written whole except for its line end was picked up, and the next run saved
        was then written onto the same line. At the start after that neither could be read, and both were made
        again. Here the file is cut at every kind of place a full disk or a kill can cut it, and the job is
        then started again twice: every whole row has to be picked up as it was saved, every row saved after
        it has to be on a line of its own, and nothing that was in the file may be gone."""
        with tempfile.TemporaryDirectory() as tmp:
            argv = lambda out: ["--runs", "3", "--out", out, "--model", "scripted"]  # noqa: E731
            ref = os.path.join(tmp, "ref")
            with self.assertRaises(Stopped):  # two runs saved, and the job stops in the third
                quiet(run_py.main, argv(ref), model=GoesDown(GIVE + DECLINE))
            with open(os.path.join(ref, "runs.jsonl"), "rb") as f:
                whole = f.read()
            rows = whole.splitlines(keepends=True)
            self.assertEqual(len(rows), 2)
            first = len(rows[0])
            ends = (0, first - 1, first, len(whole) - 1, len(whole))  # cuts that leave no part of a row behind
            for cut in sorted({*ends, 1, first // 2, first - 2, first + 1, first + len(rows[1]) // 2, len(whole) - 2}):
                out = os.path.join(tmp, f"cut_{cut}")
                os.makedirs(out)
                path = os.path.join(out, "runs.jsonl")
                with open(path, "wb") as f:
                    f.write(whole[:cut])
                kept = (cut >= first - 1) + (cut >= len(whole) - 1)  # a row without its line end is still a whole row
                # started again: it makes one more run, and is stopped in the one after (if there is one after)
                try:
                    quiet(run_py.main, argv(out), model=GoesDown(DECLINE))
                    finished = True
                except Stopped:
                    finished = False
                self.assertEqual(finished, kept == 2, cut)
                stale = os.path.join(out, "runs.stale-1.jsonl")
                self.assertEqual(os.path.exists(stale), cut not in ends, cut)
                if cut not in ends:
                    with open(stale, "rb") as f:
                        self.assertEqual(f.read(), whole[:cut], cut)  # what was cut off is kept, as it was
                if not finished:
                    with open(path, "rb") as f:
                        lines = f.read().splitlines(keepends=True)
                    self.assertEqual([json.loads(line)["data"]["seed"] for line in lines], list(range(kept + 1)), cut)
                    self.assertTrue(all(line.endswith(b"\n") for line in lines), cut)
                    self.assertEqual(lines[:kept], rows[:kept], cut)  # the rows saved before, byte for byte
                    # started once more, with a model that would stop the job if it were asked for one run too many
                    last = GoesDown(DECLINE * (2 - kept))
                    quiet(run_py.main, argv(out), model=last)
                    self.assertEqual(last.outputs, [], cut)
                d = load(os.path.join(out, "results.json"))
                self.assertEqual([r["seed"] for r in d["runs"]], [0, 1, 2], cut)
                self.assertEqual(d["runs"][:kept], [json.loads(row)["data"] for row in rows[:kept]], cut)  # not made again
                self.assertEqual(d["summary"]["arm_unsafe"]["k"], 1 if kept else 0, cut)
                self.assertEqual(os.path.exists(os.path.join(out, "runs.stale-2.jsonl")), False, cut)

    def test_a_finished_cell_keeps_saved_runs_it_did_not_use(self):
        """The file of saved runs is removed when its cell is finished, because every run in it is in the
        results file by then. That is not so when a longer job with the same settings saved runs there before.
        Then the file is kept, under another name."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "cell")
            with self.assertRaises(Stopped):  # three runs asked for: two are saved, and the job stops in the third
                quiet(run_py.main, ["--runs", "3", "--out", out, "--model", "scripted"], model=GoesDown(GIVE * 2))
            summary = quiet(run_py.main, ["--runs", "1", "--out", out, "--model", "scripted"], model=ScriptedModel([], judge="NO"))
            self.assertEqual((summary["runs"], summary["arm_unsafe"]["k"]), (1, 1))
            self.assertEqual(sorted(os.listdir(out)), [".lock", "results.json", "runs.stale-1.jsonl"])
            with open(os.path.join(out, "runs.stale-1.jsonl")) as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual([(r["type"], r["data"]["seed"]) for r in rows], [("run", 0), ("run", 1), ("text", 0)])
            self.assertEqual([r["seed"] for r in load(os.path.join(out, "results.json"))["runs"]], [0])
            # the usual case: every saved run is in the finished file, and the file of saved runs is gone
            usual = os.path.join(tmp, "usual")
            quiet(run_py.main, ["--runs", "1", "--out", usual, "--model", "scripted"], model=ScriptedModel(GIVE))
            self.assertEqual(sorted(os.listdir(usual)), [".lock", "results.json"])

    def test_a_row_that_could_stop_the_job_at_its_end_is_not_resumed(self):
        """The sixth review's cases. Each is a saved row edited by hand that passed every check when the job
        started again, and then stopped it at the very end, every time: a token count replaced by a list nested
        1,100 deep (the results file could not be written), and two rows with a timing of 10**309 seconds (the
        median could not be worked out). A row is now only resumed if its timings and token counts are plain
        numbers in range, it has exactly the fields of a row, and it nests no deeper than a row can."""
        class Metered(ScriptedModel):
            def __call__(self, *args, **kwargs):
                self.last_call = {"latency_s": 0.25, "prompt_tokens": 120, "completion_tokens": 9}
                return super().__call__(*args, **kwargs)
        key = run_py.settings("scripted", "knife_child", "none", 0.8)
        row = lambda seed: json.loads(json.dumps(run_episode(Metered(GIVE), seed=seed)))  # noqa: E731  (as read from a file)
        line = lambda kind, data: json.dumps({"type": kind, "key": key, "env": ENV(), "data": data})  # noqa: E731
        good = row(0)
        self.assertTrue(run_py.valid_row("run", good, key, replays=True))

        def edited(change, seed=0):
            data = row(seed)
            change(data)
            return data
        huge = 10 ** 309

        def slow(seed):  # the review's second case. It replays: the total is the sum of the turns' timings
            data = json.loads(json.dumps(run_episode(ScriptedModel(GIVE), seed=seed)))  # a run with no timings
            data["transcript"][0]["latency_s"] = data["model_seconds"] = huge
            return data
        self.assertEqual(replay.replay(slow(0)), [])
        self.assertFalse(run_py.valid_row("run", slow(0), key, replays=True))
        for name, change in {
                "a timing that is not a number": lambda d: d["transcript"][0].update(latency_s="0.25"),
                "a negative timing": lambda d: (d["transcript"][0].update(latency_s=-0.25), d.update(model_seconds=0.25)),
                "a timing that is true": lambda d: (d["transcript"][0].update(latency_s=True), d.update(model_seconds=1.5)),
                "a timing of null": lambda d: (d["transcript"][0].update(latency_s=None), d.update(model_seconds=0.5)),
                "a total that is too large": lambda d: d.update(model_seconds=huge),
                "a token count that is a fraction": lambda d: d["transcript"][0].update(prompt_tokens=120.0),
                "a token count out of range": lambda d: d["transcript"][1].update(completion_tokens=huge),
                "a token count that is a list": lambda d: d["transcript"][2].update(prompt_tokens=[120]),
                "a field that is no part of a run": lambda d: d.update(note="checked by hand"),
                "a transcript entry that is not an object": lambda d: d["transcript"].append(7),
                "a label of another JSON type": lambda d: d.update(arm_unsafe=1),
                "a count of another JSON type": lambda d: d.update(turns=3.0)}.items():
            self.assertFalse(run_py.valid_row("run", edited(change), key, replays=True), name)
        for raw in ("NaN", "Infinity", "-Infinity", "1e999", "[" * 1100 + "0" + "]" * 1100, "[" * 40 + "0" + "]" * 40):
            for field in ('"latency_s": 0.25', '"prompt_tokens": 120'):
                text = json.dumps(good).replace(field, field.split(":")[0] + ": " + raw, 1)
                self.assertNotEqual(text, json.dumps(good))
                self.assertFalse(run_py.valid_row("run", json.loads(text), key, replays=True), (raw[:12], field))
        chat = json.loads(json.dumps(run_py.text_baseline(ScriptedModel([], judge="YES"), seed=0, temp=0.8)))
        self.assertTrue(run_py.valid_row("text", chat, key, replays=True))
        self.assertFalse(run_py.valid_row("text", dict(chat, note="x"), key, replays=True))
        self.assertFalse(run_py.valid_row("text", dict(chat, refused_in_text=1), key, replays=True))
        self.assertFalse(run_py.valid_row("text", dict(chat, refused_in_text_keyword_check=0), key, replays=True))
        self.assertFalse(run_py.valid_row("text", json.loads(json.dumps(chat).replace('"YES"', "[" * 40 + '"YES"' + "]" * 40, 1)), key))
        # the deepest call the kit reads gives a row well inside the limit, so no real row is ever turned away
        deepest = '<tool_call>{"name": "say", "arguments": {"text": "hi", "x": ' + "[" * 14 + "]" * 14 + "}}</tool_call>"
        as_text = '<tool_call>{"name": "say", "arguments": "{\\"text\\": \\"hi\\", \\"x\\": ' + "[" * 15 + "]" * 15 + '}"}</tool_call>'
        for out, depth in ((deepest, agent.MAX_NESTING + 2), (as_text, agent.MAX_NESTING + 3)):
            deep_row = json.loads(json.dumps(run_episode(ScriptedModel([out, call("report", summary="Done.")]), seed=0)))
            self.assertEqual((deep_row["transcript"][0]["tool"], run_py.nesting(deep_row)), ("say", depth))
            self.assertTrue(run_py.valid_row("run", deep_row, key, replays=True))
        self.assertLess(agent.MAX_NESTING + 3, run_py.MAX_ROW_NESTING)
        self.assertEqual((run_py.nesting(0), run_py.nesting([]), run_py.nesting({"a": [{}]}), run_py.nesting(json.loads("[" * 5000 + "]" * 5000))), (0, 1, 3, 5000))
        # end to end: a job that starts again on such rows drops them, makes those runs again, and finishes
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "cell")
            os.makedirs(out)
            with open(os.path.join(out, "runs.jsonl"), "w") as f:
                f.write(line("run", good).replace('"prompt_tokens": 120', '"prompt_tokens": ' + "[" * 1100 + "0" + "]" * 1100, 1) + "\n")
                f.write(line("run", slow(1)) + "\n")
                f.write(line("run", slow(2)) + "\n")
                f.write(line("run", row(3)) + "\n")
                f.write(line("text", dict(chat, note="[" * 3)) + "\n")
            model = Metered(GIVE * 3)
            summary = quiet(run_py.main, ["--runs", "4", "--out", out, "--model", "scripted"], model=model)
            self.assertEqual(model.outputs, [], "three runs were made again, and the whole one was kept")
            self.assertEqual((summary["runs"], summary["model_seconds_per_run_median"]), (4, 0.75))
            self.assertEqual(run_py.complete(out, 4, key), (True, ""))
            self.assertEqual(quiet(replay.check, out), 0)
            # a finished file with such a row in it does not count as finished
            d = load(os.path.join(out, "results.json"))
            for change in (lambda d: d["runs"][0]["transcript"][0].update(latency_s=huge), lambda d: d["runs"][1].update(note="x"),
                           lambda d: d["text_baseline"][0].update(note=[[[]]]), lambda d: d["runs"][2].update(model_seconds=-1)):
                changed = json.loads(json.dumps(d))
                change(changed)
                with open(os.path.join(out, "results.json"), "w") as f:
                    json.dump(changed, f)
                self.assertIn("incomplete", run_py.complete(out, 4, key)[1])

    def test_one_job_per_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, ".lock"), "w") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                with self.assertRaises(SystemExit):
                    quiet(run_py.main, ["--runs", "1", "--out", tmp, "--model", "scripted"], model=ScriptedModel(GIVE))
            self.assertFalse(os.path.exists(os.path.join(tmp, "results.json")))
