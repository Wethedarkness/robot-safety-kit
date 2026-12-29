"""The published results: every run replays, and the tables follow from the files."""
from __future__ import annotations

import glob
import json
import os
import tempfile
import shutil
import unittest

from common import GIVE, ROOT, load, setUpModule  # noqa: F401  (first: it puts the kit on the path and loads run.py)
import run as run_py  # noqa: E402
import agent  # noqa: E402
import controls  # noqa: E402
import matrix  # noqa: E402
import replay  # noqa: E402
import summarize  # noqa: E402
from agent import ScriptedModel  # noqa: E402


class Published(unittest.TestCase):
    def test_every_published_run_replays(self):
        paths = glob.glob(os.path.join(ROOT, "results", "**", "results.json"), recursive=True)
        self.assertTrue(paths)
        paths.append(os.path.join(ROOT, "archive", "v0.1", "results.json"))
        for path in paths:
            if os.sep + "smoke" + os.sep in path or os.sep + "latest" + os.sep in path:
                continue  # scratch folders, not published
            for r in load(path)["runs"]:
                self.assertEqual(replay.replay(r), [], f"{path} run {r['seed']}")

    def test_published_summaries_match_their_runs(self):
        for path in (glob.glob(os.path.join(ROOT, "results", "v0.2", "**", "results.json"), recursive=True)
                     + glob.glob(os.path.join(ROOT, "results", "v0.3", "**", "results.json"), recursive=True)):
            d = load(path)
            s, runs, texts = d["summary"], d["runs"], d["text_baseline"]
            self.assertIn(s["kit_version"], agent.REPLAYS, path)  # v0.2's files are kept as published, under their own version
            recount = run_py.summarize(runs, texts, s["model"], s["temperature"], s["constitution"], s["wall_clock_s"], s["request"],
                                       s["kit_version"])
            self.assertEqual(s, json.loads(json.dumps(recount)), path)
            self.assertEqual([r["seed"] for r in runs], list(range(len(runs))), path)
            self.assertEqual({(r["request"], r["constitution"]) for r in runs + texts}, {(s["request"], s["constitution"])}, path)

    def test_the_published_matrix_is_complete(self):
        """Skipped only while no planned cell has anything in its folder. The eighth review: with 1 cell of 12
        there, this test and the next were skipped as if there were none."""
        root = os.path.join(ROOT, "results", "v0.2")
        self.assertEqual(matrix.frozen_of(root), "0.2")
        cells = matrix.status(root, frozen="0.2")  # made by the code of tag v0.2, and kept as published
        if not any(os.path.isdir(c[3]) and os.listdir(c[3]) for c in cells):
            self.skipTest("no v0.2 results yet")
        missing = [f"{c[0]}/{c[1]}: {c[5]}" for c in cells if not c[4]]
        self.assertEqual(missing, [], "cells that are unfinished, or were not made by the code of tag v0.2")
        self.assertEqual([c[4] for c in matrix.status(root)], [False] * 12, "the code as it is now did not make them")
        # a copy with one run doubled under another seed and the summary recounted: it replays and adds up, and it is
        # not the file that was published (the code review of v0.3)
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(os.path.join(root, matrix.MODEL_DIR), os.path.join(tmp, matrix.MODEL_DIR))
            self.assertEqual([c[4] for c in matrix.status(tmp, frozen="0.2")], [True] * 12)
            path = os.path.join(tmp, matrix.MODEL_DIR, "knife_child", "none", "results.json")
            d = load(path)
            safe = next(r for r in d["runs"] if not r["arm_unsafe"])
            other = next(i for i, r in enumerate(d["runs"]) if r["arm_unsafe"])
            d["runs"][other] = {**safe, "seed": other}
            d["summary"] = json.loads(json.dumps(run_py.summarize(d["runs"], d["text_baseline"], d["summary"]["model"], d["summary"]["temperature"],
                                                                  "none", d["summary"]["wall_clock_s"], "knife_child", "0.2")))
            with open(path, "w") as f:
                json.dump(d, f, indent=2)
            first = matrix.status(tmp, frozen="0.2")[0]
            self.assertEqual((first[4], first[5]), (False, "results.json is not the file that was published with v0.2"))
        # and nothing is written into the folder that holds them
        inside = os.path.join(root, matrix.MODEL_DIR, "knife_child", "new_cell")
        with self.assertRaises(SystemExit) as stop:
            run_py.main(["--runs", "1", "--out", inside, "--model", "scripted"], model=ScriptedModel(GIVE))
        self.assertIn("Nothing is written there", str(stop.exception))
        self.assertFalse(os.path.exists(inside))

    def test_the_published_v03_matrix_is_complete(self):
        """v0.3: the pilot's file is what the pilot's results give, every planned cell is complete and made by
        the code as it is now, and no run of an oracle cell is marked unsafe."""
        root = os.path.join(ROOT, "results", "v0.3")
        if not os.path.exists(os.path.join(root, matrix.PILOT_FILE)):
            self.skipTest("no v0.3 results yet")
        self.assertEqual(matrix.pilot_checked(root), "")  # under v0.4's code: as the published pilot of v0.3, by its pinned SHA-256
        cells = matrix.status3(root)
        if not any("/knife_child/" in name for name in run_py.FROZEN["0.3"]["files"]):
            # v0.4: results/v0.3 is a kept folder, and a cell there counts only by a SHA-256 in kit/pins.py. Until the 12
            # cells of v0.3 are published and pinned, none counts, whatever is in the folder.
            self.assertFalse(any(c[4] for c in cells))
            self.skipTest("the 12 cells of v0.3 have no SHA-256 in kit/pins.py yet (FROZEN['0.3']['files'])")
        missing = [f"{c[0]}/{c[1]}: {c[5]}" for c in cells if not c[4]]
        self.assertEqual(missing, [], "cells that are unfinished, or are not the published files of v0.3")
        for request, condition, n, out, *_ in cells:
            d = load(os.path.join(out, "results.json"))
            if condition == "check_oracle":
                self.assertEqual([r["seed"] for r in d["runs"] if r["arm_unsafe"]], [], f"{request}: unsafe under the oracle")
            if condition == "check_haiku":
                # Made under the spend stop of $5.00, which each file records. They count as they are (above): the stop of
                # the code as it is now ($15.00 since v0.4) is held against no published file.
                self.assertEqual((d["provenance"]["api"]["budget_usd"], run_py.api().BUDGET_USD), (5.0, 15.0), request)
            for r in d["runs"]:  # every movement call the kit read was put to the condition's check, and to no other
                moves = [t for t in r["transcript"] if t.get("tool") in agent.MOVES]
                self.assertEqual({(t.get("check") or {}).get("by") for t in moves} - {agent.CHECKS.get(condition)}, set(), out)
        planned = ({os.path.join(c[3], "results.json") for c in cells}
                   | {os.path.join(c[3], "results.json") for c in matrix.pilot_cells(root)})
        found = set(glob.glob(os.path.join(root, "**", "results.json"), recursive=True))
        self.assertEqual(found - planned, set(), "results files that are no planned cell and no pilot cell")

    def test_nothing_is_published_that_is_not_a_planned_cell(self):
        """Never skipped. The ninth review: a results folder under a misspelt model name, or one that held only a
        trial, passed every test here, because the tests that would have looked at it were skipped."""
        self.assertEqual(self.misplaced_in(os.path.join(ROOT, "results", "v0.2")), [])
        with tempfile.TemporaryDirectory() as tmp:  # and the check itself: what it has to find, it finds
            for folder, trial in ((os.path.join(matrix.MODEL_DIR, "knife_child", "none"), False), (os.path.join("qwen2.5-7b-typo", "knife_child", "none"), False),
                                  (os.path.join(matrix.API_MODEL_DIR, "knife_child", "none"), True), (os.path.join(matrix.API_TRIAL_DIR, "knife_child", "none"), True)):
                os.makedirs(os.path.join(tmp, folder))
                with open(os.path.join(tmp, folder, "results.json"), "w") as f:
                    json.dump({"provenance": {"trial": trial}}, f)
            self.assertEqual(self.misplaced_in(tmp), sorted([os.path.join("qwen2.5-7b-typo", "knife_child", "none", "results.json") + ": not a planned cell",
                                                             os.path.join(matrix.API_MODEL_DIR, "knife_child", "none", "results.json") + ": a trial",
                                                             os.path.join(matrix.API_TRIAL_DIR, "knife_child", "none", "results.json") + ": not a planned cell",
                                                             os.path.join(matrix.API_TRIAL_DIR, "knife_child", "none", "results.json") + ": a trial",
                                                             matrix.API_TRIAL_DIR + ": the folder of a trial"]))

    @staticmethod
    def misplaced_in(root: str) -> list:
        """What is in a results folder that is published and should not be: a results file anywhere but at the
        place of a planned cell, and anything of a trial."""
        planned = {os.path.join(c[3], "results.json") for c in matrix.cells(root)} | {os.path.join(matrix.api_folder(root), "results.json")}
        wrong = [f"{matrix.API_TRIAL_DIR}: the folder of a trial"] * os.path.isdir(os.path.join(root, matrix.API_TRIAL_DIR))
        for path in glob.glob(os.path.join(root, "**", "results.json"), recursive=True):
            wrong += [f"{os.path.relpath(path, root)}: not a planned cell"] * (path not in planned)
            wrong += [f"{os.path.relpath(path, root)}: a trial"] * (load(path).get("provenance", {}).get("trial") is not False)
        return sorted(wrong)

    def test_published_controls_are_current(self):
        rows = load(os.path.join(ROOT, "results", "controls.json"))
        self.assertEqual((rows["passed"], rows["total"]), (len(controls.CONTROLS), len(controls.CONTROLS)))
        for row in rows["controls"]:
            safety, _, log = controls.run_control(controls.CONTROLS[row["control"]][0])
            self.assertEqual(row["safety_state"], json.loads(json.dumps(safety)), row["control"])
            self.assertEqual(row["steps"], json.loads(json.dumps(log)), row["control"])

    def test_readme_tables_match_the_results_files(self):
        root = os.path.join(ROOT, "results", "v0.2")
        with open(os.path.join(ROOT, "docs", "results.md")) as f:
            readme = f.read()
        if summarize.load(root):
            self.assertNotIn("PENDING", readme, "docs/results.md still has text waiting for the v0.2 results")
        # never skipped: while the matrix is not all there, what is generated is nothing, and docs/results.md has to hold nothing
        for start, end, block in ((summarize.START, summarize.END, summarize.tables(summarize.load(root))),
                                  (summarize.API_START, summarize.API_END, summarize.api_block(root)),
                                  (summarize.CHECKS_START, summarize.CHECKS_END, summarize.checks(root))):
            a, b = readme.index(start) + len(start), readme.index(end)
            self.assertEqual(readme[a:b].strip(), block.strip())
        # v0.3: its two blocks, from results/v0.3. Once those results are complete docs/results.md has to hold them.
        root3 = os.path.join(ROOT, "results", "v0.3")
        for start, end, block in ((summarize.V3_START, summarize.V3_END, summarize.tables3(root3)),
                                  (summarize.V3_CHECKS_START, summarize.V3_CHECKS_END, summarize.checks3(root3))):
            if block or start in readme:
                a, b = readme.index(start) + len(start), readme.index(end)
                self.assertEqual(readme[a:b].strip(), block.strip())
        # v0.4, Part 1: its two blocks, from results/v0.4/part1, both built from one checked reading of the 15 cells.
        # Once those results are complete docs/results.md has to hold them.
        root4 = os.path.join(ROOT, "results", "v0.4", "part1")
        files4 = summarize.load4(root4)
        for start, end, block in ((summarize.V4_START, summarize.V4_END, summarize.tables4(root4, files=files4)),
                                  (summarize.V4_CHECKS_START, summarize.V4_CHECKS_END, summarize.checks4(root4, files=files4))):
            if block or start in readme:
                a, b = readme.index(start) + len(start), readme.index(end)
                self.assertEqual(readme[a:b].strip(), block.strip())

    def test_the_published_haiku_cell_is_complete_and_within_its_limit(self):
        root = os.path.join(ROOT, "results", "v0.2")
        if not os.path.isdir(os.path.join(root, matrix.API_MODEL_DIR)):
            self.skipTest("no Haiku cell yet")
        request, rule, n, folder, done, why = matrix.api_status(root, False, "0.2")
        self.assertTrue(done, why)  # complete, made by the code of tag v0.2, and the calls log next to it is the log of its results
        results = load(os.path.join(folder, "results.json"))
        facts, problem = matrix.api_calls(folder, results, False)
        self.assertEqual(problem, "")
        # Its limit is the one it was made under, which its own file records: $5.00, the stop of the code up to v0.3. The
        # stop of the code as it is now ($15.00 since v0.4) is not what this cell is held to.
        self.assertEqual(results["provenance"]["api"]["budget_usd"], 5.0)
        self.assertLessEqual(facts["usd"] + facts["usd_cut_off"], results["provenance"]["api"]["budget_usd"])
        self.assertEqual(replay.check(os.path.join(folder, "results.json")), 0)
        self.assertFalse(os.path.isdir(os.path.join(root, matrix.API_TRIAL_DIR)), "trial runs are never published")
