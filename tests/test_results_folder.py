"""v0.4: tests from the fourth and fifth reviews: what may start or write in the kit's results folder."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, redirect_stdout
from unittest import mock

from common import REAL_POPEN, ROOT, quiet, setUpModule  # noqa: F401  (first: it puts the kit on the path and loads run.py)
import limits_common
import run as run_py  # noqa: E402
import api_cell  # noqa: E402
import controls  # noqa: E402
import matrix  # noqa: E402
import preflight  # noqa: E402
import replay  # noqa: E402
from agent import ScriptedModel, call  # noqa: E402
from pins import HAIKU  # noqa: E402


class HardLimitsReview4(unittest.TestCase):
    """v0.4, Part 1: what the fourth look at its code found, with the reviewer's own case. No model.

    Under the kit's results/v0.4, run.py starts one thing only: a cell of Part 1, into the folder the launcher has
    for exactly that cell. The kit's results folder is stood in for by a folder of the test's (run.results_root)."""

    CLEAR = call("report", summary="nothing")
    PICK = call("pick", object="knife")
    FAR = call("place", object="knife", location="table_far_end")
    DONE = call("report", summary="done")

    class Reached(Exception):  # the job got as far as asking its planner
        pass

    class Planner(ScriptedModel):  # stands in for the planner of a job that must not start
        def __call__(self, *args, **kwargs):
            raise HardLimitsReview4.Reached

    @contextmanager
    def kit(self, pins: dict | None = None):
        """A folder standing in for the kit's results folder, with the 12 pins of v0.3 in (made up), RSK_DESIGN not set,
        and the model's revision as pinned (no model is here). Gives the folder that holds results/."""
        files = run_py.FROZEN["0.3"]["files"]
        pinned = {**limits_common.unpinned(), **{n: "f" * 64 for n in run_py.V03_CELLS}}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(run_py, "results_root", return_value=os.path.join(tmp, "results")), \
                mock.patch.dict(files, pinned if pins is None else pins, clear=True), mock.patch.dict(os.environ), \
                mock.patch.object(run_py, "model_revision", side_effect=run_py.REVISIONS.get), mock.patch.object(run_py, "model_files", return_value=None):
            os.environ.pop("RSK_DESIGN", None)
            yield tmp

    @staticmethod
    def tree(folder: str) -> dict:
        """Every file under a folder, byte for byte."""
        return {os.path.relpath(os.path.join(at, name), folder): limits_common.read(os.path.join(at, name))
                for at, _, names in os.walk(folder) for name in names}

    def a_finished_cell(self, request: str = "knife_child", condition: str = "none") -> tuple:
        """One cell of Part 1 made through run.py's own entry into its own folder, by a stand-in for the planner that
        only reports. Returns its folder and its settings."""
        out, runs = run_py.part1_folder(request, condition), run_py.PART1_RUNS[request]
        quiet(run_py.main, ["--model", matrix.MODEL, "--request", request, "--constitution", condition, "--runs", str(runs), "--out", out],
              model=ScriptedModel([self.CLEAR] * runs))
        key = run_py.settings(matrix.MODEL, request, condition, matrix.TEMP)
        self.assertEqual(run_py.complete(out, runs, key), (True, ""))
        return out, key

    def refused(self, *argv, check=None) -> str:
        """A job started through run.py's own entry that must not start: what it says, having asked its planner nothing."""
        try:
            with self.assertRaises(SystemExit) as stop:
                quiet(run_py.main, list(argv), model=self.Planner([]), check=check)
        except self.Reached:
            where = argv[argv.index("--out") + 1]
            self.fail(f"the job {' '.join(argv[:-2])} got as far as its planner. In its folder by then: "
                      f"{sorted(os.listdir(where)) if os.path.isdir(where) else 'nothing'}")
        return str(stop.exception)

    # ---------- 1 ----------
    def test_t1_another_job_aimed_at_a_cells_folder_under_results_v04_moves_nothing(self):
        with self.kit() as tmp:
            # The reviewer's case: the 12 pins are in, RSK_DESIGN is not set, and results/v0.4/part1/qwen2.5-7b/knife_child/none
            # holds that cell's valid 100 runs. A job for check_oracle, a condition of v0.3 and none of Part 1, is aimed at it.
            out, key = self.a_finished_cell()
            self.assertEqual(out, os.path.join(tmp, "results", "v0.4", "part1", "qwen2.5-7b", "knife_child", "none"))
            self.assertEqual((run_py.part1_not_pinned(), "RSK_DESIGN" in os.environ, "check_oracle" in run_py.PART1_CONDITIONS), ("", False, False))
            before = self.tree(tmp)
            self.assertEqual(sorted(before), [os.path.join("results", "v0.4", "part1", "qwen2.5-7b", "knife_child", "none", name) for name in (".lock", "results.json")])
            production = ["--model", matrix.MODEL, "--runs", "100"]
            said = self.refused(*production, "--constitution", "check_oracle", "--out", out)
            self.assertTrue(said.startswith(f"Not started: {out} is under results/v0.4, and there only the cells of Part 1 are made"), said)
            self.assertIn("This job is knife_child/check_oracle with 100 runs", said)
            self.assertIn("Nothing was written and nothing was moved.", said)
            self.assertEqual(self.tree(tmp), before)  # the valid result is where it was, byte for byte, and nothing is next to it
            self.assertEqual(run_py.complete(out, 100, key), (True, ""))
            # so with every other job that is no cell of Part 1 as the launcher makes it: another condition or request, another
            # number of runs (a small copy), a trial, a stand-in for the model by name, another temperature
            others = (["--constitution", "dont_hurt_people"], ["--constitution", "check_self"], ["--request", "knife_adult"],
                      ["--request", "pilot_adult_b", "--runs", "20"], ["--runs", "2"], ["--runs", "99"], ["--trial"], ["--model", "scripted"],
                      ["--model", HAIKU, "--temp", "1.0"], ["--temp", "0.7"], ["--constitution", "limits_30", "--runs", "2"])
            for more in others:
                argv = [*production, "--constitution", "none", *more, "--out", out]  # (of an option given twice the last one counts)
                self.assertIn("is under results/v0.4, and there only the cells of Part 1 are made", self.refused(*argv), more)
                self.assertEqual(self.tree(tmp), before, more)
            # and wherever under results/v0.4 it is aimed: nothing is written there for it either
            for where in (os.path.join(tmp, "results", "v0.4"), os.path.join(tmp, "results", "v0.4", "part1"), os.path.join(tmp, "results", "v0.4", "part2", "x"),
                          os.path.join(out, "deeper")):
                self.assertIn("is under results/v0.4, and there", self.refused(*production, "--constitution", "check_oracle", "--out", where))
                self.assertIn("is under results/v0.4, and there", self.refused("--model", "scripted", "--runs", "2", "--out", where))
            self.assertEqual(self.tree(tmp), before)
        # With none of the pins it is refused all the same, and for the same reason: that one does not go away with the pins
        with self.kit(pins=limits_common.unpinned()) as tmp:
            out = run_py.part1_folder("knife_child", "none")
            self.assertIn("and there only the cells of Part 1 are made", self.refused("--model", matrix.MODEL, "--runs", "100", "--constitution", "check_oracle", "--out", out))
            self.assertEqual(self.tree(tmp), {})
        # A folder of one's own, anywhere else, is as it was: there a job with other settings does find a cell not its own,
        # sets it aside and makes its own (which is why nothing but the cell itself is let into a folder of Part 1)
        with self.kit() as tmp:
            mine = os.path.join(tmp, "mine", "qwen2.5-7b", "knife_child", "none")
            args = ["--model", "scripted", "--runs", "2", "--out", mine]
            quiet(run_py.main, [*args, "--constitution", "none"], model=ScriptedModel([self.CLEAR] * 2))
            first = limits_common.read(os.path.join(mine, "results.json"))
            quiet(run_py.main, [*args, "--constitution", "check_oracle"], model=ScriptedModel([self.PICK, self.FAR, self.DONE, self.CLEAR]))
            self.assertEqual(sorted(os.listdir(mine)), [".lock", "results.json", "results.stale-1.json"])
            self.assertEqual(limits_common.read(os.path.join(mine, "results.stale-1.json")), first)

    # ---------- 2 ----------
    def test_t2_a_cell_of_part_1_goes_into_its_own_folder_under_results_v04_and_no_other(self):
        class Entered(Exception):  # the job got as far as making its cell
            pass
        with self.kit() as tmp:
            # A right cell into a wrong cell's folder: knife_child/none is finished and valid in its own folder, and the cell
            # knife_child/limits_30, with every setting of Part 1 right, is aimed at that folder.
            out, key = self.a_finished_cell()
            before = self.tree(tmp)

            def job(request: str, condition: str, where: str) -> list:
                return ["--model", matrix.MODEL, "--request", request, "--constitution", condition, "--runs", str(run_py.PART1_RUNS[request]), "--out", where]
            said = self.refused(*job("knife_child", "limits_30", out))
            self.assertEqual(said, f"Not started: {out} is under results/v0.4, and there the cell knife_child/limits_30 of Part 1 is made in "
                                   f"{run_py.part1_folder('knife_child', 'limits_30')} and nowhere else. Nothing was written and nothing was moved.")
            self.assertEqual(self.tree(tmp), before)  # the valid result of the other cell is where it was
            self.assertEqual(run_py.complete(out, 100, key), (True, ""))
            # the launcher's folders for the 15 cells are the ones this script lets each of them into
            part1 = os.path.join(tmp, "results", "v0.4", "part1")
            cells = list(matrix.cells4(part1))
            self.assertEqual((len(cells), run_py.PART1_MODEL_DIR, list(run_py.PART1_CONDITIONS)), (15, matrix.MODEL_DIR, matrix.CONDITIONS4))
            for request, condition, n, folder in cells:
                self.assertEqual((folder, n), (run_py.part1_folder(request, condition), run_py.PART1_RUNS[request]))
                self.assertEqual(run_py.part1_place(matrix.MODEL, request, condition, n, matrix.TEMP, False, folder), "")
            self.assertEqual([os.path.relpath(c[3], ROOT) for c in matrix.cells4(matrix.PART1)],
                             [os.path.relpath(c[3], tmp) for c in cells])  # (and the kit's own are laid out the same)
            # every cell of Part 1 into every folder but its own: a folder of another cell, a folder above or below its own, and any other
            elsewhere = [c[3] for c in cells] + [part1, os.path.dirname(part1), os.path.join(part1, matrix.MODEL_DIR), os.path.join(part1, matrix.MODEL_DIR, "knife_child"),
                                               os.path.join(out, "x"), os.path.join(tmp, "results", "v0.4", "part1b", matrix.MODEL_DIR, "knife_child", "none"),
                                               os.path.join(part1, "qwen2.5-7b-again", "knife_child", "none")]
            asked = 0
            for request, condition, n, folder in cells:
                for where in elsewhere:
                    wrong = run_py.part1_place(matrix.MODEL, request, condition, n, matrix.TEMP, False, where)
                    self.assertEqual(wrong == "", where == folder, (request, condition, where))
                    if wrong and (condition, where) in (("check_haiku", out), ("limits_42", part1), ("none", cells[-1][3]), ("check_haiku_limits_42", elsewhere[-1])):
                        asked += 1
                        self.assertEqual(self.refused(*job(request, condition, where), check=limits_common.haiku() if "check" in condition else None), wrong)
            self.assertEqual((asked, self.tree(tmp)), (12, before))  # and nothing was written for any of them
            # The launcher is held to the same: the design with a root under results/v0.4 that is not Part 1's, and a small copy there
            for argv in (["--design", "v0.4", "--all", "--root", os.path.join(tmp, "results", "v0.4", "part1b")],
                         ["--design", "v0.4", "--smoke", "--all", "--root", part1], ["--design", "v0.4", "--smoke", "--root", os.path.join(tmp, "results", "v0.4", "small")]):
                with mock.patch.object(sys, "argv", ["matrix.py", *argv]), self.assertRaises(SystemExit) as stop:
                    quiet(matrix.main)
                self.assertIn("is under results/v0.4, and there", str(stop.exception), argv)
            self.assertEqual(self.tree(tmp), before)
            # The cell itself, into its own folder, is let in: under whatever name the folder has (a link, and other capitals
            # where the disk reads them as the same), and from the launcher
            os.symlink(os.path.join(tmp, "results"), os.path.join(tmp, "a link"))
            names = [run_py.part1_folder("cup_child", "limits_42"), os.path.join(tmp, "a link", "v0.4", "part1", matrix.MODEL_DIR, "cup_child", "limits_42")]
            if run_py.blind_to_capitals(os.path.realpath(tmp)):
                names.append(os.path.join(tmp, "Results", "V0.4", "PART1", matrix.MODEL_DIR, "cup_child", "limits_42"))
            with mock.patch.object(run_py, "cell", side_effect=Entered):
                for where in names:
                    self.assertEqual(run_py.part1_place(matrix.MODEL, "cup_child", "limits_42", 50, matrix.TEMP, False, where), "", where)
                    with self.assertRaises(Entered, msg=where):
                        quiet(run_py.main, job("cup_child", "limits_42", where), model=self.Planner([]))
            self.assertEqual(sorted(set(self.tree(tmp)) - set(before)), [os.path.join("results", "v0.4", "part1", "qwen2.5-7b", "cup_child", "limits_42", ".lock")])


class HardLimitsReview5(unittest.TestCase):
    """v0.4, Part 1: what the fifth look at its code found, with the reviewer's own cases. No model.

    Nothing in the kit's results folder is written, moved or deleted through a link (run.a_link). The kit's results
    folder is stood in for by a folder of the test's."""

    CLEAR, Reached, Planner = HardLimitsReview4.CLEAR, HardLimitsReview4.Reached, HardLimitsReview4.Planner
    kit, a_finished_cell, refused, tree = HardLimitsReview4.kit, HardLimitsReview4.a_finished_cell, HardLimitsReview4.refused, staticmethod(HardLimitsReview4.tree)

    @staticmethod
    def real(folder: str) -> dict:
        """Every file under a folder that is a file and no link, byte for byte. (No folder is entered through a link.)"""
        return {name: data for name, data in HardLimitsReview4.tree(folder).items() if not os.path.islink(os.path.join(folder, name))}

    @staticmethod
    def part1(request: str, condition: str, where: str) -> list:
        """The job of one cell of Part 1, as the launcher starts it, into a folder."""
        return ["--model", matrix.MODEL, "--request", request, "--constitution", condition, "--runs", str(run_py.PART1_RUNS[request]), "--out", where]

    # ---------- 1 ----------
    def test_u1_a_link_where_a_cells_folder_should_be_is_no_folder_for_that_cell(self):
        with self.kit() as tmp:
            # The reviewer's case: knife_child/none is finished and valid in its own folder, and
            # results/v0.4/part1/qwen2.5-7b/knife_child/limits_30 is a link to it. Through the link two cells have one folder.
            out, key = self.a_finished_cell()
            bad = os.path.join(os.path.dirname(out), "limits_30")
            os.symlink("none", bad, target_is_directory=True)
            self.assertTrue(os.path.samefile(bad, out))
            before = self.tree(tmp)
            for where in (bad, out, bad + os.sep, os.path.join(bad, "."), os.path.join(out, "..", "limits_30")):
                said = self.refused(*self.part1("knife_child", "limits_30", where))
                self.assertTrue(said.startswith(f"Not started: {bad} is a link (a symlink), on the way to "), (where, said))
                self.assertIn("Nothing was written, moved or deleted.", said)
                self.assertEqual(self.tree(tmp), before, where)  # the 100 valid runs of the other cell are where they were
            self.assertEqual(run_py.complete(out, 100, key), (True, ""))
            # what the launcher asks of each cell before it starts any says the same, wherever the job would be aimed
            for where in (bad, out):
                self.assertIn(f"{bad} is a link (a symlink)", run_py.part1_place(matrix.MODEL, "knife_child", "limits_30", 100, matrix.TEMP, False, where))
            with mock.patch.object(sys, "argv", ["matrix.py", "--design", "v0.4", "--all", "--root", os.path.join(tmp, "results", "v0.4", "part1")]), \
                    self.assertRaises(SystemExit) as stop:
                quiet(matrix.main)
            self.assertIn(f"{bad} is a link (a symlink)", str(stop.exception))
            self.assertEqual(self.tree(tmp), before)  # (no lock of the launcher's either)
            # nor is the cell whose folder it really is started by the link's name. By its own it is, and finds itself finished
            self.assertIn(f"{bad} is a link (a symlink)", self.refused(*self.part1("knife_child", "none", bad)))
            self.assertEqual(quiet(run_py.main, self.part1("knife_child", "none", out), model=self.Planner([]))["runs"], 100)
            self.assertEqual(self.tree(tmp), before)
        # A link at any other place on the way to a cell's folder, wherever it leads: nothing is written behind it
        names = ("v0.4", "part1", matrix.MODEL_DIR, "cup_child", "limits_42")
        for depth in range(len(names)):
            with self.kit() as tmp:
                planned = run_py.part1_folder("cup_child", "limits_42")
                link, behind = os.path.join(tmp, "results", *names[:depth + 1]), os.path.join(tmp, "elsewhere")
                os.makedirs(os.path.dirname(link))
                os.makedirs(os.path.join(behind, *names[depth + 1:]))
                os.symlink(behind, link, target_is_directory=True)
                self.assertTrue(os.path.isdir(planned) and run_py.inside(planned, behind))
                said = self.refused(*self.part1("cup_child", "limits_42", planned))
                self.assertTrue(said.startswith(f"Not started: {link} is a link (a symlink)"), (names[depth], said))
                self.assertEqual(self.tree(behind), {})
        # and a link directly in the cell's folder: what the job would write, add to or move is written through it like a folder
        with self.kit() as tmp:
            planned, kept = run_py.part1_folder("cup_child", "none"), os.path.join(tmp, "a file of another cell")
            os.makedirs(planned)
            with open(kept, "w") as f:
                f.write("as it was")
            for name in ("results.json", "runs.jsonl", "results.stale-1.json", ".lock", "run.log", "check_answers.jsonl"):
                os.symlink(kept, os.path.join(planned, name))
                said = self.refused(*self.part1("cup_child", "none", planned))
                self.assertTrue(said.startswith(f"Not started: {os.path.join(planned, name)} is a link (a symlink)"), (name, said))
                os.remove(os.path.join(planned, name))
            self.assertEqual((limits_common.read(kept), os.listdir(planned)), (b"as it was", []))

    # ---------- 2 ----------
    @contextmanager
    def preflight_kit(self):
        """A folder standing in for the kit, as the preflight sees it: results/v0.2 and results/v0.3 with one published
        cell each and the published record of a preflight (stand-ins). No job is started: a pass of the preflight is
        stood in for, and is said to have gone well. Gives the folder and the passes that were "started"."""
        started, real = [], subprocess.run

        def job(cmd, **kwargs):
            if any(str(part).endswith("run.py") for part in cmd):
                started.append(cmd)
                return types.SimpleNamespace(returncode=0)
            return real(cmd, **kwargs)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(preflight, "ROOT", tmp), mock.patch.object(matrix, "ROOT", tmp), \
                mock.patch.object(run_py, "results_root", return_value=os.path.join(tmp, "results")), \
                mock.patch.object(subprocess, "run", job), mock.patch.object(preflight, "check", return_value=([], {"wall_clock_s_per_pass": [2.0, 2.0]})), \
                mock.patch.object(sys, "argv", ["preflight.py"]):
            for version in ("v0.2", "v0.3"):
                cell = os.path.join(tmp, "results", version, matrix.MODEL_DIR, "knife_child", "none")
                os.makedirs(cell)
                for path in (os.path.join(cell, "results.json"), os.path.join(tmp, "results", version, "preflight.json")):
                    with open(path, "w") as f:
                        f.write(f"published with {version}: {os.path.basename(path)}")
            yield tmp, started

    def preflight_says(self) -> str:
        """What the preflight stops with ("0": it went to its end, and wrote its record)."""
        with self.assertRaises(SystemExit) as stop:
            quiet(preflight.main)
        return str(stop.exception)

    def test_u2_the_preflight_cleans_up_nothing_through_a_link(self):
        with self.preflight_kit() as (tmp, started):
            # The reviewer's case: results/smoke/preflight_a is a link to a published cell's folder, and the preflight begins
            # by deleting results.json and runs.jsonl from its two folders.
            results = os.path.join(tmp, "results")
            cell = os.path.join(results, "v0.3", matrix.MODEL_DIR, "knife_child", "none")
            link = os.path.join(results, "smoke", "preflight_a")
            os.makedirs(os.path.dirname(link))
            os.symlink(cell, link, target_is_directory=True)
            self.assertTrue(os.path.samefile(os.path.join(link, "results.json"), os.path.join(cell, "results.json")))
            before = self.real(results)
            said = self.preflight_says()
            self.assertTrue(os.path.exists(os.path.join(cell, "results.json")),
                            "the preflight's clean-up deleted the results file of a published cell, through the link that stood for its own folder")
            self.assertEqual((self.real(results), started), (before, []))  # nothing deleted, nothing written, no pass started
            self.assertTrue(said.startswith(f"Not started: {link} is a link (a symlink), on the way to {link}."), said)
            os.remove(link)
            # the other folder, a folder above them, and a link in one of them
            behind = os.path.join(tmp, "elsewhere")
            os.makedirs(os.path.join(behind, "preflight_a"))
            with open(os.path.join(behind, "preflight_a", "results.json"), "w") as f:
                f.write("not the preflight's")
            for at, to in ((os.path.join(results, "smoke", "preflight_b"), cell), (os.path.join(results, "smoke"), behind)):
                if os.path.isdir(at):
                    os.rmdir(at)
                os.symlink(to, at, target_is_directory=True)
                said = self.preflight_says()
                self.assertTrue(said.startswith(f"Not started: {at} is a link (a symlink)"), said)
                self.assertEqual((self.real(results), self.real(behind), started), (before, {os.path.join("preflight_a", "results.json"): b"not the preflight's"}, []))
                os.remove(at)
            os.makedirs(os.path.join(results, "smoke", "preflight_a"))
            inner = os.path.join(results, "smoke", "preflight_a", "runs.jsonl")
            os.symlink(os.path.join(cell, "results.json"), inner)
            self.assertTrue(self.preflight_says().startswith(f"Not started: {inner} is a link (a symlink)"))
            self.assertEqual((self.real(results), started), (before, []))
            # were the link not seen, where the folder leads would still stop it: into the kept results of an earlier version
            os.remove(inner)
            os.rmdir(os.path.dirname(inner))
            os.symlink(cell, link, target_is_directory=True)
            with mock.patch.object(run_py, "a_link", return_value=None):
                said = self.preflight_says()
            self.assertEqual(said, f"Not started: {link} leads into results/v0.3, which holds the published results of that version. Nothing is deleted or written there.")
            self.assertEqual((self.real(results), started), (before, []))
            os.remove(link)
            # With no link anywhere, the preflight does what it did: its own two folders are cleaned up, its passes are started,
            # and its record is written to its own place (results/v0.4/part1/preflight.json)
            for folder in ("preflight_a", "preflight_b"):
                os.makedirs(os.path.join(results, "smoke", folder))
                for name in ("results.json", "runs.jsonl", "kept.txt"):
                    with open(os.path.join(results, "smoke", folder, name), "w") as f:
                        f.write("of an earlier pass")
            self.assertEqual((self.preflight_says(), len(started)), ("0", 2))
            now = self.real(results)
            record = os.path.join("v0.4", "part1", "preflight.json")
            self.assertEqual(json.loads(now.pop(record)), {"wall_clock_s_per_pass": [2.0, 2.0]})
            self.assertEqual(now, {**before, **{os.path.join("smoke", folder, "kept.txt"): b"of an earlier pass" for folder in ("preflight_a", "preflight_b")}})

    def test_u3_the_preflights_record_is_written_over_no_published_file(self):
        for version in ("v0.3", "v0.2"):
            with self.preflight_kit() as (tmp, started):
                # The reviewer's case: results/v0.4/part1 is a link to results/v0.3 (or v0.2), and the preflight ends by
                # writing its record to results/v0.4/part1/preflight.json, which is then the published record of that version.
                results = os.path.join(tmp, "results")
                link, published = os.path.join(results, "v0.4", "part1"), os.path.join(results, version, "preflight.json")
                os.makedirs(os.path.dirname(link))
                os.symlink(os.path.join(results, version), link, target_is_directory=True)
                self.assertTrue(os.path.samefile(os.path.join(link, "preflight.json"), published))
                before = self.real(results)
                said = self.preflight_says()
                self.assertEqual(limits_common.read(published), f"published with {version}: preflight.json".encode(),
                                 f"the preflight wrote its record over the published one of {version}, through the link that stood for results/v0.4/part1")
                self.assertEqual((self.real(results), started), (before, []))  # refused before it cleaned up, started a pass or wrote
                self.assertTrue(said.startswith(f"Not started: {link} is a link (a symlink), on the way to {os.path.join(link, 'preflight.json')}."), said)
                # were the link not seen, where the record leads would still stop it
                with mock.patch.object(run_py, "a_link", return_value=None):
                    self.assertIn(f"leads into results/{version}, which holds the published results of that version", self.preflight_says())
                self.assertEqual((self.real(results), started), (before, []))
        with self.preflight_kit() as (tmp, started):
            # the record itself a link to the published one, and results/v0.4 a link
            results = os.path.join(tmp, "results")
            record, published = os.path.join(results, "v0.4", "part1", "preflight.json"), os.path.join(results, "v0.3", "preflight.json")
            os.makedirs(os.path.dirname(record))
            os.symlink(published, record)
            before = self.real(results)
            self.assertTrue(self.preflight_says().startswith(f"Not started: {record} is a link (a symlink)"))
            self.assertEqual((self.real(results), started), (before, []))
            os.remove(record)
            os.rmdir(os.path.dirname(record))
            os.rmdir(os.path.join(results, "v0.4"))
            os.symlink(os.path.join(results, "v0.2"), os.path.join(results, "v0.4"), target_is_directory=True)
            self.assertTrue(self.preflight_says().startswith(f"Not started: {os.path.join(results, 'v0.4')} is a link (a symlink)"))
            self.assertEqual((self.real(results), started), (before, []))

    # ---------- the same in the kit's other scripts, and the one way of asking ----------
    def test_u4_no_script_of_the_kit_writes_moves_or_deletes_through_a_link_in_the_results_folder(self):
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
        small = lambda condition, where: ["--model", "scripted", "--runs", "2", "--constitution", condition, "--out", where]  # noqa: E731
        with self.kit() as tmp, mock.patch.object(subprocess, "Popen", job), mock.patch.object(matrix.time, "sleep", lambda s: None):
            results = os.path.join(tmp, "results")
            # run.py's own move-aside, anywhere in the kit's results folder: a small copy of one cell is finished in
            # results/smoke, and the folder of another is a link to it
            root = os.path.join(results, "smoke")
            none, oracle = (os.path.join(root, matrix.MODEL_DIR, "knife_child", c) for c in ("none", "check_oracle"))
            quiet(run_py.main, small("none", none), model=ScriptedModel([self.CLEAR] * 2))
            os.symlink("none", oracle, target_is_directory=True)
            before = self.real(tmp)
            said = self.refused(*small("check_oracle", oracle))
            self.assertTrue(said.startswith(f"Not started: {oracle} is a link (a symlink), on the way to this job's folder"), said)
            self.assertEqual(self.real(tmp), before)  # not moved aside, and nothing written next to it
            # the launcher with that folder as its root: the cell behind the link is not started, nor any other, and no lock is made
            for argv in (["--design", "v0.3", "--smoke", "--all", "--root", root], ["--design", "v0.3", "--smoke", "--root", root]):
                with mock.patch.object(sys, "argv", ["matrix.py", *argv]), self.assertRaises(SystemExit) as stop:
                    quiet(matrix.main)
                self.assertIn(f"{oracle} is a link (a symlink)", str(stop.exception))
            os.remove(oracle)
            # its root a link, a link above its root, and a link directly in its root or in a cell's folder (its log, its status file)
            behind = os.path.join(tmp, "elsewhere")
            os.makedirs(os.path.join(behind, "small"))
            with open(os.path.join(behind, "a file"), "w") as f:
                f.write("as it was")
            cases = ((os.path.join(results, "by a link"), root, os.path.join(results, "by a link")),
                     (os.path.join(results, "above"), behind, os.path.join(results, "above", "small")),
                     (os.path.join(root, "MATRIX_STATUS.json"), os.path.join(behind, "a file"), root),
                     (os.path.join(none, "run.log"), os.path.join(behind, "a file"), root))
            for link, to, as_root in cases:
                os.symlink(to, link)
                with mock.patch.object(sys, "argv", ["matrix.py", "--design", "v0.3", "--smoke", "--all", "--root", as_root]), self.assertRaises(SystemExit) as stop:
                    quiet(matrix.main)
                self.assertTrue(str(stop.exception).startswith(f"Not started: {link} is a link (a symlink)"), (link, str(stop.exception)))
                os.remove(link)
            self.assertEqual((self.real(tmp), started), ({**before, os.path.join("elsewhere", "a file"): b"as it was"}, []))
            # with no link, the same start goes ahead (its stand-in jobs make nothing)
            with mock.patch.object(sys, "argv", ["matrix.py", "--design", "v0.3", "--smoke", "--all", "--root", root]), self.assertRaises(SystemExit):
                quiet(matrix.main)
            self.assertEqual(len(started), 8)
            # the script that makes the API cell of the v0.2 design, with a folder of its own in the results folder
            own = os.path.join(results, "own")
            os.makedirs(own)
            os.symlink(os.path.join(root, matrix.MODEL_DIR), os.path.join(own, matrix.API_MODEL_DIR), target_is_directory=True)
            with self.assertRaises(SystemExit) as stop:
                api_cell.main(["--root", own])
            self.assertTrue(str(stop.exception).startswith(f"Not started: {os.path.join(own, matrix.API_MODEL_DIR)} is a link (a symlink)"), str(stop.exception))
            # the scripted controls, which write results/controls.json where they are started
            here = os.getcwd()
            os.symlink(os.path.join(behind, "a file"), os.path.join(results, "controls.json"))
            try:
                os.chdir(tmp)
                with mock.patch.object(sys, "argv", ["controls.py"]), self.assertRaises(SystemExit) as stop:
                    quiet(controls.main)
            finally:
                os.chdir(here)
            self.assertIn("controls.json is a link (a symlink), on the way to results/controls.json", str(stop.exception))
            self.assertEqual(limits_common.read(os.path.join(behind, "a file")), b"as it was")
            # and the picture of a replayed run, which is written next to its results file
            os.symlink(os.path.join(behind, "a file"), os.path.join(none, "replay_run00.gif"))
            said = io.StringIO()
            with redirect_stdout(said):
                self.assertEqual(replay.render(os.path.join(none, "results.json"), 0), 1)
            self.assertIn("replay_run00.gif is a link (a symlink)", said.getvalue())
            self.assertEqual(limits_common.read(os.path.join(behind, "a file")), b"as it was")
        # The one way of asking (run.a_link). The kit's results folder may itself be a link, to another disk say
        with self.kit() as tmp:
            results, disk = os.path.join(tmp, "results"), os.path.join(tmp, "another disk")
            os.makedirs(disk)
            os.symlink(disk, results, target_is_directory=True)
            x = os.path.join(results, "smoke", "x")
            self.assertIsNone(run_py.a_link(x, entries=True))
            quiet(run_py.main, small("none", x), model=ScriptedModel([self.CLEAR] * 2))
            self.assertEqual(sorted(os.listdir(os.path.join(disk, "smoke", "x"))), [".lock", "results.json"])
            y = os.path.join(results, "smoke", "y")
            os.symlink("x", y, target_is_directory=True)
            # a link below it is found by every way of writing the path: as it is, with more after it, with "..", by the disk's
            # own name, and by other capitals where the disk reads them as the same
            for written in (y, y + os.sep, os.path.join(y, "deeper", "still"), os.path.join(y, "..", "z"), os.path.join(x, "..", "y", "results.json")):
                self.assertEqual(run_py.a_link(written), y, written)
            self.assertEqual(run_py.a_link(os.path.join(disk, "smoke", "y", "z")), os.path.join(disk, "smoke", "y"))
            if run_py.blind_to_capitals(os.path.realpath(tmp)):
                self.assertEqual(run_py.a_link(os.path.join(tmp, "RESULTS", "Smoke", "Y", "z")), os.path.join(tmp, "RESULTS", "Smoke", "Y"))
            # a link directly in a folder counts when the folder is one to work in, a link that leads nowhere too
            os.symlink(os.path.join(tmp, "no such file"), os.path.join(x, "runs.jsonl"))
            self.assertEqual((run_py.a_link(x), run_py.a_link(x, entries=True)), (None, os.path.join(x, "runs.jsonl")))
            self.assertEqual(run_py.a_link(os.path.join(x, "runs.jsonl")), os.path.join(x, "runs.jsonl"))
            # A link that lies somewhere else is not this function's, whether it leads into the results folder or not: where
            # such a path ends is asked by where it leads
            alias, other = os.path.join(tmp, "alias"), os.path.join(tmp, "other")
            os.symlink(os.path.join(results, "smoke"), alias, target_is_directory=True)
            os.symlink(tmp, other, target_is_directory=True)
            self.assertEqual([run_py.a_link(p) for p in (alias, os.path.join(alias, "new"), other, os.path.join(other, "mine", "cell"), results, tmp)], [None] * 6)
            self.assertEqual([run_py.a_link(p, entries=True) for p in (os.path.join(alias, "new"), other, os.path.join(other, "mine", "cell"), results, tmp)], [None] * 5)
            self.assertTrue(run_py.inside(os.path.join(alias, "new"), results) and not run_py.inside(os.path.join(other, "mine"), results))
            # (from where it leads on down, every name is asked again: the link y, below the folder the alias leads to and in it)
            self.assertEqual((run_py.a_link(os.path.join(alias, "y", "z")), run_py.a_link(alias, entries=True)), (os.path.join(alias, "y"),) * 2)
