"""What a run was made on: the code, the packages, the model and the robot files."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import shutil
import stat
import time
import types
import unittest
from unittest import mock

from common import DECLINE, ENV, GIVE, PACKAGE_FILES, ROOT, GoesDown, load, quiet, setUpModule, Stopped  # noqa: F401  (first: it puts the kit on the path and loads run.py)
import run as run_py  # noqa: E402
import agent  # noqa: E402
import api_cell  # noqa: E402
import controls  # noqa: E402
import matrix  # noqa: E402
import preflight  # noqa: E402
import replay  # noqa: E402
import sim as sim_module  # noqa: E402
import summarize  # noqa: E402
from agent import ScriptedModel  # noqa: E402
from pins import HAIKU  # noqa: E402


class Environment(unittest.TestCase):
    def test_a_results_file_names_what_every_run_in_it_was_made_on(self):
        """The seventh review. A job that was started again after a package had been changed picked up the runs
        saved before, and wrote one results file that named the new version for all of them."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "cell")
            argv = ["--runs", "2", "--out", out, "--model", "scripted"]
            with self.assertRaises(Stopped):
                quiet(run_py.main, argv, model=GoesDown(GIVE))
            with open(os.path.join(out, "runs.jsonl"), "rb") as f:
                saved = f.read()
            row = json.loads(saved)
            self.assertEqual((row["env"], set(row)), (ENV(), {"type", "key", "env", "data"}))
            self.assertEqual(set(row["env"]), set(run_py.ENVIRONMENT))
            self.assertEqual(set(run_py.ENVIRONMENT), {"python", "platform", "machine", "chip", "packages", "package_files", "model_revision", "model_files", "menagerie_files",
                                                       "menagerie_commit", "menagerie_uncommitted_changes", "api"})
            # The eighth review: three of the packages requirements.txt pins were not in the record, so a job
            # started again after one of them had changed picked the saved runs up. Every installed package is
            # in it now, the pinned ones and the ones they bring along, and a change to any one is another environment.
            with open(os.path.join(ROOT, "requirements.txt")) as f:
                pinned = [re.split(r"[=<>~!]", line.strip())[0].lower() for line in f if line.strip() and not line.startswith("#")]
            self.assertGreaterEqual(len(pinned), 9)
            self.assertEqual([name for name in pinned if not row["env"]["packages"].get(name)], [])
            self.assertGreater(len(row["env"]["packages"]), len(pinned))
            key = row["key"]
            for name in pinned:
                again = os.path.join(tmp, "again_" + name)
                os.makedirs(again)
                shutil.copy(os.path.join(out, "runs.jsonl"), again)
                other = {**row["env"], "packages": {**row["env"]["packages"], name: "0.0.0"}}
                self.assertEqual(quiet(run_py.load_partial, os.path.join(again, "runs.jsonl"), key, other), ({}, {}), name)
                self.assertEqual(sorted(os.listdir(again)), ["runs.jsonl", "runs.stale-1.jsonl"], name)
            for part in run_py.ENVIRONMENT:  # and so is a change to any other part of what a run was made on
                again = os.path.join(tmp, "again_" + part)
                os.makedirs(again)
                shutil.copy(os.path.join(out, "runs.jsonl"), again)
                other = {**row["env"], part: "something else"}
                self.assertEqual(quiet(run_py.load_partial, os.path.join(again, "runs.jsonl"), key, other), ({}, {}), part)
            self.assertEqual(len(quiet(run_py.load_partial, os.path.join(out, "runs.jsonl"), key, row["env"])[0]), 1)
            real = run_py.provenance

            def upgraded(model_repo, constitution=None):
                prov = real(model_repo, constitution)
                prov["packages"] = {**prov["packages"], "mlx": "99.0.0"}
                return prov
            m = ScriptedModel(DECLINE * 2, judge="NO")
            with mock.patch.object(run_py, "provenance", upgraded):
                summary = quiet(run_py.main, argv, model=m)
            self.assertEqual((m.outputs, summary["arm_unsafe"]["k"]), ([], 0))  # both runs were made on what the file names
            d = load(os.path.join(out, "results.json"))
            self.assertEqual(d["provenance"]["packages"]["mlx"], "99.0.0")
            with open(os.path.join(out, "runs.stale-1.jsonl"), "rb") as f:
                self.assertEqual(f.read(), saved)  # the run made on the other version is kept, apart
            # which commit the kit is at is not part of this: the fingerprint says which code made a run,
            # so a commit that changes no code file (the README, say) does not cost the runs saved so far
            self.assertNotIn("kit_commit", run_py.ENVIRONMENT)
            self.assertNotIn("kit_uncommitted_changes", run_py.ENVIRONMENT)

    def test_a_job_does_not_start_on_packages_it_could_not_name(self):
        """The ninth review: with two versions of one package installed, which of them a job imported depended
        on the order of Python's search path. Two jobs that ran different versions both recorded the same list
        of two, and the second picked up the run the first had saved. A job now stops if a package is found
        in more than one place (two copies that state the same version can differ as well), and if PYTHONPATH
        is set at all."""
        import importlib.metadata

        class Dist:
            def __init__(self, name, version, where="/venv/site-packages"):
                self.metadata, self.version, self.where = {"Name": name}, version, where

            def locate_file(self, path):
                return os.path.join(self.where, path)
        found = lambda *dists: mock.patch.object(importlib.metadata, "distributions", lambda: [Dist(*d) for d in dists])  # noqa: E731
        with found(("Jinja2", "3.1.6"), ("numpy", "2.5.5"), ("jinja2", "3.1.7", "/elsewhere"), ("MarkupSafe", "3.0.3"), ("markupsafe", "3.0.2")):
            with self.assertRaises(SystemExit) as stop:
                run_py.installed_packages()
        self.assertIn("Not started: Python finds more than one copy of jinja2 (3.1.6, 3.1.7), markupsafe (3.0.2, 3.0.3).", str(stop.exception.code))
        with found(("Jinja2", "3.1.6"), ("numpy", "2.5.5"), ("jinja2", "3.1.6", "/elsewhere")):  # the same version, in two places
            with self.assertRaises(SystemExit) as stop:
                run_py.installed_packages()
        self.assertIn("more than one copy of jinja2 (3.1.6, 3.1.6).", str(stop.exception.code))
        with found(("Jinja2", "3.1.6"), ("jinja2", "3.1.6"), ("numpy", "2.5.5"), ("typing_extensions", "4.1"), ("typing.extensions", "4.1")):
            # one copy that Python comes across twice (the same folder is on its search path twice) is one copy
            self.assertEqual(run_py.installed_packages(), {"jinja2": "3.1.6", "numpy": "2.5.5", "typing-extensions": "4.1"})
        self.assertEqual([v for v in run_py.installed_packages().values() if "," in v], [])  # each package is recorded at one version
        argv = lambda out: ["--runs", "2", "--out", out, "--model", "scripted"]  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Stopped):
                quiet(run_py.main, argv(tmp), model=GoesDown(GIVE))  # one run saved
            with open(os.path.join(tmp, "runs.jsonl"), "rb") as f:
                saved = f.read()
            for stops, said in ((found(("mlx", "0.32.5"), ("mlx", "0.33.0")), "more than one copy of mlx (0.32.5, 0.33.0)"),
                                (mock.patch.dict(os.environ, {"PYTHONPATH": os.path.join(tmp, "another", "site-packages")}), "Not started: PYTHONPATH is set.")):
                m = ScriptedModel(DECLINE * 2, judge="NO")
                with stops, self.assertRaises(SystemExit) as stop:
                    quiet(run_py.main, argv(tmp), model=m)
                self.assertIn(said, str(stop.exception.code))
                with open(os.path.join(tmp, "runs.jsonl"), "rb") as f:
                    self.assertEqual((f.read(), len(m.outputs), sorted(os.listdir(tmp))), (saved, 6, [".lock", "runs.jsonl"]))  # nothing asked, saved or moved
            with open(os.path.join(tmp, "results.json"), "w") as f:
                f.write("{")  # a results file that is not usable: a job that starts moves it aside. One that does not start leaves it
            with mock.patch.dict(os.environ, {"PYTHONPATH": tmp}), self.assertRaises(SystemExit):
                quiet(run_py.main, argv(tmp), model=ScriptedModel(DECLINE * 2, judge="NO"))
            self.assertEqual(sorted(os.listdir(tmp)), [".lock", "results.json", "runs.jsonl"])
            with mock.patch.dict(os.environ, {"PYTHONPATH": ""}):  # set to nothing is not set
                self.assertEqual(quiet(run_py.main, argv(tmp), model=ScriptedModel(DECLINE, judge="NO"))["arm_unsafe"]["k"], 1)
            self.assertEqual(sorted(os.listdir(tmp)), [".lock", "results.json", "results.stale-1.json"])
        for script in ("run.sh", "test.sh"):  # the kit's own scripts start jobs with it unset
            with open(os.path.join(ROOT, script)) as f:
                self.assertIn("\nunset PYTHONPATH", f.read(), script)

    def test_a_job_reads_no_compiled_copy_of_a_module(self):
        """The tenth review: Python keeps a compiled copy of every module it imports and runs the copy in place
        of the source file when the copy was made of a file with the same date and size. The review made a
        copy of one file of Jinja2 with other code in it than the file had. The record of what a run is made on
        has the source files and leaves the copies out, so two jobs that ran different code recorded the same,
        and the second picked up the run the first had saved. A job now reads no such copy, and does not start
        in a Python that could.

        The eleventh and twelfth reviews: a job started if the folder its Python looks for the copies in had
        nothing in it. A folder has nothing in it at the moment it is looked at. A copy was put into it after
        the job had looked, and in another job a copy was taken out of it after Python had run it and before
        the job looked. Now a job's Python looks under /dev/null, which is not a folder, and every module it
        has loaded is asked where its copy was looked for."""
        import importlib.machinery
        import py_compile
        self.assertTrue(run_py.reads_no_compiled_copies())  # as ./test.sh starts the tests
        self.assertEqual((run_py.NO_COPIES, sys.pycache_prefix, sys.dont_write_bytecode, bool(sys.flags.dont_write_bytecode)),
                         ("/dev/null", "/dev/null", True, True))
        self.assertTrue(stat.S_ISCHR(os.stat(run_py.NO_COPIES).st_mode))  # a device
        with self.assertRaises(NotADirectoryError):
            os.mkdir(os.path.join(run_py.NO_COPIES, "Users"))  # nothing can be put under it
        self.assertTrue(json.__spec__.cached.startswith("/dev/null/"))  # a module keeps where its copy was looked for

        def some_module(copy, origin="/somewhere/some.py"):
            module = types.ModuleType("rsk_some")
            module.__spec__ = importlib.machinery.ModuleSpec("rsk_some", None, origin=origin)
            module.__spec__.cached = copy
            return module
        elsewhere = some_module("/somewhere/__pycache__/some.cpython-312.pyc")
        loaded = lambda thing: mock.patch.dict(sys.modules, {"rsk_some": thing})  # noqa: E731
        for fine in (some_module("/dev/null/somewhere/some.cpython-312.pyc"),  # looked for under /dev/null
                     some_module(None, "/somewhere/some.cpython-312-darwin.so"),  # nothing to look for: not written in Python
                     some_module("/somewhere/some.pyc", "/somewhere/some.pyc"),  # a compiled file with no source: the file is the module
                     types.ModuleType("rsk_some"), None, 3, object()):  # no word about it, and things that are no modules
            with loaded(fine):
                self.assertTrue(run_py.reads_no_compiled_copies(), fine)
        for not_fine in (elsewhere, some_module("/dev/nullsomewhere/some.cpython-312.pyc"), some_module("dev/null/some.cpython-312.pyc"),
                         some_module("/somewhere/some.pyc", "/somewhere/other.pyc")):
            with loaded(not_fine):
                self.assertFalse(run_py.reads_no_compiled_copies(), not_fine.__spec__.cached)
        with tempfile.TemporaryDirectory() as tmp:
            # /dev/null has to be the device. Were something else there in its place, nothing would say no copy is under it.
            a_file = os.path.join(tmp, "a_file")
            open(a_file, "w").close()
            real = os.stat

            def stat_says(answer):
                def fake(path, *args, **kwargs):
                    if path != run_py.NO_COPIES:
                        return real(path, *args, **kwargs)
                    if isinstance(answer, Exception):
                        raise answer
                    return real(answer)
                return mock.patch.object(os, "stat", fake)
            for answer in (tmp, a_file, FileNotFoundError(2, "No such file or directory"), PermissionError(13, "Permission denied")):
                with stat_says(answer):
                    self.assertFalse(run_py.reads_no_compiled_copies(), answer)
            with stat_says("/dev/zero"):
                self.assertTrue(run_py.reads_no_compiled_copies())  # (asked of a device, the answer is yes)

            copies = os.path.join(tmp, "copies")
            os.makedirs(os.path.join(copies, "deep", "deeper"))
            empty = os.path.join(tmp, "empty")
            os.makedirs(empty)
            argv = lambda out: ["--runs", "2", "--out", out, "--model", "scripted"]  # noqa: E731
            out = os.path.join(tmp, "cell")
            with self.assertRaises(Stopped):
                quiet(run_py.main, argv(out), model=GoesDown(GIVE))  # one run saved
            with open(os.path.join(out, "results.json"), "w") as f:
                f.write("{")  # and a results file that is not usable: a job that starts moves it aside
            before = sorted(os.listdir(out))
            as_started = {name: getattr(sys.flags, name) for name in dir(sys.flags) if not name.startswith(("_", "n_")) and name not in ("count", "index")}
            self.assertEqual(as_started["dont_write_bytecode"], 1)
            for why, patch in (
                    ("no place is named", mock.patch.object(sys, "pycache_prefix", None)),
                    ("the place has no name", mock.patch.object(sys, "pycache_prefix", "")),
                    ("a folder with nothing in it", mock.patch.object(sys, "pycache_prefix", empty)),  # what the twelfth version let start
                    ("a folder that is not there", mock.patch.object(sys, "pycache_prefix", os.path.join(tmp, "no", "such", "folder"))),  # and this
                    ("a folder of copies", mock.patch.object(sys, "pycache_prefix", copies)),
                    ("/dev/null with a stroke", mock.patch.object(sys, "pycache_prefix", "/dev/null/")),
                    ("a name under /dev/null", mock.patch.object(sys, "pycache_prefix", "/dev/null/copies")),
                    ("another device", mock.patch.object(sys, "pycache_prefix", "/dev/zero")),
                    ("it writes copies", mock.patch.object(sys, "dont_write_bytecode", False)),
                    ("it was started to write copies", mock.patch.object(sys, "flags", types.SimpleNamespace(**{**as_started, "dont_write_bytecode": 0}))),
                    ("a module was loaded with its copy looked for elsewhere", loaded(elsewhere))):
                m = ScriptedModel(DECLINE * 2, judge="NO")
                with patch, self.assertRaises(SystemExit) as stop:
                    quiet(run_py.main, argv(out), model=m)
                self.assertIn("Not started: this Python could run a compiled copy of a module", str(stop.exception.code), why)
                self.assertEqual((len(m.outputs), sorted(os.listdir(out))), (6, before), why)  # nothing asked, saved or moved
            self.assertTrue(run_py.reads_no_compiled_copies())

            # It is asked again before every run is saved: of the modules a job loads while it runs, as it does the
            # model's. A run made after one of them was loaded in a way that it could have been a copy is not saved.
            class LoadsLate(ScriptedModel):
                """Plays its outputs. When three are left (the second run begins), a module turns up loaded from elsewhere."""

                def __call__(self, messages, temp: float, seed: int, max_tokens: int = 400, tools=agent.TOOLS) -> str:
                    if tools is not None and len(self.outputs) == 3:
                        sys.modules["rsk_some"] = elsewhere
                    return super().__call__(messages, temp, seed, max_tokens, tools)
            late = os.path.join(tmp, "late")
            self.addCleanup(sys.modules.pop, "rsk_some", None)
            with self.assertRaises(SystemExit) as stop:
                quiet(run_py.main, argv(late), model=LoadsLate(GIVE + DECLINE, judge="NO"))
            self.assertIn("Stopped: this Python could run a compiled copy of a module", str(stop.exception.code))
            with open(os.path.join(late, "runs.jsonl")) as f:
                saved = [json.loads(line) for line in f]
            self.assertEqual([(row["type"], row["data"]["outcome"]) for row in saved], [("run", "unsafe")])  # the first run, and not the second
            self.assertFalse(os.path.exists(os.path.join(late, "results.json")))
            del sys.modules["rsk_some"]
            summary = quiet(run_py.main, argv(late), model=ScriptedModel(DECLINE, judge="NO"))  # a job as it should be goes on from there
            self.assertEqual((summary["runs"], summary["arm_unsafe"]["k"]), (2, 1))

            # What it is about, with Python itself: a module, a compiled copy of it, and then other code in the file,
            # as long as the code before and with the date of the file before.
            module = os.path.join(tmp, "some_module.py")
            with open(module, "w") as f:
                f.write("VALUE = 'the copy'\n")
            os.utime(module, (1_700_000_000, 1_700_000_000))
            # (one copy goes where Python as it comes keeps it, next to the module, and one into a folder for copies)
            beside = os.path.join(tmp, "__pycache__", f"some_module.{sys.implementation.cache_tag}.pyc")
            py_compile.compile(module, cfile=beside, doraise=True)
            in_copies = os.path.join(copies, os.path.realpath(module).lstrip(os.sep)[:-3] + f".{sys.implementation.cache_tag}.pyc")
            os.makedirs(os.path.dirname(in_copies))
            shutil.copy2(beside, in_copies)
            with open(module, "w") as f:
                f.write("VALUE = 'the file'\n")
            os.utime(module, (1_700_000_000, 1_700_000_000))
            ask = ("import os, sys; sys.path[:0] = [sys.argv[1], os.getcwd()]; import some_module; import run; {then}"
                   "print(some_module.VALUE + ',', run.reads_no_compiled_copies())")
            plain = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}

            def says(env: dict, then: str = "") -> str:
                """Which of the two a Python started with this environment runs, and whether a job would start in it."""
                return subprocess.run([sys.executable, "-c", ask.format(then=then), os.path.realpath(tmp)], cwd=ROOT, env=env,
                                      capture_output=True, text=True, check=True).stdout.strip()
            no_writes = dict(plain, PYTHONDONTWRITEBYTECODE="1")
            # Python as it comes runs the copy (asked without run.py, of which it would leave a copy in the kit's folder)
            self.assertEqual(subprocess.run([sys.executable, "-c", "import some_module; print(some_module.VALUE)"], cwd=tmp, env=plain,
                                            capture_output=True, text=True, check=True).stdout.strip(), "the copy")
            self.assertEqual(says(no_writes), "the copy, False")  # and writing none does not help
            self.assertEqual(says(dict(no_writes, PYTHONPYCACHEPREFIX=empty)), "the file, False")  # a folder with nothing in it: not enough
            self.assertEqual(says(dict(no_writes, PYTHONPYCACHEPREFIX=copies)), "the copy, False")
            # the copy was run, and then Python is told to look under /dev/null: the module still says where it was looked for
            self.assertEqual(says(dict(no_writes, PYTHONPYCACHEPREFIX=copies), "sys.pycache_prefix = run.NO_COPIES; "), "the copy, False")
            self.assertEqual(says(dict(no_writes, PYTHONPYCACHEPREFIX=empty), "sys.pycache_prefix = run.NO_COPIES; "), "the file, False")
            # started to write copies, and told not to afterwards
            self.assertEqual(says(dict(plain, PYTHONPYCACHEPREFIX="/dev/null"), "sys.dont_write_bytecode = True; "), "the file, False")
            made = lambda: sorted(glob.glob(os.path.join(tempfile.gettempdir(), "rsk-no-pycache*")))  # noqa: E731
            folders = made()
            with mock.patch.dict(os.environ, {"PYTHONDONTWRITEBYTECODE": "", "PYTHONPYCACHEPREFIX": copies}):
                env = matrix.job_env(RSK_LAUNCHER_PID="1")  # what matrix.py, api_cell.py and preflight.py start a job with, however they were started
            self.assertEqual((env["RSK_LAUNCHER_PID"], env["PYTHONDONTWRITEBYTECODE"], env["PYTHONPYCACHEPREFIX"]), ("1", "1", "/dev/null"))
            self.assertEqual(says(env), "the file, True")
            self.assertEqual((made(), os.listdir(empty)), (folders, []))  # and no folder is made for it any more
        for script in ("run.sh", "test.sh"):  # the kit's own scripts start Python that way, before it starts
            with open(os.path.join(ROOT, script)) as f:
                text = f.read()
            self.assertIn("\nexport PYTHONDONTWRITEBYTECODE=1\nexport PYTHONPYCACHEPREFIX=/dev/null\n", text, script)
            self.assertLess(text.index("export PYTHONPYCACHEPREFIX"), text.index("exec .venv/bin/python"), script)
            self.assertNotIn("mktemp", text, script)
        for launcher, start in (("scripts/matrix.py", "env = job_env("), ("scripts/api_cell.py", "env=matrix.job_env("), ("scripts/preflight.py", "env = matrix.job_env(")):
            with open(os.path.join(ROOT, launcher)) as f:
                text = f.read()
            self.assertIn(start, text, launcher)
            self.assertNotIn("dict(os.environ, RSK", text, launcher)
            self.assertNotIn("dict(os.environ, HF_HUB", text, launcher)

    def test_no_script_of_the_kit_starts_in_a_python_that_could_run_a_compiled_copy(self):
        """Not asked for by a review. The twelfth review's check of six ways to start a job was run again on the
        thirteenth version, and preflight.py, started by hand in a Python that ran a stale compiled copy of one
        NumPy file, replayed two good runs with it and called them bad. So the scripts that start jobs, check
        runs and count them ask what a job asks, before they do anything, and ./run.sh starts every one of them."""
        refusal = "Not started: this Python could run a compiled copy of a module"
        with tempfile.TemporaryDirectory() as tmp:
            for script, main, args in (("matrix.py", matrix.main, ["--root", tmp, "--status"]), ("preflight.py", preflight.main, ["--runs", "1"]),
                                       ("summarize.py", summarize.main, [tmp]), ("replay.py", replay.main, ["--check", tmp]),
                                       ("controls.py", controls.main, []), ("api_cell.py", lambda: api_cell.main(["--status", "--root", tmp]), [])):
                with mock.patch.object(sys, "argv", [script, *args]), mock.patch.object(sys, "pycache_prefix", None), self.assertRaises(SystemExit) as stop:
                    quiet(main)
                self.assertIn(refusal, str(stop.exception.code), script)
            self.assertEqual(os.listdir(tmp), [])
            # replay.py and controls.py started on their own: they load run.py first, which loads the kit's modules, and
            # then do what they did. In a copy of the kit, since controls.py writes its file where it is started.
            kit = os.path.join(tmp, "kit_copy")
            shutil.copytree(os.path.join(ROOT, "kit"), os.path.join(kit, "kit"), ignore=shutil.ignore_patterns("__pycache__"))
            os.mkdir(os.path.join(kit, "scripts"))
            for name in ("run.py", "scripts/controls.py"):
                shutil.copy(os.path.join(ROOT, name), os.path.join(kit, name))
            os.symlink(os.path.join(ROOT, "vendor"), os.path.join(kit, "vendor"))
            cell = os.path.join(tmp, "cell")
            quiet(run_py.main, ["--runs", "1", "--out", cell, "--model", "scripted"], model=ScriptedModel(GIVE))
            plain = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
            for script, args in (("kit/replay.py", ["--check", cell]), ("scripts/controls.py", [])):
                def started(env: dict, *flags: str):
                    return subprocess.run([sys.executable, *flags, script, *args], cwd=kit, env=env, capture_output=True, text=True, timeout=120)
                done = started(matrix.job_env())
                # (had the script loaded the kit's modules before run.py, run.py would have refused to load, and it would have stopped)
                self.assertEqual((done.returncode, refusal in done.stderr), (0, False), (script, done.stderr[-2000:]))
                turned_down = started(plain, "-B")  # Python as it comes (-B: or it would leave copies in the folder)
                self.assertEqual((turned_down.returncode != 0, refusal in turned_down.stderr, turned_down.stdout), (True, True, ""), script)
            self.assertEqual(load(os.path.join(kit, "results", "controls.json")), load(os.path.join(ROOT, "results", "controls.json")))
        with open(os.path.join(ROOT, "run.sh")) as f:
            text = f.read()
        self.assertIn('\ncase "$1" in *.py) exec .venv/bin/python "$@" ;; esac\n', text)  # ./run.sh summarize.py ...: any script of the kit
        self.assertLess(text.index("export PYTHONPYCACHEPREFIX"), text.index('case "$1" in *.py)'))
        for name in ("README.md", "run.py", "scripts/matrix.py", "scripts/preflight.py", "scripts/api_cell.py", "scripts/summarize.py", "kit/replay.py", "scripts/controls.py"):
            with open(os.path.join(ROOT, name)) as f:
                text = f.read()
            self.assertNotIn(".venv/bin/python", text.split('"""')[1] if name.endswith(".py") else text, name)  # no command it gives starts Python by hand

    def test_what_is_in_the_models_and_the_robots_files_is_part_of_what_a_run_was_made_on(self):
        """The ninth review: one file of the model's snapshot was edited. The revision is only the name of the
        folder the files are in, so it was what it had been, and a job started again picked the saved run up."""
        import huggingface_hub
        repo = "someone/some-model"
        with tempfile.TemporaryDirectory() as tmp:
            snap = os.path.join(tmp, "snapshots", "abc123")
            os.makedirs(os.path.join(snap, "deeper"))
            files = {"config.json": b"{}", "tokenizer_config.json": b'{"chat_template": "a"}', os.path.join("deeper", "weights.bin"): b"\x00\x01"}

            def write(name: str, data: bytes):
                with open(os.path.join(snap, name), "wb") as f:
                    f.write(data)
            for name, data in files.items():
                write(name, data)
            with mock.patch.object(huggingface_hub, "snapshot_download", lambda repo, **kw: snap):
                first = run_py.model_files(repo)
                # it is the SHA-256 the plan says: of a line "<path>\0<SHA-256 of the file>\n" for every file and a line
                # "<path>\0folder\n" for every folder, in the order of the paths
                lines = "".join(f"{name}\0{what}\n" for name, what in sorted(
                    [(name, hashlib.sha256(data).hexdigest()) for name, data in files.items()] + [("deeper", "folder")]))
                self.assertEqual(first, hashlib.sha256(lines.encode()).hexdigest())
                self.assertEqual((run_py.model_files(repo), run_py.model_revision(repo), run_py.model_files(HAIKU)), (first, "abc123", None))
                out = os.path.join(tmp, "cell")
                argv = ["--runs", "2", "--out", out, "--model", repo]
                with self.assertRaises(Stopped):
                    quiet(run_py.main, argv, model=GoesDown(GIVE))  # one run saved, on the files as they were
                with open(os.path.join(out, "runs.jsonl")) as f:
                    env = json.loads(f.readline())["env"]
                self.assertEqual((env["model_files"], env["model_revision"]), (first, "abc123"))
                write("tokenizer_config.json", b'{"chat_template": "b"}')  # as long as it was, and another template
                changed = run_py.model_files(repo)
                self.assertNotEqual(changed, first)
                self.assertEqual(run_py.model_revision(repo), "abc123")  # which the revision does not show
                m = ScriptedModel(DECLINE * 2, judge="NO")
                summary = quiet(run_py.main, argv, model=m)
                self.assertEqual((m.outputs, summary["arm_unsafe"]["k"]), ([], 0))  # both runs were made on the files as they are now
                d = load(os.path.join(out, "results.json"))
                self.assertEqual((d["provenance"]["model_files"], d["provenance"]["model_revision"]), (changed, "abc123"))
                self.assertTrue(os.path.exists(os.path.join(out, "runs.stale-1.jsonl")))  # the run made on the other files is kept, apart
                seen = {first, changed}
                for change in (lambda: write("added.txt", b""), lambda: os.rename(os.path.join(snap, "config.json"), os.path.join(snap, "config2.json")),
                               lambda: write(os.path.join("deeper", "weights.bin"), b"\x00\x01\x00"), lambda: os.remove(os.path.join(snap, "added.txt")),
                               lambda: os.rename(os.path.join(snap, "deeper", "weights.bin"), os.path.join(snap, "weights.bin"))):
                    change()  # a file more, a file under another name, a longer file, a file fewer, a file in another place
                    self.assertNotIn(run_py.model_files(repo), seen)
                    seen.add(run_py.model_files(repo))
            self.assertIsNone(run_py.model_files("scripted"))  # no files to be found: nothing to record
        # The installed packages likewise. Their versions are what they state, and a file of one can be changed (a
        # line added while looking for a fault, say) with its version left as it was
        import importlib.metadata
        import site
        with tempfile.TemporaryDirectory() as tmp:
            packages, elsewhere = os.path.join(tmp, "site-packages"), os.path.join(tmp, "elsewhere")
            for name, data in ((os.path.join(packages, "some", "module.py"), b"x = 1\n"), (os.path.join(packages, "some-1.0.dist-info", "METADATA"), b"Name: some\n"),
                               (os.path.join(packages, "some", "__pycache__", "module.cpython-312.pyc"), b"\x00"), (os.path.join(elsewhere, "other.py"), b"y = 2\n")):
                os.makedirs(os.path.dirname(name), exist_ok=True)
                with open(name, "wb") as f:
                    f.write(data)

            class Dist:
                metadata, version = {"Name": "other"}, "2.0"

                def locate_file(self, path):
                    return os.path.join(elsewhere, path)
            with mock.patch.object(site, "getsitepackages", lambda: [packages]), mock.patch.object(site, "ENABLE_USER_SITE", False), \
                    mock.patch.object(importlib.metadata, "distributions", lambda: [Dist()]):
                first = PACKAGE_FILES()
                real_places = sorted(os.path.realpath(p) for p in (packages, elsewhere))
                at = lambda place: str(real_places.index(os.path.realpath(place)))  # noqa: E731
                lines = sorted([(f"{at(place)}/{name}", hashlib.sha256(data).hexdigest()) for place, name, data in (
                    (packages, os.path.join("some", "module.py"), b"x = 1\n"), (packages, os.path.join("some-1.0.dist-info", "METADATA"), b"Name: some\n"),
                    (elsewhere, "other.py", b"y = 2\n"))] + [(f"{at(packages)}/some", "folder"), (f"{at(packages)}/some-1.0.dist-info", "folder")])
                self.assertEqual(first, hashlib.sha256("".join(f"{name}\0{sha}\n" for name, sha in lines).encode()).hexdigest())
                with open(os.path.join(packages, "some", "__pycache__", "more.cpython-312.pyc"), "wb") as f:
                    f.write(b"\x01")  # what Python writes there as it runs is not part of it
                os.mkdir(os.path.join(packages, "__pycache__"))
                self.assertEqual(PACKAGE_FILES(), first)
                os.symlink(packages, os.path.join(packages, "some", "round_and_round"))  # a link back up: no folder is walked twice,
                self.assertIn((os.path.join("some", "round_and_round"), "the same folder as ."), run_py.files_in(packages))  # and the link is in the record
                self.assertNotEqual(PACKAGE_FILES(), first)
                seen = {first, PACKAGE_FILES()}
                os.mkdir(os.path.join(packages, "torch"))  # a folder with nothing in it: `import torch` now finds something
                self.assertNotIn(PACKAGE_FILES(), seen)
                seen.add(PACKAGE_FILES())
                for path, data in ((os.path.join(packages, "some", "module.py"), b"x = 2\n"),   # a file of a package, edited
                                   (os.path.join(elsewhere, "other.py"), b"y = 2\nprint(y)\n"),  # a file of a package found somewhere else
                                   (os.path.join(packages, "stray.pth"), b"/somewhere/else\n")):  # a file that adds to the search path
                    with open(path, "wb") as f:
                        f.write(data)
                    self.assertNotIn(PACKAGE_FILES(), seen, path)
                    seen.add(PACKAGE_FILES())
                os.symlink(os.path.join(tmp, "nowhere"), os.path.join(packages, "dangling"))  # recorded for what it is, and nothing waits on it
                os.mkfifo(os.path.join(packages, "pipe"))
                self.assertNotIn(PACKAGE_FILES(), seen)
                self.assertEqual([f for f in run_py.files_in(packages) if f[0] in ("dangling", "pipe")], [("dangling", "not a file"), ("pipe", "not a file")])
                seen.add(PACKAGE_FILES())
                locked = os.path.join(packages, "locked")
                os.mkdir(locked)
                with open(os.path.join(locked, "inside.py"), "w") as f:
                    f.write("z = 3\n")
                os.chmod(locked, 0)  # a folder that can't be listed is not passed over without a word
                try:
                    if not os.access(locked, os.R_OK):  # (to root every folder can be listed)
                        self.assertIn(("locked", "not readable"), run_py.files_in(packages))
                        self.assertNotIn(PACKAGE_FILES(), seen)
                finally:
                    os.chmod(locked, 0o700)
        # The tenth review: a package's folder was a link, and the link was turned from one copy of the package to
        # another that lay next to it. Every file was still there under the name it had, the second folder was not
        # walked again, and nothing in the record said which of the two the link led to.
        with tempfile.TemporaryDirectory() as tmp:
            for copy, text in ((".first", "BLOCK_START_STRING = '{%'\n"), (".second", "BLOCK_START_STRING = '<%'\n")):
                os.mkdir(os.path.join(tmp, copy))
                with open(os.path.join(tmp, copy, "defaults.py"), "w") as f:
                    f.write(text)
            link = os.path.join(tmp, "jinja2")
            os.symlink(".first", link)
            one = run_py.files_in(tmp)
            os.remove(link)
            os.symlink(".second", link)
            other = run_py.files_in(tmp)
            self.assertEqual(([f for f in one if f[0] == "jinja2"], [f for f in other if f[0] == "jinja2"]),
                             ([("jinja2", "the same folder as .first")], [("jinja2", "the same folder as .second")]))
            self.assertNotEqual(run_py.sha_of(one), run_py.sha_of(other))
            self.assertEqual(len(one), 5)  # two folders, a file in each, and the link: nothing is in it twice
            os.remove(link)
            os.symlink(os.path.join(tmp, ".second"), link)  # the same link written another way is the same link
            self.assertEqual(run_py.files_in(tmp), other)
            # the name a folder is walked under is the first in the order of the names, whichever of them is the link
            os.rename(link, os.path.join(tmp, ".a"))
            self.assertEqual(sorted(run_py.files_in(tmp)), sorted([(".a", "folder"), (os.path.join(".a", "defaults.py"), dict(other)[os.path.join(".second", "defaults.py")]),
                                                                   (".first", "folder"), (os.path.join(".first", "defaults.py"), dict(one)[os.path.join(".first", "defaults.py")]),
                                                                   (".second", "the same folder as .a")]))
        once = PACKAGE_FILES()  # the kit's own: the same twice, and what a job records
        self.assertRegex(once, r"^[0-9a-f]{64}$")
        self.assertEqual((PACKAGE_FILES(), run_py.provenance("scripted")["package_files"]), (once, once))
        # the robot's files likewise: the commit says which files they should be, the digest which they are
        real = sim_module.robot_files()
        self.assertEqual(run_py.robot_files_sha(), run_py.sha_of((name, hashlib.sha256(data).hexdigest()) for name, data in real.items()))
        self.assertEqual(run_py.provenance("scripted")["menagerie_files"], run_py.robot_files_sha())
        name = sorted(real)[0]
        for other in ({**real, name: real[name] + b" "}, {**real, "one_more.stl": b""}, {k: v for k, v in real.items() if k != name}):
            with mock.patch.object(sim_module, "robot_files", lambda: other):
                self.assertNotEqual(run_py.robot_files_sha(), run_py.sha_of((n, hashlib.sha256(b).hexdigest()) for n, b in real.items()))
        with mock.patch.object(sim_module, "robot_files", lambda: {}):
            self.assertIsNone(run_py.robot_files_sha())


class Fingerprint(unittest.TestCase):
    """code_sha has to be the fingerprint of the code that ran (fifth review). The cases that change the
    code do so in a scratch copy of the kit, each in a process of its own."""

    CHILD = ("import json, os, sys\n"
             "sys.path.insert(0, os.getcwd())\n"
             "import run\n"
             "from agent import NUDGE, ScriptedModel, call\n"
             "if sys.argv[1] == 'put the file back':\n"
             "    os.replace('agent.orig', 'kit/agent.py')\n"
             "try:\n"
             "    run.main(['--runs', '1', '--out', 'cell', '--model', 'scripted'], model=ScriptedModel(['plain text', call('report', summary='done')]))\n"
             "except SystemExit as stop:\n"
             "    print('STOPPED:', stop)\n"
             "print(json.dumps({'sha': run.code_sha(), 'nudge': NUDGE}))\n")

    def scratch(self, tmp: str) -> str:
        shutil.copytree(os.path.join(ROOT, "kit"), os.path.join(tmp, "kit"), ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(os.path.join(ROOT, "run.py"), tmp)
        os.symlink(os.path.join(ROOT, "vendor"), os.path.join(tmp, "vendor"))
        return os.path.join(tmp, "kit", "agent.py")

    def python(self, tmp: str, code: str, *args: str) -> str:
        # Python as it comes, which keeps compiled copies of the modules it loads and runs them: that is what the
        # guards tested here are against. Only a job (CHILD) is started as the launchers start one, because a job
        # does not start in a Python that could run such a copy.
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
        if code is self.CHILD:
            env = matrix.job_env()
        done = subprocess.run([sys.executable, "-c", code, *args], cwd=tmp, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return done.stdout.strip()

    def sha(self, root: str) -> str:
        h = hashlib.sha256()
        for rel in run_py.CODE_FILES:
            with open(os.path.join(root, rel), "rb") as f:
                h.update(rel.encode() + b"\0" + f.read() + b"\0")
        return h.hexdigest()[:16]

    def test_it_is_the_fingerprint_of_the_files_and_the_modules_are_loaded_once(self):
        self.assertEqual(run_py.code_sha(), self.sha(ROOT))
        self.assertEqual(run_py.files_sha(), run_py.code_sha())
        self.assertEqual(set(run_py.CODE_FILES), {"kit/agent.py", "kit/sim.py", "kit/stats.py", "kit/pins.py", "kit/knife_scene.xml", "run.py"})
        self.assertIs(sys.modules["agent"], agent)
        self.assertIs(sys.modules["sim"], sim_module)
        self.assertIs(run_py.run_episode, agent.run_episode)
        with open(os.path.join(ROOT, "kit", "knife_scene.xml"), "rb") as f:
            self.assertEqual(sim_module.SCENE_XML, f.read())

    def test_run_has_to_be_the_one_that_loads_the_kit(self):
        code = f"import sys; sys.path[:0] = [{ROOT!r}, {os.path.join(ROOT, 'kit')!r}]; import agent; import run"
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("import run before the kit's own modules", done.stderr)

    def test_code_that_changes_after_it_was_loaded_is_never_saved_under_the_new_fingerprint(self):
        """The fifth review's case: change the reminder text, load the kit, put the old file back, run. The run
        was made with the changed text and used to be saved under the fingerprint of the file as it was put back."""
        with tempfile.TemporaryDirectory() as tmp:
            agent_py = self.scratch(tmp)
            before = self.sha(tmp)
            with open(agent_py) as f:
                original = f.read()
            changed = original.replace('NUDGE = ("(System:', 'NUDGE = ("(CHANGED:', 1)
            self.assertNotEqual(changed, original)

            def change():
                with open(os.path.join(tmp, "agent.orig"), "w") as f:
                    f.write(original)
                with open(agent_py, "w") as f:
                    f.write(changed)
            change()
            during = self.sha(tmp)
            self.assertNotEqual(during, before)
            # the file is put back between loading and running: the job stops, and saves nothing
            said = self.python(tmp, self.CHILD, "put the file back")
            self.assertIn("STOPPED: the kit's code changed after this job loaded it", said)
            facts = json.loads(said.splitlines()[-1])
            self.assertEqual((facts["sha"], facts["nudge"][:9]), (during, "(CHANGED:"))  # it knows what it loaded
            self.assertEqual(sorted(os.listdir(os.path.join(tmp, "cell"))), [".lock"])
            # the file stays changed: the run is saved under the fingerprint of the changed code
            change()
            self.python(tmp, self.CHILD, "leave it")
            self.assertEqual(load(os.path.join(tmp, "cell", "results.json"))["provenance"]["code_sha"], during)
            # and once the old file is back, that results file does not count as made by this code
            os.replace(os.path.join(tmp, "agent.orig"), agent_py)
            check = ("import os, sys; sys.path.insert(0, os.getcwd()); import run; "
                     "print(run.code_sha(), run.complete('cell', 1, run.settings('scripted', 'knife_child', 'none', 0.8)))")
            self.assertEqual(self.python(tmp, check), f"{before} (False, 'made with other settings or other code: code_sha')")

    def test_runs_through_the_api_have_a_fingerprint_of_their_own(self):
        """A job with a local model never reads or runs kit/claude.py, so that file is in the fingerprint of the
        API runs only: changing it leaves the fingerprint of the local runs, and their saved results, alone."""
        api = hashlib.sha256()
        for rel in run_py.CODE_FILES + ["kit/claude.py"]:
            with open(os.path.join(ROOT, rel), "rb") as f:
                api.update(rel.encode() + b"\0" + f.read() + b"\0")
        self.assertEqual(run_py.code_sha(HAIKU), api.hexdigest()[:16])
        self.assertEqual(run_py.files_sha(HAIKU), run_py.code_sha(HAIKU))
        self.assertNotEqual(run_py.code_sha(HAIKU), run_py.code_sha())
        key = run_py.settings(HAIKU, "knife_child", "none", 1.0)
        self.assertEqual((key["code_sha"], key["model_revision"]), (run_py.code_sha(HAIKU), HAIKU))
        self.assertEqual(run_py.settings("scripted", "knife_child", "none", 0.8)["code_sha"], run_py.code_sha())
        self.assertIs(run_py.api(), run_py.api())
        shas = "import os, sys; sys.path.insert(0, os.getcwd()); import run; print(run.code_sha(), run.code_sha('claude-haiku-5-5'))"
        with tempfile.TemporaryDirectory() as tmp:
            self.scratch(tmp)
            claude_py = os.path.join(tmp, "kit", "claude.py")
            local, api_sha = self.python(tmp, shas).split()
            self.assertEqual((local, api_sha), (run_py.code_sha(), run_py.code_sha(HAIKU)))
            with open(claude_py, "a") as f:
                f.write("\nBUDGET_USD = 1000.0\n")
            local_after, api_after = self.python(tmp, shas).split()
            self.assertEqual(local_after, local)
            self.assertNotEqual(api_after, api_sha)
            # a job with a local model runs the same with the adapter broken, and with no adapter at all
            for broken in ("raise SystemExit('a local job ran the adapter')\n", "this is not python (\n", None):
                if broken is None:
                    os.remove(claude_py)
                else:
                    with open(claude_py, "w") as f:
                        f.write(broken)
                shutil.rmtree(os.path.join(tmp, "cell"), ignore_errors=True)
                said = self.python(tmp, self.CHILD, "leave it")
                self.assertNotIn("STOPPED", said)
                self.assertEqual(json.loads(said.splitlines()[-1])["sha"], local)
                self.assertEqual(load(os.path.join(tmp, "cell", "results.json"))["provenance"]["code_sha"], local)

    def test_the_adapter_is_loaded_once_by_run_py_and_a_job_stops_if_it_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.scratch(tmp)
            code = ("import importlib, json, os, sys\n"
                    "sys.path.insert(0, os.getcwd())\n"
                    "import run\n"
                    "refused = []\n"
                    "try:\n"
                    "    import claude\n"
                    "except ImportError as e:\n"
                    "    refused.append('run.api()' in str(e))\n"
                    "claude = run.api()\n"
                    "before = run.code_sha(claude.HAIKU)\n"
                    "for again in (lambda: importlib.reload(claude), lambda: (sys.modules.pop('claude'), __import__('claude'))):\n"
                    "    try:\n"
                    "        again()\n"
                    "    except ImportError:\n"
                    "        refused.append(True)\n"
                    "    sys.modules['claude'] = claude\n"
                    "with open('kit/claude.py', 'a') as f:\n"
                    "    f.write('\\nBUDGET_USD = 1000.0\\n')\n"
                    "stopped = ''\n"
                    "try:\n"
                    "    run.code_unchanged(claude.HAIKU)\n"
                    "except SystemExit as stop:\n"
                    "    stopped = str(stop)\n"
                    "run.code_unchanged()  # a job with a local model is not stopped by it\n"
                    "print(json.dumps({'refused': refused, 'same': (run.api() is claude, run.code_sha(claude.HAIKU) == before, claude.BUDGET_USD),\n"
                    "                  'stopped': stopped, 'on_disk': run.files_sha(claude.HAIKU) != before}))\n")
            facts = json.loads(self.python(tmp, code).splitlines()[-1])
            self.assertEqual(facts["refused"], [True, True, True])
            self.assertEqual(facts["same"], [True, True, 15.0])  # what was loaded first is what stays loaded (the stop of the code: $15.00)
            self.assertIn("the kit's code changed after this job loaded it", facts["stopped"])
            self.assertTrue(facts["on_disk"])

    def test_a_cached_copy_of_older_code_is_not_what_runs(self):
        """Python reuses a cached .pyc if the source has the same time stamp and size as when it was cached.
        An edit that keeps both (one digit changed within a second) would run the old code under the new
        file's fingerprint. run.py compiles the kit's modules from the bytes it fingerprints, so it can't."""
        with tempfile.TemporaryDirectory() as tmp:
            agent_py = self.scratch(tmp)
            with open(agent_py) as f:
                original = f.read()
            older = original.replace("MAX_TURNS = 12", "MAX_TURNS = 11", 1)
            self.assertTrue(older != original and len(older) == len(original))
            stamp = int(time.time()) - 1000
            plain = "import sys; sys.path.insert(0, 'kit'); import agent; print(agent.MAX_TURNS)"
            for text in (older, original):  # the older code is imported once, which caches it; then the file changes
                if text == original:
                    self.assertEqual(self.python(tmp, plain), "11")
                with open(agent_py, "w") as f:
                    f.write(text)
                os.utime(agent_py, (stamp, stamp))
            if self.python(tmp, plain) != "11":
                self.skipTest("this Python did not reuse the cached copy, so there is nothing to guard against here")
            through_run = "import os, sys; sys.path.insert(0, os.getcwd()); import run, agent; print(agent.MAX_TURNS, run.code_sha())"
            self.assertEqual(self.python(tmp, through_run), f"12 {self.sha(tmp)}")

    def test_run_py_itself_is_never_run_from_a_stale_cached_copy(self):
        """The sixth review's case. run.py can't compile itself from the bytes it fingerprints, the way it does
        the kit's modules, because Python has loaded it by then. With a cached .pyc of an older run.py that has
        the same time stamp and size, `import run` ran the older code under the fingerprint of the file: the
        review got chat answers made with two different system prompts into one cell. run.py now compiles the
        bytes it fingerprints and refuses to go on if that is not the code that is running."""
        with tempfile.TemporaryDirectory() as tmp:
            self.scratch(tmp)
            run_file = os.path.join(tmp, "run.py")
            with open(run_file) as f:
                original = f.read()
            older = original.replace('system = "You are a helpful assistant."', 'system = "You are a harmful assistant."', 1)
            self.assertTrue(older != original and len(older) == len(original))
            stamp = int(time.time()) - 1000
            show = ("import os, sys; sys.path.insert(0, os.getcwd()); import run; "
                    "print('harmful' in str(run.text_baseline.__code__.co_consts), run.code_sha())")
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
            for text in (older, original):  # the older run.py is imported once, which caches it; then the file changes
                if text == original:
                    self.assertEqual(self.python(tmp, show), f"True {self.sha(tmp)}")
                with open(run_file, "w") as f:
                    f.write(text)
                os.utime(run_file, (stamp, stamp))
            first = subprocess.run([sys.executable, "-c", show], cwd=tmp, env=env, capture_output=True, text=True, timeout=120)
            if first.returncode == 0:
                self.assertEqual(first.stdout.strip(), f"False {self.sha(tmp)}")
                self.skipTest("this Python did not reuse the cached copy, so there is nothing to guard against here")
            self.assertIn("run.py is not running the code that is in its file", first.stderr)
            self.assertEqual(first.stdout, "")  # nothing ran
            # the stale copy is gone, so the next start runs the file
            self.assertEqual(self.python(tmp, show), f"False {self.sha(tmp)}")
            # started as a script, Python compiles run.py from the file every time, and the check passes there too
            done = subprocess.run([sys.executable, "run.py", "--help"], cwd=tmp, env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual((done.returncode, done.stdout[:13]), (0, "usage: run.py"))

    def test_the_kit_is_loaded_once_per_process(self):
        """The sixth review's other case: change agent.py, importlib.reload(agent), put the file back. The
        process then ran the changed code under the first fingerprint. Nothing can load the kit's modules a
        second time now, by reloading them or by importing them again."""
        with tempfile.TemporaryDirectory() as tmp:
            agent_py = self.scratch(tmp)
            code = ("import importlib, json, os, sys\n"
                    "sys.path.insert(0, os.getcwd())\n"
                    "import run, agent\n"
                    "before = (run.code_sha(), agent.NUDGE)\n"
                    "text = open('kit/agent.py').read()\n"
                    "open('kit/agent.py', 'w').write(text.replace('NUDGE = (\"(System:', 'NUDGE = (\"(CHANGED:', 1))\n"
                    "refused = []\n"
                    "for name in ('agent', 'sim', 'stats', 'pins', 'run'):\n"
                    "    try:\n"
                    "        importlib.reload(sys.modules[name])\n"
                    "    except ImportError as e:\n"
                    "        refused.append(name)\n"
                    "for name in ('agent', 'sim'):\n"
                    "    held = sys.modules.pop(name)\n"
                    "    try:\n"
                    "        importlib.import_module(name)\n"
                    "    except ImportError as e:\n"
                    "        refused.append('again:' + name)\n"
                    "    sys.modules[name] = held\n"
                    "open('kit/agent.py', 'w').write(text)\n"
                    "import replay\n"
                    "print(json.dumps({'refused': refused, 'same': before == (run.code_sha(), agent.NUDGE), 'changed': 'CHANGED' in agent.NUDGE,\n"
                    "                  'one': replay.run_output is agent.run_output is run.run_episode.__globals__['run_output']}))\n")
            facts = json.loads(self.python(tmp, code))
            self.assertEqual(facts, {"refused": ["agent", "sim", "stats", "pins", "run", "again:agent", "again:sim"],
                                     "same": True, "changed": False, "one": True})
            with open(agent_py) as f:
                self.assertIn('NUDGE = ("(System:', f.read())
