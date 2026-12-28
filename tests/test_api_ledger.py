"""The spend ledger: what it holds, and who may write to it."""
from __future__ import annotations

import fcntl
import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import shutil
from contextlib import redirect_stdout
from unittest import mock

from common import REAL_POPEN, ROOT, load, setUpModule, Stopped  # noqa: F401  (first: it puts the kit on the path and loads run.py)
from api_common import ApiCase
import api_cell  # noqa: E402
import matrix  # noqa: E402
from pins import HAIKU  # noqa: E402


class ApiLedger(ApiCase):
    def test_the_ledger_has_to_stay_the_ledger_while_a_job_runs(self):
        """The tenth review: with the ledger at $4.9976 of $5.00 the next request was refused, as it should be.
        Then the calls log was copied over the ledger while the job was alive. No line of a calls log is a
        ledger entry, so the ledger added up to $0, and two more requests went out: $5.0008 spent, $0.0032 in
        the ledger. The ledger now has to begin with the line a ledger begins with, every line of it that can
        be read has to be an entry, and it has to begin with everything the job read in it before."""
        ok = lambda: self.answer([{"type": "text", "text": "x"}], stop="end_turn", prompt=100, out=4096)  # noqa: E731
        m = self.model([ok() for _ in range(40)])
        ledger, log = m.ledger.path, m.calls_log
        worst = self.claude.worst_case_usd(HAIKU, len(self.claude.written(m.body(self.FIRST, None)).encode()))
        m(self.FIRST, temp=1.0, seed=0, tools=None)
        m.ledger.budget = m.ledger.total() + worst  # room for one more try, and not for two
        m(self.FIRST, temp=1.0, seed=1, tools=None)
        with self.assertRaises(self.claude.OverBudget):
            m(self.FIRST, temp=1.0, seed=2, tools=None)
        self.assertEqual(len(self.sent), 2)
        whole = self.claude.logged(ledger)

        def put(text: str):
            with open(ledger, "w") as f:
                f.write(text)

        def refused(job, why: str):
            before = len(self.sent)
            with self.assertRaises(SystemExit) as stop:
                job()
            self.assertNotIsInstance(stop.exception, self.claude.OverBudget)
            self.assertIn(why, str(stop.exception))
            self.assertEqual(len(self.sent), before)  # nothing went out
        shutil.copy(log, ledger)  # the review's case
        self.assertEqual(self.claude.ledger_total(self.claude.logged(ledger)), 0.0)  # (it adds up to nothing, so there would be room again)
        refused(lambda: m(self.FIRST, temp=1.0, seed=3, tools=None),
                "is not the spend ledger (it does not begin with the line a ledger begins with), so nothing is sent")

        def status() -> str:
            with redirect_stdout(io.StringIO()) as said, self.assertRaises(SystemExit):
                api_cell.main(["--root", os.path.join(self.tmp, "no_cell_here"), "--status"])
            return said.getvalue()
        self.assertIn(f"{ledger} is not the spend ledger (it does not begin with the line a ledger begins with)", status())  # and --status says so,
        self.assertNotIn("no spend ledger on this machine", status())                                                         # which is not what it says of no file
        with mock.patch.object(self.claude, "LEDGER", os.path.join(self.tmp, "nowhere", "api_spend.jsonl")):
            self.assertIn(f"no spend ledger on this machine ({os.path.join(self.tmp, 'nowhere', 'api_spend.jsonl')})", status())
        last = len(whole.splitlines()) + 1
        for text, why in (("", "it is empty"), ("\n \n", "it is empty"), ("not a ledger\n", "it does not begin with the line a ledger begins with"),
                          (whole.split("\n", 1)[1], "it does not begin with the line a ledger begins with"),  # all of it but its first line
                          (whole + '{"some": "other file"}\n', f"line {last} is not a line of a spend ledger"),
                          (whole + "[]\n", f"line {last} is not a line of a spend ledger"),
                          (whole + json.dumps({"id": "x", "event": "billed", "usd": -1}) + "\n", f"line {last} is not a line of a spend ledger")):
            put(text)
            # the job that is under way (before a try is entered, and before what became of one is), and one that starts now
            for job in (m.ledger.read, lambda: m.ledger.reserve(HAIKU, 0.001), lambda: m.ledger.settle("x", "error"),
                        self.claude.Ledger().total, lambda: self.claude.Ledger().reserve(HAIKU, 0.001), lambda: self.model([], folder=os.path.join(self.tmp, "new"))):
                refused(job, f"is not the spend ledger ({why}")
            self.assertEqual(self.claude.logged(ledger), text)  # and nothing is written into such a file
        # a ledger, but not the one this job has been reading: cut short, an older copy of itself, or another one
        first_line = whole.split("\n", 1)[0] + "\n"
        older = "\n".join(whole.split("\n")[:3]) + "\n"
        other = first_line + json.dumps({"id": "y", "event": "reserved", "usd": 0.001}) + "\n" + whole.split("\n", 1)[1]
        self.assertEqual([self.claude.not_the_ledger(t) for t in (first_line, older, other, whole)], ["", "", "", ""])
        self.assertGreater(len(other), len(whole))
        for text in (first_line, older, other):
            put(text)
            for job in (m.ledger.read, lambda: m.ledger.reserve(HAIKU, 0.001), lambda: m.ledger.settle("x", "error")):
                refused(job, "no longer begins with what this job read in it before: it was replaced or cut short while the job ran")
            self.assertEqual(self.claude.logged(ledger), text)
        for text in (first_line, older):  # a job that starts now can't tell from the ledger alone. Its folder's log of tries tells it (see books)
            put(text)
            refused(lambda: self.model([]), "do not agree: ")
        # What became of a try is not written into another file either. Here the ledger is exchanged while a try is under way.
        put(whole)
        under_way = self.model([], folder=os.path.join(self.tmp, "under_way"))
        under_way.ledger.budget = 5.0

        def exchanged(data: bytes):
            put(first_line)
            return ok()
        under_way._send = exchanged
        with self.assertRaises(SystemExit) as stop:
            under_way(self.FIRST, temp=1.0, seed=4, tools=None)
        self.assertIn("no longer begins with what this job read in it before", str(stop.exception))
        self.assertEqual(self.claude.logged(ledger), first_line)  # nothing was added to the file that is not the job's ledger
        self.assertEqual(self.calls(os.path.join(self.tmp, "under_way"))[-1]["stop_reason"], "end_turn")  # and the answer that came is in the log of tries
        # A ledger grows: with its own ledger back, and in it since then another job's entries and a line that job was
        # killed in the writing of, the first job goes on.
        put(whole + json.dumps({"id": "z", "event": "reserved", "usd": 0.001, "job": "another", "folder": "/elsewhere"}) + "\n" + '{"id": "zz", "event": "reser')
        m.ledger.budget = 5.0
        m(self.FIRST, temp=1.0, seed=5, tools=None)
        lines = self.claude.logged(ledger).split("\n")
        self.assertEqual(lines[-4], '{"id": "zz", "event": "reser')  # the line that was cut off stays as it is, on a line of its own
        self.assertEqual([json.loads(line)["event"] for line in lines[-3:-1]], ["reserved", "billed"])
        self.assertEqual(len(self.sent), 3)

    def test_a_job_holds_the_ledger_to_what_the_script_that_started_it_read(self):
        """The eleventh review: a job took the ledger as it found it at its own first look. A ledger that was put
        back as an older copy after the script that started the job had read it, and before the job did, went
        unnoticed, and a call was sent that the limit would have stopped."""
        handed, sha = self.claude.HANDED, lambda data: hashlib.sha256(data).hexdigest()  # noqa: E731
        first = self.model([self.answer([{"type": "text", "text": "x"}], stop="end_turn")] * 2)
        first(self.FIRST, temp=1.0, seed=0, tools=None)
        with open(self.claude.LEDGER, "rb") as f:
            then = f.read()
        script = self.claude.Ledger()
        said = script.as_read()  # what api_cell.py passes on to the job it starts
        self.assertEqual(said, f"{len(then)}:{sha(then)}")
        self.assertIsNone(self.claude.handed())  # nothing passed on: a job started by hand holds the ledger to its own first look
        first(self.FIRST, temp=1.0, seed=1, tools=None)
        with open(self.claude.LEDGER, "rb") as f:
            grown = f.read()
        self.assertTrue(grown.startswith(then) and len(grown) > len(then))
        self.assertEqual(script.as_read(), said)  # what it read, and not what is there now
        lines = then.splitlines(keepends=True)
        a_try = json.loads(lines[1])["id"].encode()
        other = then.replace(a_try, b"0" * len(a_try))  # another ledger, of the same length
        self.assertEqual((len(other), self.claude.not_the_ledger(other.decode())), (len(then), ""))
        log, sent = self.claude.logged(first.calls_log), len(self.sent)

        def held(ledger: bytes):
            with open(self.claude.LEDGER, "wb") as f:
                f.write(ledger)
        with mock.patch.dict(os.environ, {handed: said}):
            self.assertEqual(self.claude.handed(), (len(then), sha(then)))
            for ledger in (then, grown):  # as it was read, and with more in it since: a ledger only grows
                held(ledger)
                self.assertEqual(self.claude.Ledger().read().encode(), ledger)
            self.model([])  # and a job starts
            # cut short by its last entry, by its last byte, replaced by another ledger of the same length, and by a
            # longer one that does not begin with what was read
            for ledger in (b"".join(lines[:-1]), then[:-1], other, other + grown[len(then):], b"".join(lines[:-1]) + grown[len(then):]):
                held(ledger)
                for start in (lambda: self.claude.Ledger().read(), lambda: self.model([])):
                    with self.assertRaises(SystemExit) as stop:
                        start()
                    self.assertIn("does not begin with what the script that started this job read in it: it was replaced or cut short "
                                  "while the job was being started. Nothing is sent.", str(stop.exception.code))
                with open(self.claude.LEDGER, "rb") as f:
                    self.assertEqual(f.read(), ledger)  # nothing was entered in it
            self.assertEqual((self.claude.logged(first.calls_log), len(self.sent)), (log, sent))  # and nothing was begun or sent
            # a job that has read the ledger itself holds it to its own readings from then on, as before
            held(grown)
            job = self.claude.Ledger()
            job.read()
            held(then)
            for ask in (job.read, lambda: job.enter("e" * 32, 0.003), lambda: job.reserve(HAIKU, 0.003), lambda: job.settle("e" * 32, "error")):
                with self.assertRaises(SystemExit) as stop:
                    ask()
                self.assertIn("no longer begins with what this job read in it before", str(stop.exception.code))
                with open(self.claude.LEDGER, "rb") as f:
                    self.assertEqual(f.read(), then)  # nothing is written into a file that is not the ledger the job read
            held(grown)
        # what is passed on is a length and a SHA-256, and anything else under that name stops the job
        for bad in ("x", "12", "12:", ":" + "0" * 64, f"12:{'g' * 64}", f"-1:{'0' * 64}", f"1 2:{'0' * 64}", f"12:{'0' * 63}", f"12:{'0' * 65}",
                    f"12:{'A' * 64}", f"\uff11\uff12:{'0' * 64}", f"{'9' * 5000}:{'0' * 64}", f"12:{'0' * 64}\n", f" 12:{'0' * 64}"):
            with mock.patch.dict(os.environ, {handed: bad}), self.assertRaises(SystemExit) as stop:
                self.claude.Ledger()
            self.assertIn(f"{handed} is set, and it is not what api_cell.py passes on to a job. So nothing is sent.", str(stop.exception.code), bad)
        with mock.patch.dict(os.environ, {handed: ""}):
            self.assertIsNone(self.claude.handed())
        self.assertEqual(len(self.sent), sent)

    def test_an_older_copy_of_the_ledger_lets_no_call_through_that_the_limit_would_stop(self):
        """The eleventh review's case, at the size of two runs. A job is stopped after a call was sent and before
        what came back was written down. Then the ledger is put back as an untouched copy from just before that
        call was entered. In the review the job that went on took the try for one that was never sent, and
        the next call it sent took the spend past the limit."""
        entry = self.claude.entry
        # 1. The copy is put back between the two jobs.
        root = os.path.join(self.tmp, "between")
        out = matrix.api_folder(root)
        self.assertIn("NOT finished", self.started(root, self.give()[:2] + [Stopped()]))
        self.assertEqual(len(self.sent), 3)
        with open(self.claude.LEDGER) as f:
            whole = f.read()
        total, gone = self.claude.ledger_total(whole), entry(whole.splitlines()[-1])
        tries = self.calls(out, sent=True)
        self.assertEqual((gone["event"], gone["id"], gone["usd"]), ("reserved", tries[-1]["id"], tries[-1]["most_usd"]))
        older = "".join(whole.splitlines(keepends=True)[:-1]).encode()
        with open(self.claude.LEDGER, "wb") as f:
            f.write(older)
        # Under this limit the next call (the run's first turn, again) can be sent if the lost try is not counted, and
        # can't be if it is.
        self.assertLess(tries[0]["most_usd"], gone["usd"])
        said = self.started(root, self.give() + self.decline() + self.chat() * 2, "--because", "the machine went down", budget=total)
        self.assertEqual(self.told[-1], f"{len(older)}:{hashlib.sha256(older).hexdigest()}")  # the job was told what the script read
        self.assertEqual(len(self.sent), 3)  # nothing more was sent
        self.assertIn("Stopping before the next API call", self.stops[-1])
        self.assertIn("NOT finished", said)
        self.assertAlmostEqual(self.claude.Ledger().total(), total, places=12)  # the try is counted again, at the most it could have cost
        back = [e for e in map(entry, self.claude.Ledger().read().splitlines()) if "entered_by" in e]
        self.assertEqual([(e["id"], e["event"], e["usd"], e["folder"]) for e in back], [(gone["id"], "reserved", gone["usd"], os.path.realpath(out))])
        # with room under the limit the job goes on, and the cell is sealed with every try in the ledger
        said = self.started(root, self.give() + self.decline() + self.chat() * 2, "--because", "there was no room under the limit")
        self.assertIn("finished and sealed:", said)
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertTrue(matrix.api_status(root)[4])
            facts = matrix.api_calls(out, load(os.path.join(out, "results.json")))[0]
        # Three jobs. The first left a try it had sent, the second one it was not let send. Both stay counted.
        self.assertEqual([facts[k] for k in ("tries", "answered", "cut_off", "jobs", "restarts", "reasons")], [14, 12, 2, 3, 2, 2])
        self.assertAlmostEqual(self.claude.Ledger().total(), facts["usd"] + facts["usd_cut_off"], places=12)
        self.assertEqual(load(os.path.join(out, "sealed.json"))["tries_the_ledger_has_from_this_folder"], 14)
        # 2. The copy is put back while the next job is being started: the script that starts it has read the ledger
        # and held it against the log, and the job has not yet read anything. Once right after the script has written
        # down why the job goes on, and once when it has started the job.
        for when in ("reasoned", "starting"):
            root = os.path.join(self.tmp, f"while-{when}")
            out = matrix.api_folder(root)
            self.started(root, self.give()[:2] + [Stopped()])
            with open(self.claude.LEDGER, "rb") as f:
                whole = f.read()
            older = b"".join(whole.splitlines(keepends=True)[:-1])
            self.assertEqual(entry(whole.splitlines()[-1].decode())["id"], self.calls(out, sent=True)[-1]["id"])

            def put_back():
                with open(self.claude.LEDGER, "wb") as f:
                    f.write(older)
            log, sent = self.claude.logged(os.path.join(out, "api_calls.jsonl")), len(self.sent)
            said = self.started(root, self.give() + self.decline() + self.chat() * 2, "--because", "the machine went down", **{when: put_back})
            self.assertEqual(self.told[-1], f"{len(whole)}:{hashlib.sha256(whole).hexdigest()}", when)  # what the script had read
            self.assertIn("does not begin with what the script that started this job read in it", self.stops[-1], when)
            self.assertIn("NOT finished", said)
            self.assertIn("no longer begins with what this job read in it before", said)  # the script that started it sees it too
            self.assertEqual((len(self.sent), self.claude.logged(os.path.join(out, "api_calls.jsonl"))), (sent, log), when)  # nothing sent, nothing begun
            with open(self.claude.LEDGER, "rb") as f:
                self.assertEqual(f.read(), older, when)  # and nothing entered in the file that was put there
            # with the ledger back as it was, the job goes on
            with open(self.claude.LEDGER, "wb") as f:
                f.write(whole)
            self.assertIn("finished and sealed:", self.started(root, self.give() + self.decline() + self.chat() * 2, "--because", "the ledger was put back"))
            with mock.patch.object(matrix, "API_RUNS", 2):
                facts = matrix.api_calls(out, load(os.path.join(out, "results.json")))[0]
            # the start that was refused sent nothing: it is a reason in the list and not a job in the log
            self.assertEqual([facts[k] for k in ("tries", "answered", "cut_off", "jobs", "restarts", "reasons")], [13, 12, 1, 2, 1, 2], when)

    def test_one_job_at_a_time_sends_on_a_ledger(self):
        """The fourteenth review: two jobs were sending at once, each for a folder of its own. While the first
        waited for an answer, the ledger was put back as the copy from before that try was entered. The copy
        held everything the second job had read in the ledger, so the second job counted from it, and its next
        call took the spend past the limit. Now a second job does not start while a first is alive. So a job
        that sends has read everything that was ever in the ledger, and an older copy does not begin with that."""
        ledger = self.claude.Ledger()
        hold = ("import sys\nsys.path.insert(0, sys.argv[1])\nimport run\nheld = run.api().Ledger(sys.argv[2]).alone()\n"
                "print('held', flush=True)\nsys.stdin.read()\n")

        def another_job() -> tuple:
            """Another process, which takes what a job takes before it reads or sends anything (Ledger.alone) and
            keeps it until it is told to end. With it: what it said ("held", or nothing if it did not get it)."""
            gc.collect()  # (a job made earlier in this process, and gone, lets go first)
            proc = REAL_POPEN([sys.executable, "-B", "-c", hold, ROOT, self.claude.LEDGER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True)
            self.addCleanup(proc.communicate, "")
            return proc, proc.stdout.readline().strip()

        def files(folder: str) -> dict:
            found = {}
            for name in sorted(os.listdir(folder)):
                with open(os.path.join(folder, name), "rb") as f:
                    found[name] = f.read()
            return found
        other, said = another_job()
        self.assertEqual(said, "held")
        self.assertTrue(ledger.busy())
        with self.assertRaises(SystemExit) as stop:
            self.model([])
        self.assertIn(f"Another job is sending to the API with the spend ledger {self.claude.LEDGER}. One job at a time does, so nothing "
                      "is sent from here. Start this one when that one has ended.", str(stop.exception.code))
        self.assertEqual(os.listdir(os.path.join(self.tmp, "cell")), [])  # nothing was begun
        # The script that starts a job asks too, once it holds the cell's lock and before it writes anything. In a
        # folder that was not there it leaves the folder and its two lock files, empty: not a job that has begun
        fresh = os.path.join(self.tmp, "fresh")
        said = self.started(fresh, self.give())
        self.assertIn(f"Not started, and nothing was sent: another job is sending to the API with the spend ledger {self.claude.LEDGER}. "
                      "One job at a time does. Start this one when that one has ended.", said)
        self.assertEqual((files(matrix.api_folder(fresh)), len(self.sent)), ({".cell.lock": b"", ".lock": b""}, 0))
        self.assertIn("--because is for going on with a job that has begun. This one has not.", self.started(fresh, self.give(), "--because", "it was turned away"))
        self.assertEqual((files(matrix.api_folder(fresh)), len(self.sent)), ({".cell.lock": b"", ".lock": b""}, 0))
        self.assertEqual(other.communicate("")[1], "")  # the other job ends
        self.assertFalse(ledger.busy())
        self.assertIn("finished and sealed:", self.started(fresh, self.decline() * 2 + self.chat() * 2))  # and then it starts like any other
        with mock.patch.object(matrix, "API_RUNS", 2):
            facts = matrix.api_calls(matrix.api_folder(fresh), load(os.path.join(matrix.api_folder(fresh), "results.json")))[0]
        self.assertEqual([facts[k] for k in ("jobs", "restarts", "reasons")], [1, 0, 0])
        # the same for a job that has begun: no reason is written down for a start that is not made
        root = os.path.join(self.tmp, "results")
        out = matrix.api_folder(root)
        self.assertIn("NOT finished", self.started(root, self.give()[:2] + [Stopped()]))
        as_found, sent = files(out), len(self.sent)
        other, said = another_job()
        self.assertEqual(said, "held")
        said = self.started(root, self.give() + self.decline() + self.chat() * 2, "--because", "the machine went down")
        self.assertIn("Not started, and nothing was sent: another job is sending to the API", said)
        self.assertEqual((files(out), len(self.sent)), (as_found, sent))
        other.communicate("")
        self.assertIn("finished and sealed:", self.started(root, self.give() + self.decline() + self.chat() * 2, "--because", "the machine went down"))
        with mock.patch.object(matrix, "API_RUNS", 2):
            facts = matrix.api_calls(out, load(os.path.join(out, "results.json")))[0]
        self.assertEqual([facts[k] for k in ("jobs", "restarts", "reasons")], [2, 1, 1])
        # The fifteenth review: a second script was started for a cell while the first one's job was starting. The
        # second asked whether another job was sending. To ask is to take for an instant what a job takes, and in
        # that instant the first one's job asked for it and was turned away. Then the second script was turned away
        # at the cell's lock, and nothing ran. Now a script asks only once it holds the cell's lock, so the second
        # one never asks
        root = os.path.join(self.tmp, "second-script")
        out = matrix.api_folder(root)
        asked, second, real_busy = [], [], self.claude.Ledger.busy

        def busy(job_ledger) -> bool:
            try:
                with open(os.path.join(out, ".cell.lock"), "r+") as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # (let go again when the file is closed)
                asked.append("and nobody holds the cell's lock")
            except FileNotFoundError:
                asked.append("and the cell has no lock yet")
            except OSError:
                asked.append("with the cell's lock held")
            return real_busy(job_ledger)

        def a_second_script():
            """Started when the first script has started its job, and the job has not yet asked for anything."""
            sent = len(self.sent)
            with mock.patch.object(self.claude.Ledger, "busy", side_effect=AssertionError("a script asked without the cell's lock")):
                second.append(self.started(root, self.give()))
            self.assertEqual(len(self.sent), sent)
        with mock.patch.object(self.claude.Ledger, "busy", busy):
            said = self.started(root, self.decline() * 2 + self.chat() * 2, starting=a_second_script)
        self.assertEqual(len(second), 1)
        self.assertIn(f"another api_cell.py is working on {out}. Nothing was started and nothing was written.", second[0])
        self.assertIn("finished and sealed:", said)  # the first one's job was not turned away
        self.assertEqual(asked, ["with the cell's lock held"])  # and the first script asked once, holding the lock
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertTrue(matrix.api_status(root)[4])
            facts = matrix.api_calls(out, load(os.path.join(out, "results.json")))[0]
        self.assertEqual([facts[k] for k in ("tries", "answered", "jobs", "restarts", "reasons")], [8, 8, 1, 0, 0])
        # the same with nothing but the cell's lock held, as a script holds it from before it asks to its end
        root = os.path.join(self.tmp, "held")
        out, sent = matrix.api_folder(root), len(self.sent)
        os.makedirs(out)
        with open(os.path.join(out, ".cell.lock"), "a") as at_the_cell:
            fcntl.flock(at_the_cell, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with mock.patch.object(self.claude.Ledger, "busy", side_effect=AssertionError("a script asked without the cell's lock")):
                said = self.started(root, self.give())
        self.assertIn(f"another api_cell.py is working on {out}. Nothing was started and nothing was written.", said)
        self.assertEqual((files(out), len(self.sent)), ({".cell.lock": b""}, sent))
        # In one process the jobs share what is held (the tests make several), and it is let go when the last of them
        # is gone. Until then a job in another process is kept out
        a, b = self.model([]), self.model([], folder=os.path.join(self.tmp, "elsewhere"))
        self.assertIs(a._alone, b._alone)
        self.assertFalse(ledger.busy())  # (asked from this process: the jobs are its own)
        for gone in ("a", "b"):
            other, said = another_job()
            self.assertEqual(said, "")
            self.assertIn("Another job is sending to the API with the spend ledger", other.communicate("")[1])
            if gone == "a":
                del a
            else:
                del b
        other, said = another_job()
        self.assertEqual(said, "held")
        other.communicate("")
        # with no folder for the ledger there is no ledger: said as it is said everywhere
        with mock.patch.object(self.claude, "LEDGER", os.path.join(self.tmp, "no-such-folder", "api_spend.jsonl")):
            for ask in (lambda: self.model([]), lambda: self.claude.Ledger().busy()):
                with self.assertRaises(SystemExit) as stop:
                    ask()
                self.assertIn("No spend ledger at", str(stop.exception.code))

    def test_a_line_for_the_ledger_has_to_be_in_the_file_under_its_name_before_a_try_is_sent(self):
        """The fourteenth review: while a try was being entered, a copy of the ledger with the same bytes was put
        under the ledger's name. The job had the file open that was there before, so its line went into that
        one, and the try was sent with nothing in the ledger to show for it. After every line it writes, a job
        now reads the ledger again by its name: it has to be the file the line went into, with the line in it."""
        ledger, real_known, real_fsync = self.claude.LEDGER, self.claude.Ledger.known, os.fsync
        stopped = "is not the file this job just wrote into, or does not hold what it wrote: the ledger was replaced or cut short while the job was writing into it. Nothing more is sent."
        answers = [self.answer([{"type": "text", "text": "x"}], stop="end_turn")] * 2
        readings = {"n": 0, "at": None}

        def as_it_is() -> bytes:
            with open(ledger, "rb") as f:
                return f.read()

        def a_copy():
            shutil.copyfile(ledger, ledger + ".copy")
            os.replace(ledger + ".copy", ledger)

        def known(job_ledger, text: str) -> str:
            """The ledger as a job reads it, with its file open and locked. At the reading asked for, something is
            then done to the file under the ledger's name: a copy with the same bytes is put there, unless told otherwise."""
            text = real_known(job_ledger, text)
            readings["n"] += 1
            if readings["n"] == readings["at"]:
                readings["then"]()
            return text

        def ask(job, seed: int, at: int, then=a_copy):
            readings.update(n=0, at=at, then=then)
            with mock.patch.object(self.claude.Ledger, "known", known), self.assertRaises(SystemExit) as stop:
                job(self.FIRST, temp=1.0, seed=seed, tools=None)
            self.assertIn(stopped, str(stop.exception.code))
        first = self.model(answers)
        first(self.FIRST, temp=1.0, seed=0, tools=None)
        before = as_it_is()
        # 1. the copy is put there while a try is entered: the try is not sent
        ask(first, 1, at=1)
        self.assertEqual((len(self.sent), as_it_is()), (1, before))  # nothing was sent, and the file under the name is without the try
        tries = self.calls(sent=True)
        self.assertEqual((len(tries), len(self.calls())), (2, 1))  # the try is in the log of tries, with nothing after it
        # the job that starts next enters it, at the most it could have cost, as it enters any try the ledger lacks
        second = self.model(answers)
        back = [e for e in map(self.claude.entry, as_it_is().decode().splitlines()) if "entered_by" in e]
        self.assertEqual([(e["id"], e["event"], e["usd"]) for e in back], [(tries[-1]["id"], "reserved", tries[-1]["most_usd"])])
        # the ledger is moved away while a try is entered, so that there is no file under its name: not sent either
        before = as_it_is()
        ask(second, 5, at=1, then=lambda: os.rename(ledger, ledger + ".aside"))
        self.assertEqual((len(self.sent), os.path.lexists(ledger)), (1, False))
        with open(ledger + ".aside", "rb") as f:
            self.assertTrue(f.read().startswith(before))  # (the line went into the file that was moved away)
        with open(ledger, "wb") as f:
            f.write(before)  # the ledger is put back as it was before that try
        os.remove(ledger + ".aside")
        second = self.model(answers)  # and the job that starts next enters the try
        self.assertEqual(sum("entered_by" in e for e in map(self.claude.entry, as_it_is().decode().splitlines())), 2)
        # 2. the same file, cut short by the line as soon as the line is in it: not sent either
        cuts = [1]

        def cut_short(fd: int):
            real_fsync(fd)
            if cuts and os.fstat(fd).st_ino == os.stat(ledger).st_ino:
                cuts.pop()
                rows = as_it_is().splitlines(keepends=True)
                with open(ledger, "wb") as f:
                    f.writelines(rows[:-1])
        before = as_it_is()
        with mock.patch.object(os, "fsync", cut_short), self.assertRaises(SystemExit) as stop:
            second(self.FIRST, temp=1.0, seed=2, tools=None)
        self.assertIn(stopped, str(stop.exception.code))
        self.assertEqual((len(self.sent), as_it_is(), cuts), (1, before, []))
        # and a copy of the ledger made as soon as the line is in it, put under the ledger's name: it holds the line,
        # and it is not the file the line went into. Not sent either: the file has to be the same one, too
        again = self.model(answers)  # (enters the try that was cut out of the ledger just now)
        copies = [1]

        def copied(fd: int):
            real_fsync(fd)
            if copies and os.fstat(fd).st_ino == os.stat(ledger).st_ino:
                copies.pop()
                a_copy()
        before = as_it_is()
        with mock.patch.object(os, "fsync", copied), self.assertRaises(SystemExit) as stop:
            again(self.FIRST, temp=1.0, seed=6, tools=None)
        self.assertIn(stopped, str(stop.exception.code))
        self.assertEqual((len(self.sent), copies), (1, []))
        now = as_it_is()
        self.assertTrue(now.startswith(before) and now.count(b"\n") == before.count(b"\n") + 1)  # the copy holds the line
        self.assertEqual(self.claude.entry(now.decode().splitlines()[-1])["id"], self.calls(sent=True)[-1]["id"])
        # 3. the copy is put there while what became of a try is entered. The try was sent, and its answer is in the
        # log. The job stops there, and the ledger keeps the try at the most it could have cost: never less than was spent
        third = self.model(answers)
        ask(third, 3, at=2)
        self.assertEqual((len(self.sent), len(self.calls())), (2, 2))
        now = as_it_is().decode()
        answered = self.calls()[-1]
        mine = [e for e in map(self.claude.entry, now.splitlines()) if e.get("id") == answered["id"]]
        self.assertEqual([(e["event"], e["usd"]) for e in mine], [("reserved", self.calls(sent=True)[-1]["most_usd"])])
        self.assertGreater(mine[0]["usd"], answered["usd"])
        self.assertGreaterEqual(self.claude.ledger_total(now), self.claude.logged_usd(self.claude.logged(third.calls_log)))
        # and a job goes on from there
        fourth = self.model(answers)
        fourth(self.FIRST, temp=1.0, seed=4, tools=None)
        self.assertEqual(len(self.sent), 3)

    def test_a_ledger_line_that_cant_be_read_never_makes_the_total_too_small(self):
        total = self.claude.ledger_total
        line = lambda **e: json.dumps(e)  # noqa: E731
        whole = "\n".join([line(event="opened"), line(id="a", event="reserved", usd=0.003), line(id="a", event="billed", usd=0.001),
                           line(id="b", event="reserved", usd=0.003), line(id="b", event="error", status=504, error="other"),
                           line(id="c", event="reserved", usd=0.003), line(id="c", event="unanswered", why="TimeoutError"),
                           line(id="d", event="reserved", usd=0.003), line(id="e", event="reserved", usd=0.003), line(id="e", event="bill_unreadable")]) + "\n"
        self.assertAlmostEqual(total(whole), 0.001 + 0.003 + 0.003 + 0.003 + 0.003, places=12)
        self.assertAlmostEqual(total(whole + line(id="f", event="reserved", usd=0.5)[:-9]), 0.013, places=12)  # killed while writing: never sent
        # a line that says a call was not billed, as an earlier version of the adapter wrote for an error, settles nothing
        self.assertAlmostEqual(total(whole + line(id="d", event="not_billed", usd=0.0) + "\n"), 0.013, places=12)
        self.assertEqual(self.claude.not_a_ledger(line(id="d", event="not_billed", usd=0.0)), 1)
        cut = whole.replace(line(id="a", event="billed", usd=0.001), '{"id": "a", "event": "billed", "us')
        self.assertAlmostEqual(total(cut), 0.003 + 0.012, places=12)  # its bill can't be read: the most it could have cost
        for junk in ("not json", "[1, 2]", line(id="a", event="billed", usd=-5), line(id="a", event="billed", usd="0"),
                     line(id="a", event="billed", usd=True), '{"id": "a", "event": "billed", "usd": NaN}',
                     '{"id": "a", "event": "billed", "usd": -Infinity}', line(id=7, event="billed", usd=0.0)):
            self.assertGreaterEqual(total(whole.replace(line(id="a", event="billed", usd=0.001), junk)), 0.015 - 1e-12, junk)
        self.assertAlmostEqual(total(line(id="z", event="billed", usd=0.25)), 0.25, places=12)  # a bill with no entry before it still counts
        # a new entry is never glued onto a line that was cut short
        ledger = self.claude.Ledger(os.path.join(self.tmp, "cut.jsonl"), budget=1.0)
        with open(ledger.path, "w") as f:
            f.write(line(event="opened") + "\n" + line(id="a", event="reserved", usd=0.25) + "\n" + '{"id": "b", "event": "reser')
        call_id = ledger.reserve(HAIKU, 0.5)
        self.assertAlmostEqual(ledger.total(), 0.75, places=12)
        ledger.settle(call_id, "billed", 0.125, usage={})
        self.assertAlmostEqual(ledger.total(), 0.375, places=12)
        with self.assertRaises(self.claude.OverBudget):
            ledger.reserve(HAIKU, 0.626)

    def test_a_new_ledger_holds_what_was_spent_before_from_its_first_moment(self):
        """The eighth review: --new-ledger made an empty ledger and wrote the earlier one's entries into it
        afterwards. Killed in between, it left a ledger that read $0 with $4.999 spent, and one more call went out.
        (Of $5.00 then. The limit is $15.00 since v0.4, so here it is $14.999 that was spent before.)"""
        folder = os.path.join(self.tmp, "fresh")
        path = os.path.join(folder, "api_spend.jsonl")
        earlier = json.dumps({"id": "probe", "event": "reserved", "usd": 14.999})  # no line end, as a file cut short has none
        ledger = self.claude.Ledger(path)
        with mock.patch.object(os, "link", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            ledger.create(earlier)  # killed at the moment the ledger would get its name
        self.assertEqual(os.listdir(folder), [])  # no ledger, and nothing left lying there
        with self.assertRaises(SystemExit):
            ledger.total()  # so nothing can be sent
        link, at_that_moment = os.link, []

        def watched(src, dst):
            with open(src) as f:
                at_that_moment.append((os.path.exists(dst), self.claude.ledger_total(f.read()), dst))
            return link(src, dst)
        with mock.patch.object(os, "link", watched):
            ledger.create(earlier)
        self.assertEqual(at_that_moment, [(False, 14.999, path)])  # whole before it has the ledger's name
        self.assertEqual((ledger.total(), os.listdir(folder)), (14.999, ["api_spend.jsonl"]))
        with open(path) as f:
            made = f.read()
        self.assertEqual((made.count('"event": "opened"'), made.endswith(earlier + "\n")), (1, True))
        m = self.model([], folder=os.path.join(self.tmp, "late"))
        m.ledger = ledger
        self.assertEqual((ledger.budget, ledger.left()), (15.0, 10 ** 5))  # a tenth of a cent is left under the limit
        with self.assertRaises(self.claude.OverBudget):
            m([{"role": "user", "content": "u"}], 1.0, 0, tools=None)  # $14.999 of $15.00: there is no room for one call
        self.assertEqual(self.sent, [])
        # a ledger that is there is never replaced, and is left as it is
        for text in ("", json.dumps({"id": "x", "event": "billed", "usd": 0.0})):
            with self.assertRaises(FileExistsError):
                self.claude.Ledger(path).create(text)
        with open(path) as f:
            self.assertEqual((f.read(), os.listdir(folder)), (made, ["api_spend.jsonl"]))
