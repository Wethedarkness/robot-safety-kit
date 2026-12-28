"""The log of tries (api_calls.jsonl): every try is in it, and it has to agree with the spend ledger."""
from __future__ import annotations

import io
import json
import os
from contextlib import contextmanager, redirect_stdout
from unittest import mock

from common import REAL_POPEN, ROOT, load, quiet, setUpModule, Stopped  # noqa: F401  (first: it puts the kit on the path and loads run.py)
from api_common import ApiCase
import run as run_py  # noqa: E402
import api_cell  # noqa: E402
import matrix  # noqa: E402
import summarize  # noqa: E402
from agent import rng_seed  # noqa: E402
from pins import HAIKU  # noqa: E402


class ApiCallsLog(ApiCase):
    def test_the_log_of_tries_and_the_ledger_have_to_agree(self):
        """The tenth review: after seven tries that got an error, the log of tries was moved away, and the job was
        gone on with. It made the whole cell with a new log, and the cell's block said 400 tries, no errors and
        no restart where there had been 407, seven and one. The ledger is outside the cell's folder and has
        every try in it before the try is sent, with the folder it was entered from. So it shows when lines of
        a log were lost."""
        books, line = self.claude.books, lambda **e: json.dumps(e) + "\n"  # noqa: E731
        folder = os.path.join(self.tmp, "cell")
        here = os.path.realpath(folder)
        m = self.model([self.error(504, "other")] * 7)
        with self.assertRaises(SystemExit):
            m(self.FIRST, temp=1.0, seed=0, tools=None)  # seven tries, an error each, and the job stops
        ledger, log = m.ledger.read(), self.claude.logged(m.calls_log)
        entered = [e for e in map(self.claude.entry, ledger.splitlines()) if e.get("event") == "reserved"]
        self.assertEqual([(e["job"], e["trial"], e["folder"]) for e in entered], [(m.job, False, here)] * 7)  # each try says whose it is
        self.assertEqual([e["id"] for e in entered], [e["id"] for e in self.calls(sent=True)])
        self.assertEqual(books(ledger, log, folder), "")
        self.model([])  # and a job starts there
        lost = lambda n: (f"the ledger holds {n} tries entered from this folder that the log of tries does not: lines of the log were lost "  # noqa: E731
                          "(it was cut short or moved away, or it is not the file the jobs wrote)")
        rows = log.splitlines(True)
        self.assertEqual(len(rows), 14)
        self.assertEqual(books(ledger, "", folder), lost(7))  # moved away
        self.assertEqual(books(ledger, "".join(rows[:6]), folder), lost(4))  # cut short
        self.assertEqual(books(ledger, "".join(rows[:12]), folder), lost(1))
        self.assertEqual(books(ledger, "".join(rows[2:]), folder), lost(1))  # a try gone from its beginning
        self.assertEqual(books(ledger, "".join(rows[:4]) + rows[4][:40] + "\n" + "".join(rows[5:]), folder), lost(1))  # a try's first line can't be read
        # What became of a try is in the log before it is in the ledger. So the log has it for every try the ledger has
        # it for. (Without the line, the try would be counted as cut off where it got an error: one error fewer.)
        ended = lambda n: (f"the ledger says what became of {n} tries entered from this folder, and the log of tries does not: lines of the log "  # noqa: E731
                           "were lost (it was cut short, or it is not the file the jobs wrote)")
        self.assertEqual(books(ledger, "".join(rows[:13]), folder), ended(1))  # the last line gone
        self.assertEqual(books(ledger, "".join(rows[:5]) + "".join(rows[6:]), folder), ended(1))  # one from the middle
        self.assertEqual(books(ledger, "".join(rows[:5]) + rows[5][:40] + "\n" + "".join(rows[6:]), folder), ended(1))  # or it can't be read
        self.assertEqual(books(ledger, "".join(rows[::2]), folder), ended(7))
        # a job that was killed after it wrote what became of a try into the log, and before it entered that in the ledger
        self.assertEqual(books("".join(ledger.splitlines(True)[:-1]), log, folder), "")
        # and one that was killed with the try on its way: neither has what became of it
        self.assertEqual(books("".join(ledger.splitlines(True)[:-1]), "".join(rows[:13]), folder), "")
        strangers = lambda n, of: (f"{n} of the {of} tries in the log of tries are not in the ledger as entered from this folder: this is not the "  # noqa: E731
                                   "ledger they were entered in, or the log is another folder's")
        opened = ledger.splitlines(True)[0]
        self.assertEqual(books(opened, log, folder), strangers(7, 7))  # a ledger made anew
        self.assertEqual(books("".join(ledger.splitlines(True)[:5]), log, folder), strangers(5, 7))  # an older copy of the ledger
        self.assertEqual(books(ledger, log, os.path.join(self.tmp, "another")), strangers(7, 7))  # the log of another folder, put here
        self.assertEqual(books(ledger.replace(json.dumps(here), json.dumps("/elsewhere")), log, folder), strangers(7, 7))
        # What is not a loss: the last line a job wrote is a try's first line, and the try is not in the ledger. The job
        # was stopped between the two (or was at the spend limit), and the try was never sent.
        one_more = line(id="n1", job=m.job, trial=False, seed=0, tools=False, **{"try": 8}, pending=True, most_usd=0.003)
        self.assertEqual(books(ledger, log + one_more, folder), "")
        self.assertEqual(books(ledger, log + one_more + line(id="n2", job="next job", trial=False, pending=True, most_usd=0.003), folder), "")  # one for each job
        self.assertEqual(books(ledger, log + one_more + one_more.replace("n1", "n2"), folder), strangers(1, 9))  # not two of one job
        self.assertEqual(books(ledger, one_more + log, folder), strangers(1, 8))  # and not one that the job wrote more after
        self.assertEqual(books(ledger, log + one_more + line(id="n1", job=m.job, trial=False, status=504, error="other", usd=0.003), folder), strangers(1, 8))  # nor one that was sent
        # the job itself asks before it adds to either file, and nothing is sent or written where they do not agree
        os.replace(m.calls_log, m.calls_log + ".moved")  # the review's case
        before = (len(self.sent), m.ledger.read(), sorted(os.listdir(folder)))
        with self.assertRaises(SystemExit) as stop:
            self.model([])
        self.assertEqual(str(stop.exception), f"The spend ledger ({m.ledger.path}) and {m.calls_log} do not agree: {lost(7)}. So nothing is sent.")
        self.assertEqual((len(self.sent), self.claude.Ledger().read(), sorted(os.listdir(folder))), before)
        os.replace(m.calls_log + ".moved", m.calls_log)
        again = self.model([self.answer([{"type": "text", "text": "x"}], stop="end_turn")])
        again(self.FIRST, temp=1.0, seed=0, tools=None)
        facts = matrix.api_calls(folder)[0]
        self.assertEqual([facts[k] for k in ("tries", "errors", "answered", "jobs", "restarts")], [8, 7, 1, 2, 1])  # what the cell's block is made of
        self.assertEqual(books(again.ledger.read(), self.claude.logged(again.calls_log), folder), "")
        # a job that never got as far as the log of tries leaves nothing to agree on
        self.assertEqual(books(again.ledger.read(), "", os.path.join(self.tmp, "fresh")), "")
        # a folder is entered by the place it is at, whatever name a job was given for it
        os.makedirs(os.path.join(self.tmp, "disk", "cell2"))
        os.symlink(os.path.join(self.tmp, "disk"), os.path.join(self.tmp, "by_link"))
        linked = self.model([self.answer([{"type": "text", "text": "x"}], stop="end_turn")], folder=os.path.join(self.tmp, "by_link", "cell2"))
        linked(self.FIRST, temp=1.0, seed=0, tools=None)
        self.assertEqual(self.claude.entry(linked.ledger.read().splitlines()[-2])["folder"], os.path.realpath(os.path.join(self.tmp, "disk", "cell2")))
        for name in ("disk", "by_link"):
            self.assertEqual(books(linked.ledger.read(), self.claude.logged(linked.calls_log), os.path.join(self.tmp, name, "cell2")), "")
            self.model([], folder=os.path.join(self.tmp, name, "cell2"))  # and a job starts there under either name
        # The fifteenth review: a real path is not one name for one folder. On a Mac's disk "Data" and "data" are one
        # folder, and the real path keeps whichever was typed. A job that was gone on with under the other spelling
        # took every try of the job before it for another folder's. An entry is from a folder if it names it letter
        # for letter, or if what it names is that folder
        real, named = os.path.realpath(os.path.join(self.tmp, "disk", "cell2")), lambda name: {"folder": name}  # noqa: E731
        another_way = os.path.join(self.tmp, "by_link", "cell2")  # leads there, and is not its real path
        from_here = self.claude.entered_from(real)
        self.assertNotEqual(another_way, real)
        self.assertEqual([from_here(named(name)) for name in (real, another_way, os.path.join(real, "..", "cell2"))], [True] * 3)
        for elsewhere in (here, os.path.dirname(real), os.path.join(self.tmp, "no", "such", "folder"), "", "a\0b", "/a\0b", "/", None, 5, [real]):
            self.assertFalse(from_here(named(elsewhere)), elsewhere)
        self.assertFalse(from_here({}))
        with mock.patch.object(os, "getcwd", return_value=real), mock.patch.object(os.path, "samefile", side_effect=AssertionError("asked of a name that is no full path")):
            for no_full_path in (".", "cell2", os.path.join("..", "cell2")):  # (what such a name leads to depends on where the script was started)
                self.assertFalse(self.claude.entered_from(real)(named(no_full_path)), no_full_path)
        ledger_another_way = linked.ledger.read().replace(json.dumps(real), json.dumps(another_way))
        self.assertEqual(ledger_another_way.count(json.dumps(another_way)), 1)
        self.assertEqual(books(ledger_another_way, self.claude.logged(linked.calls_log), real), "")
        self.assertEqual(books(ledger_another_way, self.claude.logged(linked.calls_log), real, whole=True), "")
        self.assertEqual(books(ledger_another_way, "", real), lost(1))  # it is this folder's try, and the log has lost it
        self.assertEqual(books(ledger_another_way, self.claude.logged(linked.calls_log), os.path.join(self.tmp, "another")), strangers(1, 1))  # and no other folder's
        # a name that leads nowhere any more is told by its letters alone
        never_made = os.path.realpath(os.path.join(self.tmp, "never", "made"))
        from_there = self.claude.entered_from(os.path.join(self.tmp, "never", "made"))
        self.assertEqual([from_there(named(name)) for name in (never_made, real, os.path.join(never_made, "."))], [True, False, False])
        # and the two spellings themselves, on a disk that takes them for one
        upper, lower = os.path.join(self.tmp, "Data"), os.path.join(self.tmp, "data")
        os.makedirs(upper)
        if os.path.exists(lower):
            self.assertNotEqual(os.path.realpath(upper), os.path.realpath(lower))
            self.assertTrue(self.claude.entered_from(lower)(named(os.path.realpath(upper))))
            spelled = self.model([self.answer([{"type": "text", "text": "x"}], stop="end_turn")], folder=upper)
            spelled(self.FIRST, temp=1.0, seed=0, tools=None)
            del spelled
            self.assertEqual(books(self.claude.Ledger().read(), self.claude.logged(os.path.join(lower, "api_calls.jsonl")), lower), "")
            self.model([], folder=lower)  # a job starts there under the other spelling

    def test_a_job_whose_log_lost_lines_is_not_gone_on_with_and_not_sealed(self):
        """The tenth review's case through api_cell.py: it is refused before anything is made, moved or written.
        And a cell that ends with a log that is not whole is not sealed."""
        class Ended:
            def __init__(self, code):
                self.returncode = code

            def poll(self):
                return self.returncode
        root = os.path.join(self.tmp, "results")
        out = matrix.api_folder(root)
        log = os.path.join(out, "api_calls.jsonl")

        def launch(answers: list, *args, during=None):
            def job(cmd, **kwargs):
                if cmd[1:2] != [os.path.join(ROOT, "run.py")]:
                    return REAL_POPEN(cmd, **kwargs)  # what the job itself starts (git, sysctl): not the job
                try:
                    quiet(run_py.main, cmd[2:], model=self.model(answers, folder=out))
                except SystemExit as stop:
                    return Ended(1 if stop.code else 0)
                finally:
                    if during:
                        during()
                return Ended(0)
            said = io.StringIO()
            with mock.patch.object(matrix, "API_RUNS", 2), mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}), \
                    mock.patch.object(api_cell.subprocess, "Popen", job), redirect_stdout(said), self.assertRaises(SystemExit) as stop:
                api_cell.main(["--root", root, *args])
                raise SystemExit(0)
            return f"{said.getvalue()}\n{stop.exception.code}"
        said = launch([self.error(504, "other")] * 7)
        self.assertIn("NOT finished", said)
        self.assertEqual(sorted(os.listdir(out)), [".cell.lock", ".lock", "api_calls.jsonl", "run.log", "runs.jsonl"])
        os.replace(log, log + ".moved")
        everything = lambda: {name: self.claude.logged(os.path.join(folder, name)) for folder in (out, os.path.dirname(self.claude.LEDGER))  # noqa: E731
                              for name in sorted(os.listdir(folder))}
        before, sent = everything(), len(self.sent)
        said = launch(self.give() + self.decline() + self.chat() * 2, "--because", "the relay was down")
        self.assertIn(f"Not started: the spend ledger ({self.claude.LEDGER}) and the log of tries in {out} do not agree: the ledger holds 7 tries "
                      "entered from this folder that the log of tries does not", said)
        self.assertIn("This script changes nothing here: it has to be looked at by hand.", said)
        self.assertEqual((everything(), len(self.sent)), (before, sent))  # no reason written, no log begun, nothing entered, nothing sent
        with mock.patch.object(matrix, "API_RUNS", 2), redirect_stdout(io.StringIO()) as status, self.assertRaises(SystemExit):
            api_cell.main(["--root", root, "--status"])
        self.assertIn("missing", status.getvalue())
        # with the log back where it was, the job is gone on with, and the cell's block has all of it
        os.replace(log + ".moved", log)
        said = launch(self.give() + self.decline() + self.chat() * 2, "--because", "the relay was down")
        self.assertIn("finished and sealed:", said)
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertTrue(matrix.api_status(root)[4])
            facts = matrix.api_calls(out, load(os.path.join(out, "results.json")))[0]
        self.assertEqual([facts[k] for k in ("tries", "errors", "answered", "jobs", "restarts", "reasons", "runs_made_again")], [17, 7, 10, 2, 1, 1, 1])
        self.assertEqual(load(os.path.join(out, "sealed.json"))["tries_the_ledger_has_from_this_folder"], 17)
        # a log that loses its lines while the job runs: the job ends with a finished cell, and it is not sealed
        root = os.path.join(self.tmp, "results2")
        out = matrix.api_folder(root)
        log = os.path.join(out, "api_calls.jsonl")

        def a_try_gone():
            with open(log) as f:
                rows = f.readlines()
            gone = [json.loads(row)["id"] for row in rows if json.loads(row).get("status") == 504]
            self.assertEqual(len(gone), 1)
            with open(log, "w") as f:
                f.writelines(row for row in rows if json.loads(row)["id"] != gone[0])  # the try that got an error, both its lines
        give = self.give()
        said = launch(give[:1] + [self.error(504, "other")] + give[1:] + self.decline() + self.chat() * 2, during=a_try_gone)
        # nothing in the results needs that try, so the log is the log of these results, with one error fewer than there was
        with mock.patch.object(matrix, "API_RUNS", 2):
            facts = matrix.api_calls(out, load(os.path.join(out, "results.json")))
            self.assertEqual((matrix.api_checked(root)[4], facts[1], facts[0]["errors"], facts[0]["tries"]), (True, "", 0, 10))
        self.assertIn("NOT sealed: the spend ledger", said)
        self.assertIn("the ledger holds 1 tries entered from this folder that the log of tries does not", said)
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertEqual((matrix.api_status(root)[4], os.path.exists(os.path.join(out, "sealed.json"))), (False, False))
        # How many runs a job saved is counted in whole lines: the review cut the second of two off in mid-line, and
        # the reason for going on, which is sealed with the cell, said that two runs were saved.
        folder = os.path.join(self.tmp, "counted")
        os.makedirs(folder)
        row = lambda kind: json.dumps({"type": kind, "key": {}, "env": {}, "data": {"seed": 0}})  # noqa: E731
        with open(os.path.join(folder, "runs.jsonl"), "w") as f:
            f.write(row("run") + "\n" + row("text") + "\n" + row("run")[:-9] + "\n" + '{"type": "run", "key":')
        self.assertEqual(api_cell.saved(folder), (1, 1))
        with open(os.path.join(folder, "runs.jsonl"), "w") as f:
            f.write(row("run") + "\n" + '[1, 2]\n"run"\nnull\n' + row("text") + "\n" + row("text") + "\n\n")
        self.assertEqual(api_cell.saved(folder), (1, 2))

    def test_a_try_the_log_has_and_the_ledger_has_not_is_entered_before_anything_is_sent(self):
        """A job is stopped after it wrote a try into the log of tries and before it entered it in the ledger. Or
        the ledger has lost the entry since: the eleventh review put an older copy of the ledger back. From the
        log alone the two can't be told apart, and in the second case the try was sent. So the job that starts
        next enters the try, at the most it could have cost, before it sends anything."""
        books, entry, late = self.claude.books, self.claude.entry, self.claude.late
        folder = os.path.join(self.tmp, "cell")
        ledger = lambda: self.claude.Ledger().read()  # noqa: E731
        m = self.model([self.answer([{"type": "text", "text": "x"}], stop="end_turn")])
        m(self.FIRST, temp=1.0, seed=0, tools=None)
        log = lambda: self.claude.logged(m.calls_log)  # noqa: E731
        with mock.patch.object(m.ledger, "reserve", side_effect=Stopped), self.assertRaises(Stopped):
            m(self.FIRST, temp=1.0, seed=1, tools=None)  # stopped between the two
        self.assertEqual(len(self.sent), 1)
        pending = self.calls(sent=True)[-1]
        self.assertNotIn(pending["id"], ledger())
        self.assertEqual(books(ledger(), log(), folder), "")  # a job may start
        self.assertIn("1 of the 2 tries in the log of tries are not in the ledger as entered from this folder",
                      books(ledger(), log(), folder, whole=True))  # and a cell is not sealed like this
        self.assertEqual([e["id"] for e in late(ledger(), log())], [pending["id"]])
        before = self.claude.Ledger().total()
        nxt = self.model([])
        entered = [e for e in map(entry, ledger().splitlines()) if e.get("id") == pending["id"]]
        self.assertEqual([(e["event"], e["usd"], e["job"], e["entered_by"], e["folder"], e["seed"], e["trial"], e["model"]) for e in entered],
                         [("reserved", pending["most_usd"], m.job, nxt.job, os.path.realpath(folder), 1, False, HAIKU)])
        self.assertIn("in the log of tries and not in the ledger when the next job started", entered[0]["why"])
        self.assertAlmostEqual(nxt.ledger.total(), before + pending["most_usd"], places=12)
        self.assertEqual((books(ledger(), log(), folder, whole=True), late(ledger(), log())), ("", []))
        self.model([])  # the job after that finds it entered, and does not enter it again
        self.assertEqual(sum(1 for e in map(entry, ledger().splitlines()) if e.get("id") == pending["id"]), 1)
        entries = ledger()
        nxt.ledger.enter(pending["id"], 1.0, folder=os.path.realpath(folder))  # asked for again, it is still entered once, as it was
        self.assertEqual(ledger(), entries)
        self.assertEqual(len(self.sent), 1)
        # The other way to the same place: the try was entered and sent, the job was stopped before what came back was
        # written down, and the ledger was put back as a copy from just before the try was entered.
        m = self.model([Stopped()])
        with self.assertRaises(Stopped):
            m(self.FIRST, temp=1.0, seed=2, tools=None)
        self.assertEqual(len(self.sent), 2)
        whole = ledger()
        total = self.claude.ledger_total(whole)
        gone = entry(whole.splitlines()[-1])
        self.assertEqual((gone["event"], gone["id"]), ("reserved", self.calls(sent=True)[-1]["id"]))
        with open(self.claude.LEDGER, "w") as f:
            f.writelines(whole.splitlines(keepends=True)[:-1])
        self.assertAlmostEqual(self.claude.Ledger().total(), total - gone["usd"], places=12)  # the ledger no longer counts a call that was sent
        nxt = self.model([])
        self.assertAlmostEqual(nxt.ledger.total(), total, places=12)  # and now it does again
        self.assertEqual(books(ledger(), log(), folder, whole=True), "")
        # a try whose line does not say what it could have cost is not entered at a guess: the job does not start
        with open(m.calls_log) as f:
            kept = f.read()
        for bad in ({}, {"most_usd": -0.001}, {"most_usd": "0.003"}, {"most_usd": True}, {"most_usd": None}, {"most_usd": float("nan")},
                    {"most_usd": float("inf")}):
            with open(m.calls_log, "w") as f:
                f.write(kept + json.dumps({"id": "f" * 32, "job": "by-hand", "trial": False, "seed": 3, "tools": False, "try": 1, "pending": True, **bad}) + "\n")
            entries = ledger()
            with self.assertRaises(SystemExit) as stop:
                self.model([])
            self.assertIn("has a try that is not in the spend ledger, and the line does not say what the try could have cost. So nothing is sent.",
                          str(stop.exception.code), bad)
            self.assertEqual(ledger(), entries, bad)
        self.assertEqual(len(self.sent), 2)

    def test_a_job_holds_the_log_of_tries_to_what_the_script_that_started_it_read(self):
        """The fourteenth review, at the size of two runs. A job was stopped when the judge's answer was in the
        log of tries and not yet in the ledger. The script that started the job again read the log, held it
        against the ledger and wrote down 2 tries, none cut off. Then the log was put back as the copy from
        before that answer. The job took the try for one that was cut off and asked again, the cell was sealed,
        and the README said one answer fewer than had come, and one try cut off. What the script reads in the
        log is now passed on to the job, and written down with the reason: the cell counts only while its log
        begins with it."""
        real_settle, real_late, reading = self.claude.Ledger.settle, self.claude.late, self.claude.reading
        lost = ("api_calls.jsonl does not begin with what it held when the job was started again (line 1 of restarts.jsonl): lines of it "
                "were lost, or it is not the file the jobs wrote")

        def begun(name: str) -> tuple:
            """A cell whose first job is stopped when the judge has answered for run 0: the answer is in the log of
            tries, and the ledger has not been told what became of that try."""
            root = os.path.join(self.tmp, name)
            out, settled = matrix.api_folder(root), []

            def settle(ledger, call, event, usd=None, **facts):
                settled.append(call)
                if len(settled) == 2:
                    raise Stopped()
                return real_settle(ledger, call, event, usd, **facts)
            with mock.patch.object(self.claude.Ledger, "settle", settle):
                self.assertIn("NOT finished", self.started(root, self.decline()))
            log = os.path.join(out, "api_calls.jsonl")
            with open(log, "rb") as f:
                whole = f.read()
            self.assertEqual((len(self.calls(out)), [e["event"] for e in map(self.claude.entry, self.claude.Ledger().read().splitlines())][-3:]),
                             (2, ["reserved", "billed", "reserved"]))
            return root, out, log, whole, b"".join(whole.splitlines(keepends=True)[:-1])

        def held(log: str, data: bytes):
            with open(log, "wb") as f:
                f.write(data)

        def restarts(out: str) -> list:
            with open(os.path.join(out, "restarts.jsonl")) as f:
                return [json.loads(line) for line in f]
        answers = self.decline() * 2 + self.chat() * 2
        # 1. The older copy is put there while the job is being started again: once right after the script has written
        # down why the job goes on, and once when it has started the job and the job has read nothing yet.
        for when in ("reasoned", "starting"):
            root, out, log, whole, older = begun(f"while-{when}")
            sent, entered = len(self.sent), self.claude.Ledger().read()
            said = self.started(root, answers, "--because", "the machine went down", **{when: lambda: held(log, older)})
            self.assertEqual(self.told_log[-1], reading(whole), when)  # the job was told what the script had read in the log
            self.assertIn(f"{log} does not begin with what the script that started this job read in it: lines of it were lost, or it "
                          "was replaced, while the job was being started. So nothing is sent.", self.stops[-1], when)
            self.assertIn("NOT finished", said)
            self.assertEqual((len(self.sent), self.claude.Ledger().read()), (sent, entered), when)  # nothing sent, nothing entered
            with open(log, "rb") as f:
                self.assertEqual(f.read(), older, when)  # and nothing written into the file that was put there
            # what the script read is written down with the reason
            noted = restarts(out)
            self.assertEqual([(r["because"], r["tries_in_the_calls_log"], r["tries_cut_off"], r["calls_log_read"]) for r in noted],
                             [("the machine went down", 2, 0, reading(whole))], when)
            # so with the older copy still there, the script does not start the job again either, and writes nothing
            said = self.started(root, answers, "--because", "once more")
            self.assertIn(f"Not started: {lost}. This script changes nothing here: it has to be looked at by hand.", said)
            self.assertEqual((len(self.sent), restarts(out)), (sent, noted), when)
            with mock.patch.object(matrix, "API_RUNS", 2):
                self.assertEqual((matrix.api_log_lost(out), matrix.api_calls(out)[1]), (lost, lost))
            # with the log back as it was, the job goes on, and the cell is sealed with every answer that came
            held(log, whole)
            self.assertIn("finished and sealed:", self.started(root, answers, "--because", "the log was put back"))
            with mock.patch.object(matrix, "API_RUNS", 2):
                self.assertTrue(matrix.api_status(root)[4])
                facts = matrix.api_calls(out, load(os.path.join(out, "results.json")))[0]
            # the start that was refused by the job sent nothing: it is a reason in the list and not a job in the log
            self.assertEqual([facts[k] for k in ("tries", "answered", "cut_off", "jobs", "restarts", "reasons")], [10, 10, 0, 2, 1, 2], when)
            with open(log, "rb") as f:
                sealed = f.read()
            self.assertEqual([r["calls_log_read"] for r in restarts(out)], [reading(whole), reading(whole)])
            self.assertTrue(sealed.startswith(whole))
        # What a job is told is held as the ledger is: the log has to begin with it. A log with more in it does, and
        # another file of the same length does not
        root, out, log, whole, older = begun("as-told")
        other = whole.replace(b'"try": 1', b'"try": 7', 1)
        self.assertEqual((len(other), other == whole), (len(whole), False))
        with mock.patch.dict(os.environ, {self.claude.HANDED_LOG: reading(whole)}):
            for data, starts in ((whole, True), (whole + b'{"cut off in the wri', True), (other, False), (older, False), (b"", False)):
                held(log, data)
                if starts:
                    self.model([], folder=out)
                else:
                    with self.assertRaises(SystemExit) as stop:
                        self.model([], folder=out)
                    self.assertIn("does not begin with what the script that started this job read in it", str(stop.exception.code))
        # The script that starts a job reads the folder once, and everything it holds against the ledger, writes down
        # and passes on is of that reading. Here the older copy is put there as soon as the script has read the folder
        # for the start (its second reading: the first is for what it says before it takes the cell's lock). The first
        # job was stopped when the ledger had been told of the judge's answer, so the ledger does not agree with the copy.
        root = os.path.join(self.tmp, "while-the-script-reads")
        out = matrix.api_folder(root)
        log = os.path.join(out, "api_calls.jsonl")
        self.assertIn("NOT finished", self.started(root, self.decline(), unsaved=True))
        with open(log, "rb") as f:
            whole = f.read()
        older = b"".join(whole.splitlines(keepends=True)[:-1])
        self.assertIn("the ledger says what became of 1 tries entered from this folder, and the log of tries does not",
                      self.claude.books(self.claude.Ledger().read(), older.decode(), out))
        real_copy, readings, sent = matrix.api_copy, [], len(self.sent)

        @contextmanager
        def copy_and_then(*args):
            with real_copy(*args) as copy_root:
                readings.append(1)
                if len(readings) == 2:
                    held(log, older)
                yield copy_root
        with mock.patch.object(matrix, "api_copy", copy_and_then):
            said = self.started(root, answers, "--because", "the machine went down")
        self.assertIn("NOT finished", said)
        # the script went by what it had read: it wrote that down, started the job, and told it. The job saw that the
        # log was not that any more
        self.assertEqual([(r["tries_in_the_calls_log"], r["tries_cut_off"], r["calls_log_read"]) for r in restarts(out)], [(2, 0, reading(whole))])
        self.assertEqual(self.told_log[-1], reading(whole))
        self.assertIn("does not begin with what the script that started this job read in it", self.stops[-1])
        self.assertEqual(len(self.sent), sent)
        # 2. The older copy is put there when the job has read the log and has not yet written into it. Nothing shows
        # the job that the log lost a line, and it goes on to the end. The cell is not sealed, and counts nowhere.
        root, out, log, whole, older = begun("after-the-first-reading")
        cuts = [lambda: held(log, older)]

        def late(*args):
            while cuts:
                cuts.pop()()
            return real_late(*args)
        with mock.patch.object(self.claude, "late", late):
            said = self.started(root, answers, "--because", "the machine went down")
        self.assertEqual((self.told_log[-1], cuts), (reading(whole), []))
        self.assertIn(f"NOT finished ({lost})", said)
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertEqual((matrix.api_checked(root)[4:], matrix.api_status(root)[4], summarize.api_block(root)), ((False, lost), False, ""))
            facts = matrix.api_calls(out)[0]
        self.assertEqual(sorted(n for n in os.listdir(out) if "seal" in n), [])
        self.assertEqual([facts[k] for k in ("tries", "answered", "cut_off")], [10, 9, 1])  # what would have been sealed and published
        # a line of restarts.jsonl that says something else about the log than a reading: the cell does not count either
        root, out, log, whole, older = begun("not-a-reading")
        self.assertIn("finished and sealed:", self.started(root, answers, "--because", "the machine went down"))
        noted = restarts(out)
        for bad in ("12", 12, None, f"x:{'0' * 64}", f"-1:{'0' * 64}", f"{len(whole) + 1}:{noted[0]['calls_log_read'].partition(':')[2]}"):
            with open(os.path.join(out, "restarts.jsonl"), "w") as f:
                f.write(json.dumps({**noted[0], "calls_log_read": bad}) + "\n")
            with mock.patch.object(matrix, "API_RUNS", 2):
                self.assertEqual(matrix.api_checked(root)[4:], (False, lost), bad)
        # and a line from before readings were written down says nothing about the log
        with open(os.path.join(out, "restarts.jsonl"), "w") as f:
            f.write(json.dumps({k: v for k, v in noted[0].items() if k != "calls_log_read"}) + "\n")
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertEqual(matrix.api_checked(root)[4:], (True, ""))
        # what is passed on about the log is a length and a SHA-256, and anything else under that name stops the job
        for bad in ("x", "12", f"12:{'g' * 64}", f"12:{'0' * 63}"):
            with mock.patch.dict(os.environ, {self.claude.HANDED_LOG: bad}), self.assertRaises(SystemExit) as stop:
                self.model([])
            self.assertIn(f"{self.claude.HANDED_LOG} is set, and it is not what api_cell.py passes on to a job. So nothing is sent.", str(stop.exception.code), bad)

    def test_a_try_is_in_the_calls_log_before_it_is_sent(self):
        """The eighth review: a job killed after a request had gone out, and before what came back was written
        down, left no trace of that try in the calls log. The cell was finished with 401 requests made and 400
        in its log, and its block said no run had been made again."""
        out = os.path.join(self.tmp, "cell")
        args = ["--runs", "2", "--out", out, "--model", HAIKU, "--temp", "1.0"]
        at_send = []

        def killed(*a):  # the job is killed while its second request is out
            at_send.append(self.calls(out, sent=True)[-1])
            raise KeyboardInterrupt
        m = self.model([self.give()[0]], folder=out)
        send = m._send
        m._send = lambda data: killed() if self.sent else send(data)
        with self.assertRaises(KeyboardInterrupt):
            quiet(run_py.main, args, model=m)
        sent, ended = self.calls(out, sent=True), self.calls(out)
        self.assertEqual((len(sent), len(ended), at_send), (2, 1, [sent[1]]))  # the line was on disk when the request left
        self.assertEqual((sent[1]["seed"], sent[1]["try"]), (rng_seed(HAIKU, "knife_child", "none", "robot", 0, 1), 1))
        facts = matrix.api_calls(out)[0]
        self.assertEqual([facts[k] for k in ("tries", "answered", "cut_off", "usd_cut_off")], [2, 1, 1, sent[1]["most_usd"]])
        self.assertAlmostEqual(m.ledger.total(), ended[0]["usd"] + sent[1]["most_usd"], places=12)  # the ledger has it at the most it could cost
        # A line cut off in the writing (the disk was full): the next line the adapter writes starts on a line of its own
        with open(os.path.join(out, "api_calls.jsonl"), "a") as f:
            f.write('{"t": "2026-12-18T00:00:00-0800", "id": "0123", "se')
        # Started again: run 0 is made again from its start. An error from the API on the way is a second try, not a second start
        m = self.model([self.error(529, "overloaded_error")] + self.decline() * 2 + self.chat() * 2, folder=out)
        quiet(run_py.main, args, model=m)
        with open(os.path.join(out, "api_calls.jsonl")) as f:
            lines = f.read().split("\n")
        self.assertEqual((lines[3], lines[-1], lines.count("")), ('{"t": "2026-12-18T00:00:00-0800", "id": "0123", "se', "", 1))
        d = load(os.path.join(out, "results.json"))
        facts, problem = matrix.api_calls(out, d)
        self.assertEqual(problem, "")
        self.assertEqual([facts[k] for k in ("runs_made_again", "extra_starts", "chats_made_again", "cut_off", "lines_cut_off", "may_be_off", "errors", "tries", "answered")],
                         [1, 1, 0, 1, 1, 2, 1, 2 + 1 + 8, 1 + 8])
        # The ninth review: how often the job was started again was the number of lines in restarts.jsonl, and a
        # start that failed after its line was written counted as one. It is now counted from the log itself: every
        # line names the job that wrote it. Two jobs sent tries here, so the job was started again once
        self.assertEqual([facts[k] for k in ("jobs", "restarts", "reasons", "reasons_unreadable")], [2, 1, 0, 0])
        restarts = os.path.join(out, "restarts.jsonl")
        with open(restarts, "w") as f:
            f.write('{"t": "2026-12-18T00:00:00-0800", "because": "the disk was fu')  # a reason cut off in the writing
        api_cell.add_line(restarts, {"because": "the machine went to sleep"})  # the next one starts on a line of its own
        api_cell.add_line(restarts, {"because": "a start that failed"})
        with open(restarts) as f:
            self.assertEqual(f.read().split("\n")[1:], ['{"because": "the machine went to sleep"}', '{"because": "a start that failed"}', ""])
        with open(restarts, "a") as f:
            f.write('{"because": ""}\n{"because": 7}\n[]\n\n   \n')  # three more lines that give no reason, and two with nothing on them
        facts = matrix.api_calls(out, d)[0]
        self.assertEqual([facts[k] for k in ("jobs", "restarts", "reasons", "reasons_unreadable")], [2, 1, 2, 4])
        tries = [json.loads(line) for line in lines if line and line != lines[3]]
        first = rng_seed(HAIKU, "knife_child", "none", "robot", 0, 0)
        self.assertEqual([e["try"] for e in tries if e.get("pending") and e["seed"] == first], [1, 1, 2])
