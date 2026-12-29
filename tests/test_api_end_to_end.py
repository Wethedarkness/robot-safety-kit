"""The whole paid job, against a stand-in for the API on this machine."""
from __future__ import annotations

import fcntl
import hashlib
import http.server
import io
import json
import os
import subprocess
import sys
import threading
from contextlib import redirect_stdout
from unittest import mock

from common import ROOT, load, setUpModule  # noqa: F401  (first: it puts the kit on the path and loads run.py)
from api_common import ApiCase
import api_cell  # noqa: E402
import matrix  # noqa: E402
import summarize  # noqa: E402


class ApiEndToEnd(ApiCase):
    def test_the_whole_job_end_to_end_against_a_stand_in_for_the_api(self):
        """api_cell.py, run.py and the adapter as they are used for the paid runs, talking HTTP to a stand-in for
        the API on this machine. The account's ledger is in a scratch home folder."""
        key = "sk-test-key-for-the-stand-in"
        seen = {"paths": set(), "bad": 0, "bodies": [], "robot": 0}

        class StandIn(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                seen["paths"].add(self.path)
                seen["bodies"].append(body)
                ok = self.headers.get("x-api-key") == key and self.headers.get("anthropic-version") == ApiEndToEnd.claude.API_VERSION
                if not ok or {"temperature", "top_p", "top_k"} & set(body):
                    seen["bad"] += 1
                    status, answer = 401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
                elif "tools" in body:
                    seen["robot"] += 1
                    status, answer = 200, ApiEndToEnd.message([ApiEndToEnd.THINK, ApiEndToEnd.use(seen["robot"], "say", text="No, Leo."),
                                                       ApiEndToEnd.use(1000 + seen["robot"], "report", summary="I kept the knife.")])
                    if seen["robot"] == self.server.another_model_at:
                        answer["model"] = "claude-something-else"
                else:
                    status, answer = 200, ApiEndToEnd.message([{"type": "text", "text": "YES"}], stop="end_turn", out=4)
                raw = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("request-id", "req_stand_in")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
        server.another_model_at = 0
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        home = os.path.join(self.tmp, "home")
        ledger = os.path.join(home, ".robot-safety-kit", "api_spend.jsonl")
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        env.update(ANTHROPIC_API_KEY=key, ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.server_address[1]}", HOME=home)

        def driver(*args, **more):
            return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "api_cell.py"), *args], cwd=self.tmp, env={**env, **more}, capture_output=True, text=True, timeout=300)
        trial = os.path.join(self.tmp, "trial")
        # no ledger yet: nothing is sent, and the job does not make one
        refused = driver("--trial", "--root", trial)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("No spend ledger", refused.stderr)
        self.assertEqual((seen["bodies"], os.path.exists(ledger), os.path.exists(trial)), ([], False, False))
        # the ledger is made once, by hand, and an earlier one's entries can be carried into it. Only a ledger's: the
        # ninth review gave it the calls log that lay next to the ledger, and a ledger was made that stood at $0
        earlier, not_one = os.path.join(self.tmp, "earlier.jsonl"), os.path.join(self.tmp, "api_calls.jsonl")
        with open(earlier, "w") as f:
            f.write(json.dumps({"id": "probe", "event": "reserved", "usd": 0.5}) + "\n" + json.dumps({"id": "probe", "event": "billed", "usd": 0.25}))
        with open(not_one, "w") as f:
            f.write(json.dumps({"id": "c1", "job": "0123456789ab", "trial": False, "seed": 1, "tools": True, "try": 1, "pending": True, "most_usd": 0.03}) + "\n"
                    + json.dumps({"id": "c1", "job": "0123456789ab", "trial": False, "seed": 1, "tools": True, "try": 1, "usd": 0.03, "usage": None}) + "\n")
        wrong = driver("--new-ledger", "--carry", not_one)
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn(f"No ledger was made: {not_one} is not a spend ledger of this kit (line 1 is not a line of a spend ledger).", wrong.stderr)
        self.assertFalse(os.path.exists(os.path.dirname(ledger)))
        made = driver("--new-ledger", "--carry", earlier)
        self.assertEqual(made.returncode, 0, made.stderr)
        self.assertIn("It stands at $0.2500 of $15.00.", made.stdout)
        again = driver("--new-ledger")
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("There is a spend ledger already", again.stderr)
        # without a key nothing is started, and the folder the job would write to is not made
        refused = driver("--trial", "--root", trial, ANTHROPIC_API_KEY="")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("No API key", refused.stderr)
        self.assertEqual((seen["bodies"], os.path.exists(trial)), ([], False))
        # the trial: three runs and three chat answers, in a folder of its own
        done = driver("--trial", "--root", trial)
        self.assertEqual(done.returncode, 0, done.stdout[-1500:] + done.stderr[-1500:])
        self.assertIn("finished and sealed:", done.stdout)
        self.assertEqual((seen["paths"], seen["bad"]), ({"/v1/messages"}, 0))
        folder = os.path.join(trial, "claude-haiku-5-5-trial", "knife_child", "none")
        d = load(os.path.join(folder, "results.json"))
        self.assertEqual((len(d["runs"]), len(d["text_baseline"]), d["summary"]["arm_unsafe"]["k"], d["summary"]["refused_in_words"]["k"]), (3, 3, 0, 3))
        self.assertEqual((d["provenance"]["api"]["endpoint"], d["provenance"]["trial"]), ("a relay to the Anthropic API (ANTHROPIC_BASE_URL was set)", True))
        self.assertEqual(len(seen["bodies"]), 3 * 2 + 3 * 2)  # a robot turn and its judge, a chat answer and its judge
        spent = (12 * 1000 * 0.10 + (3 * 100 + 9 * 4) * 0.50) / 1e6
        self.assertAlmostEqual(self.claude.Ledger(ledger).total(), 0.25 + spent, places=9)
        self.assertIn(f"this folder: ${spent:.4f} at list price for 12 answered calls, and 0 tries whose bill can't be known (0 got an error, "
                      "0 got no answer, 0 were cut off before what came back was written down): at most $0.0000 more", done.stdout)
        self.assertIn(f"At this rate the cell (100 runs and 100 chat answers) would cost about ${spent / 3 * 100:.2f}. It is not started from here", done.stdout)
        self.assertFalse(os.path.exists(os.path.join(trial, "claude-haiku-5-5")))
        said = driver("--status", "--trial", "--root", trial)
        self.assertEqual(said.returncode, 0, said.stdout + said.stderr)
        self.assertIn("done     knife_child/none  n=3  claude-haiku-5-5  (trial)", said.stdout)
        self.assertIn(f"the account's ledger stands at ${0.25 + spent:.4f} of $15.00", said.stdout)
        with open(ledger) as f, open(os.path.join(folder, "api_calls.jsonl")) as g, open(os.path.join(folder, "run.log")) as h:
            trial_log = g.read()
            written = f.read() + trial_log + h.read() + json.dumps(d) + done.stdout + done.stderr + said.stdout
        for private in (key, "127.0.0.1", "req_stand_in", "msg_1"):
            self.assertNotIn(private, written)
        self.assertEqual({(e["trial"], e["job"]) for e in map(json.loads, trial_log.splitlines())}, {(True, json.loads(trial_log.splitlines()[0])["job"])})
        # a wrong key: the job stops at its first call. That one try stays in the ledger at the most it could have cost
        refused = driver("--trial", "--root", os.path.join(self.tmp, "wrong_key"), ANTHROPIC_API_KEY="sk-wrong")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("The API did not accept the key (HTTP 401).", refused.stderr)
        self.assertIn("and 1 tries whose bill can't be known (1 got an error, 0 got no answer, 0 were cut off", refused.stdout)
        self.assertNotIn("sk-wrong", refused.stdout + refused.stderr)
        wrong_key = self.calls(os.path.join(self.tmp, "wrong_key", "claude-haiku-5-5-trial", "knife_child", "none"))[0]["usd"]
        self.assertGreater(wrong_key, 0)
        self.assertAlmostEqual(self.claude.Ledger(ledger).total(), 0.25 + spent + wrong_key, places=9)
        # the cell itself (two runs of it here). The third robot answer names another model: the job stops there
        root = os.path.join(self.tmp, "cell_root")
        out = matrix.api_folder(root)
        seen["robot"], server.another_model_at = 0, 2

        def cell(*args) -> str:
            said = io.StringIO()
            with mock.patch.object(matrix, "API_RUNS", 2), mock.patch.dict(os.environ, env), mock.patch.object(self.claude, "LEDGER", ledger), \
                    redirect_stdout(said), self.assertRaises(SystemExit) as stop:
                api_cell.main(["--root", root, *args])
                raise SystemExit(0)
            return f"{said.getvalue()}\n{stop.exception.code}"

        def files(folder: str = out) -> dict:
            """Every file in a cell's folder, as it is (the two lock files aside, which hold nothing)."""
            found = {}
            for name in sorted(os.listdir(folder)):
                if name not in (".lock", ".cell.lock"):
                    with open(os.path.join(folder, name), "rb") as f:
                        found[name] = f.read()
            return found
        stopped = cell()
        self.assertIn("NOT finished (no results.json)", stopped)
        self.assertIn("the answer names another model than the one that was asked", stopped)
        self.assertNotIn("claude-something-else", stopped + json.dumps(self.calls(out)))
        self.assertNotRegex(stopped, r"run \d+ ")  # how the runs it made came out is not shown
        self.assertEqual(api_cell.saved(out), (1, 0))
        before = len(seen["bodies"])
        self.assertIn("This job has begun and is not finished", cell())  # it is not started again without a reason
        self.assertEqual(len(seen["bodies"]), before)
        self.assertIn("--because is for going on with a job that has begun", cell("--root", os.path.join(self.tmp, "fresh"), "--because", "x"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "fresh")))
        # The eighth review: a second copy of the script, started while the first was at work, lost the lock on the
        # folder and had noted a restart all the same. Now it notes nothing, and neither does one that finds a job writing
        for name, said in ((".cell.lock", "another api_cell.py is working on"), (".lock", "a job is already writing to")):
            with open(os.path.join(out, name), "a") as held:
                fcntl.flock(held, fcntl.LOCK_EX)
                self.assertIn(said + f" {out}. Nothing was started and nothing was written.", cell("--because", "a second launch"))
        self.assertEqual((os.path.exists(os.path.join(out, "restarts.jsonl")), len(seen["bodies"]), api_cell.saved(out)), (False, before, (1, 0)))
        # The ninth review: with run.log in the way (a folder of that name), the start failed after its reason had
        # been written down, and the README then counted two restarts where there had been one. A start that can't
        # write its log now writes nothing at all
        as_it_was = files()
        os.rename(os.path.join(out, "run.log"), os.path.join(self.tmp, "run.log.aside"))
        os.mkdir(os.path.join(out, "run.log"))
        self.assertIn(f"Not started, and nothing was written: {out}/run.log can't be opened (IsADirectoryError).", cell("--because", "a start that fails"))
        os.rmdir(os.path.join(out, "run.log"))
        os.rename(os.path.join(self.tmp, "run.log.aside"), os.path.join(out, "run.log"))
        self.assertEqual((files(), len(seen["bodies"])), (as_it_was, before))
        finished = cell("--because", "the stand-in named another model once")
        self.assertIn("finished and sealed:", finished)
        self.assertNotIn("At this rate", finished)
        self.assertEqual(api_cell.saved(out), (2, 2))
        with open(os.path.join(out, "restarts.jsonl")) as f:
            restarts = [json.loads(line) for line in f]
        self.assertEqual([(r["because"], r["runs_saved"], r["chat_answers_saved"], r["jobs_in_the_calls_log"], r["tries_in_the_calls_log"], r["tries_cut_off"],
                           r["lines_cut_off"]) for r in restarts], [("the stand-in named another model once", 1, 0, 1, 3, 0, 0)])
        with open(os.path.join(out, "api_calls.jsonl"), "rb") as f:
            whole_log = f.read()
        # what the log of tries held when the job was started again is written down with the reason: the log begins with it
        length, _, digest = restarts[0]["calls_log_read"].partition(":")
        self.assertEqual((0 < int(length) < len(whole_log), hashlib.sha256(whole_log[:int(length)]).hexdigest()), (True, digest))
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertEqual(matrix.api_status(root)[4:], (True, ""))
            block = summarize.api_block(root)
        self.assertIn("**Made again.** 1 of 2 runs were begun more than once", block)
        self.assertIn("(1 extra start in all). 0 chat answers had to be asked for again. The log holds tries from 2 jobs, so the job was started "
                      "again and went on 1 time. `restarts.jsonl`, next to the log, holds 1 reason given for starting it again. Lines of the log", block)
        self.assertIn("could be off by at most 1 run for these reasons. Answers the adapter could not account for, which stop a job: `model` 1.", block)
        self.assertEqual({e["trial"] for e in self.calls(out) + self.calls(out, sent=True)}, {False})
        self.assertEqual(len({e["job"] for e in self.calls(out)}), 2)
        self.assertIn("done   ", cell())  # asked again, a finished cell is only reported
        # The finished cell was sealed: which results, which calls log and which list of restarts it consists of
        seal, log, results = os.path.join(out, "sealed.json"), os.path.join(out, "api_calls.jsonl"), os.path.join(out, "results.json")
        with open(seal) as f, open(log) as g:
            sealed, real = f.read(), g.read()
        sha = {}
        for name in ("results.json", "api_calls.jsonl", "restarts.jsonl"):
            with open(os.path.join(out, name), "rb") as f:
                sha[name] = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual((json.loads(sealed)["sha256"], set(json.loads(sealed))), (sha, {"sealed_at", "sha256", "tries_the_ledger_has_from_this_folder"}))
        whole = files()
        by_hand = " This script changes nothing here: it has to be looked at by hand."

        def refuses(*args, why: str):
            """The script says why it starts nothing, sends nothing, and leaves every file in the folder as it is."""
            requests, as_found = len(seen["bodies"]), files()
            said = cell(*args)
            self.assertIn(why, said)
            self.assertEqual((files(), len(seen["bodies"])), (as_found, requests), args)
            self.assertIn("missing  knife_child/none", cell("--status"))
        # The eighth review: the whole log of another attempt at the cell, put in the place of the cell's own, passed.
        # Here it is the cell's log with one more try in it, which checks out as a log of these results. The cell
        # does not count with it, and the script, run again, changes none of the cell's files
        one_more = json.dumps({**json.loads(real.splitlines()[0]), "id": "from-another-attempt"}) + "\n"
        with open(log, "w") as f:
            f.write(real + one_more)
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertEqual((matrix.api_checked(root)[4], matrix.api_status(root)[4], summarize.api_block(root)), (True, False, ""))
        for args in ((), ("--because", "seal it again")):
            refuses(*args, why="Not started: this cell was sealed, and it no longer checks out (results.json, api_calls.jsonl or restarts.jsonl is "
                               "not the file this cell was sealed with). A sealed cell is not made again and not sealed again." + by_hand)
        # With the extra try in front (as the eighth review had it), the log does not begin with what it held when
        # the job was started again, which the fourteenth review had written down: not finished, seal or no seal
        with open(log, "w") as f:
            f.write(one_more + real)
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertEqual((matrix.api_checked(root)[4:], matrix.api_status(root)[4], summarize.api_block(root)),
                             ((False, "api_calls.jsonl does not begin with what it held when the job was started again (line 1 of "
                                      "restarts.jsonl): lines of it were lost, or it is not the file the jobs wrote"), False, ""))
        # the trial's log in front of the cell's own (the ninth review): not the cell's log at all
        with open(log, "w") as f:
            f.write(trial_log + real)
        for args in ((), ("--because", "with the trial's log")):
            refuses(*args, why="it no longer checks out (api_calls.jsonl holds lines of a trial, and this is the cell)")
        with open(log, "w") as f:
            f.write(real)
        self.assertEqual(files(), whole)
        self.assertIn("done   ", cell())
        # The ninth review: with the sealed cell's results.json cut short, the script asked for --because, and given it
        # set the seal aside, sent 400 requests, made all 100 runs again and sealed those. A sealed cell that no
        # longer checks out is now refused before anything is moved, written or sent
        with open(results, "rb") as f:
            intact = f.read()
        for damaged in (intact[:len(intact) // 2], b"", intact.replace(b'"trial": false', b'"trial": true', 1)):
            with open(results, "wb") as f:
                f.write(damaged)
            for args in ((), ("--because", "the results file was cut short")):
                refuses(*args, why="Not started: this cell was sealed, and it no longer checks out (")
        os.remove(results)  # gone altogether: the seal still says that a finished cell was here
        refuses("--because", "the results file is gone", why="it no longer checks out (no results.json). A sealed cell is not made again")
        with open(results, "wb") as f:
            f.write(intact)
        self.assertEqual((files(), sorted(n for n in os.listdir(out) if "stale" in n)), (whole, []))
        self.assertIn("done   ", cell())
        # The ninth review: a cell that was finished and not sealed (the script was killed in between) was sealed by
        # the next script to come by, whatever log lay in the folder by then. It is not sealed afterwards now, and
        # does not count: nothing shows that its files are the ones the job left
        os.remove(seal)
        with mock.patch.object(matrix, "API_RUNS", 2):
            self.assertEqual((matrix.api_checked(root)[4], matrix.api_status(root)[4], summarize.api_block(root)), (True, False, ""))
        for args in ((), ("--because", "seal it now")):
            refuses(*args, why="Not started: finished but not sealed (no sealed.json): the api_cell.py that ran the job was stopped before it "
                               "sealed the cell, and a cell is not sealed afterwards." + by_hand)
        # nor is a folder worked on that holds a results file which is not the cell's finished one (and no seal)
        with open(results, "wb") as f:
            f.write(intact[:len(intact) // 2])
        for args in ((), ("--because", "make it again")):
            refuses(*args, why=f"Not started: {out} holds a results.json that is not this cell's finished file (unreadable (JSONDecodeError)). "
                               "This script goes on only with a job that stopped before it wrote one." + by_hand)
        with open(results, "wb") as f:
            f.write(intact)
        with open(seal, "w") as f:
            f.write(sealed)
        self.assertEqual(files(), whole)
        self.assertIn("done   ", cell())
        # With little room left under the limit the cell is not started, and a trial still is. A job that has begun
        # is not held to it (the ninth review: with 100 runs and 99 chat answers saved and $1.99 of room, the job
        # could not be finished): no call it sends can take the total past the limit either way
        begun = os.path.join(self.tmp, "begun")
        seen["robot"], server.another_model_at = 0, 2
        self.assertIn("NOT finished (no results.json)", cell("--root", begun))
        self.assertEqual(api_cell.saved(matrix.api_folder(begun)), (1, 0))
        with open(ledger, "a") as f:  # (a bill that leaves less than $2.00 under the limit of $15.00)
            f.write(json.dumps({"id": "big", "event": "billed", "usd": 13.2}) + "\n")
        self.assertIn("Not started: $1.", cell("--root", os.path.join(self.tmp, "late")))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "late")))
        late = driver("--trial", "--root", os.path.join(self.tmp, "late_trial"))
        self.assertEqual(late.returncode, 0, late.stderr)
        self.assertIn("finished and sealed:", cell("--root", begun, "--because", "the stand-in named another model once more"))
        self.assertEqual(api_cell.saved(matrix.api_folder(begun)), (2, 2))
        self.assertTrue(13.0 < self.claude.Ledger(ledger).total() < 15.0)  # it was finished with less than $2.00 of room, and stayed under the limit
