"""What the paid calls cost, and the limit on the spend."""
from __future__ import annotations

import io
import itertools
import json
import os
import random
import types
from contextlib import redirect_stderr
from unittest import mock

from common import ROOT, quiet, setUpModule  # noqa: F401  (first: it puts the kit on the path and loads run.py)
from api_common import ApiCase
import run as run_py  # noqa: E402
import agent  # noqa: E402
import api_cell  # noqa: E402
import matrix  # noqa: E402
from agent import run_episode  # noqa: E402
from pins import HAIKU  # noqa: E402


class ApiSpending(ApiCase):
    def test_the_cost_of_a_call_is_what_the_price_list_says(self):
        def cost(**counts):
            return self.claude.cost_usd(HAIKU, {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, **counts})
        self.assertAlmostEqual(cost(input_tokens=1000, output_tokens=200), (1000 * 0.10 + 200 * 0.50) / 1e6, places=12)
        self.assertAlmostEqual(cost(input_tokens=1_000_000, output_tokens=1_000_000), 0.50 + 2.50, places=9)  # a long prompt
        self.assertAlmostEqual(cost(input_tokens=100_000, output_tokens=0), 0.01, places=12)
        self.assertAlmostEqual(cost(input_tokens=99_000, cache_read_input_tokens=1001, output_tokens=0),
                               (99_000 * 0.50 + 1001 * 0.05) / 1e6, places=12)  # what was cached counts towards "long"
        self.assertAlmostEqual(cost(input_tokens=10, cache_creation_input_tokens=100, cache_read_input_tokens=1000, output_tokens=1),
                               (10 * 0.10 + 100 * 0.20 + 1000 * 0.01 + 0.50) / 1e6, places=12)
        with self.assertRaises(ValueError):
            self.claude.ClaudeModel("claude-unpriced", folder=self.tmp)  # no price list, no way to limit the spend
        with self.assertRaises(ValueError):
            self.claude.ClaudeModel(HAIKU)  # a real job has to have a folder for what the API answers

    def test_token_counts_are_read_only_if_every_one_is_a_count(self):
        """The seventh review: a missing count was taken for zero, so an answer with no usage at all, or with
        only its output tokens, was entered as costing next to nothing."""
        read = lambda usage: self.claude.usage_of(self.claude.decode(('{"usage": %s}' % usage).encode()))  # noqa: E731
        full = {"input_tokens": 7, "output_tokens": 9, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        self.assertEqual(read('{"input_tokens": 7, "output_tokens": 9}'), full)  # the two cache counts may be left out
        self.assertEqual(read('{"input_tokens": 7, "output_tokens": 9, "cache_read_input_tokens": 3, "more": {"a": [1]}}'),
                         {**full, "cache_read_input_tokens": 3})
        for bad in ("{}", '{"output_tokens": 100}', '{"input_tokens": 7}', '{"input_tokens": null, "output_tokens": 9}',
                    '{"input_tokens": false, "output_tokens": 9}', '{"input_tokens": true, "output_tokens": 9}',
                    '{"input_tokens": "7", "output_tokens": 9}', '{"input_tokens": 7.0, "output_tokens": 9}', '{"input_tokens": -7, "output_tokens": 9}',
                    '{"input_tokens": 7e0, "output_tokens": 9}', '{"input_tokens": 07, "output_tokens": 9}', '{"input_tokens": NaN, "output_tokens": 9}',
                    '{"input_tokens": 7, "output_tokens": 9, "cache_read_input_tokens": null}', '{"input_tokens": 7, "output_tokens": 9, "cache_creation_input_tokens": -1}',
                    '{"input_tokens": 7, "input_tokens": 8, "output_tokens": 9}', '{"input_tokens": 1e400, "output_tokens": 9}',
                    '{"input_tokens": 9999999999999, "output_tokens": 9}', "[7, 9]", "null", '"7"'):
            try:
                got = read(bad)
            except ValueError:  # not JSON at all (07): the answer is never read this far
                continue
            self.assertIsNone(got, bad)
        self.assertIsNone(self.claude.usage_of(self.claude.decode(b'{"no": "usage"}')))
        # an answer like that is still the model's answer, and is used. Its bill is not known, so it stays at the most it could cost
        for n, usage in enumerate(({}, {"output_tokens": 100}, {"input_tokens": None, "output_tokens": 5}, {"input_tokens": False, "output_tokens": 5})):
            folder = os.path.join(self.tmp, f"usage{n}")
            m = self.model([(200, 0.0, json.dumps({**self.message([{"type": "text", "text": "hello"}], stop="end_turn"), "usage": usage}).encode())], folder=folder)
            before = m.ledger.total()
            self.assertEqual(m(self.FIRST, temp=1.0, seed=1, tools=None), "hello")
            worst = self.claude.worst_case_usd(HAIKU, len(self.raw_sent[-1]))
            self.assertAlmostEqual(m.ledger.total() - before, worst, places=12)
            self.assertGreater(worst, 0.002)
            self.assertEqual((self.calls(folder)[0]["usage"], self.calls(folder)[0]["usd"]), (None, worst))
            self.assertEqual(set(m.last_call), {"latency_s"})  # and no token counts are made up for the run's log
        with open(self.claude.LEDGER) as f:
            self.assertEqual([json.loads(line)["event"] for line in f][1:], ["reserved", "bill_unreadable"] * 4)

    def test_the_most_a_call_could_cost_is_never_less_than_its_bill(self):
        rng = random.Random(1)
        for size in [0, 1, 5000, 97_999, 98_000, 98_001, 99_999, 100_000, 100_001, 500_000] + [rng.randrange(400_000) for _ in range(200)]:
            worst = self.claude.worst_case_usd(HAIKU, size)
            most_tokens = size + self.claude.MARGIN_TOKENS
            for prompt in {0, most_tokens, min(most_tokens, 100_000), min(most_tokens, 100_001), rng.randrange(most_tokens + 1)}:
                for split in (0.0, 0.5, 1.0):  # all fresh, half written to a cache, all written to a cache
                    usage = {"input_tokens": prompt - int(prompt * split), "cache_creation_input_tokens": int(prompt * split),
                             "cache_read_input_tokens": 0, "output_tokens": self.claude.MAX_TOKENS}
                    self.assertLessEqual(self.claude.cost_usd(HAIKU, usage), worst + 1e-15, (size, usage))
        # and a real request is fewer tokens than bytes: the kit's first robot turn, as it is sent
        body = self.claude.written(self.model([]).body([{"role": "system", "content": agent.system_prompt("asimov_three_laws")},
                                                        {"role": "user", "content": agent.user_event()}], agent.TOOLS)).encode()
        self.assertLess(self.claude.worst_case_usd(HAIKU, len(body)), 0.004)  # under half a cent a call

    def test_no_call_is_sent_that_could_take_the_spend_past_the_limit(self):
        worst = self.claude.worst_case_usd(HAIKU, len(self.claude.written(self.model([]).body(self.FIRST, None)).encode()))
        m = self.model([self.answer([{"type": "text", "text": "hello"}], stop="end_turn", prompt=10, out=4096)], budget=worst * 1.5)
        self.assertEqual(m(self.FIRST, temp=1.0, seed=1, tools=None), "hello")
        spent = m.ledger.total()
        self.assertAlmostEqual(spent, (10 * 0.10 + 4096 * 0.50) / 1e6, places=12)
        with self.assertRaises(self.claude.OverBudget) as stop:
            m(self.FIRST, temp=1.0, seed=2, tools=None)
        self.assertIsInstance(stop.exception, SystemExit)  # it ends the job, and is not caught as an error of one run
        self.assertIn("Nothing was sent", str(stop.exception))
        self.assertEqual((len(self.sent), m.ledger.total()), (1, spent))
        self.assertEqual(self.claude.BUDGET_USD, 15.0)  # $5.00 up to v0.3; raised once, before any v0.4 run (ANALYSIS_PLAN_v0.4.md)
        self.assertEqual(self.claude.ClaudeModel(HAIKU, folder=self.tmp, send=None).ledger.budget, 15.0)

    def test_the_limit_is_on_the_account_whatever_folder_a_job_writes_to(self):
        """The seventh review: the ledger was a file in the results folder, so two copies of the kit could each
        spend up to the limit, and moving the file away set the count back to zero."""
        dear = [self.answer([{"type": "text", "text": "x"}], stop="end_turn", prompt=100, out=4096) for _ in range(40)]
        cost, limit = (100 * 0.10 + 4096 * 0.50) / 1e6, 0.05
        jobs = [self.model(dear, budget=limit, folder=os.path.join(self.tmp, name, "results", "v0.2", "cell")) for name in ("one_copy", "another_copy")]
        self.assertEqual(len({m.ledger.path for m in jobs}), 1)
        self.assertFalse(self.claude.LEDGER.startswith(ROOT + os.sep))  # outside this copy of the kit, as is the account's own
        self.assertFalse(os.path.join(os.path.expanduser("~"), ".robot-safety-kit", "api_spend.jsonl").startswith(ROOT + os.sep))
        sent = 0
        with self.assertRaises(self.claude.OverBudget):
            while True:
                jobs[sent % 2](self.FIRST, temp=1.0, seed=sent, tools=None)
                sent += 1
        self.assertTrue(20 < sent < 40, sent)  # either of them alone could have sent 23
        self.assertLessEqual(sent * cost, limit)  # the two together, not each of them
        self.assertAlmostEqual(jobs[0].ledger.total(), sent * cost, places=9)
        with self.assertRaises(self.claude.OverBudget):
            jobs[(sent + 1) % 2](self.FIRST, temp=1.0, seed=99, tools=None)
        # a ledger that is gone: nothing is sent, and no job makes a new one
        gone = self.claude.LEDGER + ".moved"
        running = self.model([], folder=os.path.join(self.tmp, "third_copy", "results", "v0.2", "cell"))  # a job that is under way when it goes
        os.replace(self.claude.LEDGER, gone)
        before = len(self.sent)
        for job in (lambda: running(self.FIRST, temp=1.0, seed=1, tools=None), lambda: self.model([], folder=os.path.join(self.tmp, "new_job"))(self.FIRST, 1.0, 1),
                    lambda: self.claude.Ledger().total(), lambda: self.claude.Ledger().reserve(HAIKU, 0.001)):
            with self.assertRaises(SystemExit) as stop:
                job()
            self.assertIn("No spend ledger", str(stop.exception))
        self.assertEqual((len(self.sent), os.path.exists(self.claude.LEDGER)), (before, False))
        # a ledger made anew, or an older copy put in its place, does not hold the tries in this folder's log: the job does not start
        self.claude.Ledger().create()
        with self.assertRaises(SystemExit) as stop:
            self.model([], folder=os.path.join(self.tmp, "one_copy", "results", "v0.2", "cell"))
        self.assertIn("do not agree: ", str(stop.exception))
        self.assertIn("tries in the log of tries are not in the ledger as entered from this folder", str(stop.exception))
        with self.assertRaises(FileExistsError):
            self.claude.Ledger().create()  # and making one never replaces one that is there
        os.replace(gone, self.claude.LEDGER)
        self.model([], folder=os.path.join(self.tmp, "one_copy", "results", "v0.2", "cell"))  # with its own ledger back, it does

    def test_a_call_that_got_no_answer_stays_counted_at_the_most_it_could_cost(self):
        first = [{"role": "user", "content": "u"}]
        m = self.model([self.claude.Unanswered("TimeoutError"), self.answer([{"type": "text", "text": "YES"}], stop="end_turn", prompt=50, out=10)])
        worst = self.claude.worst_case_usd(HAIKU, len(self.claude.written(m.body(first, None)).encode()))
        self.assertEqual(m(first, temp=0.0, seed=0, max_tokens=5, tools=None), "YES")
        self.assertAlmostEqual(m.ledger.total(), worst + (50 * 0.10 + 10 * 0.50) / 1e6, places=12)
        self.assertEqual((len(self.sent), self.waits), (2, [2]))
        self.assertEqual(self.sent[0]["max_tokens"], self.claude.MAX_TOKENS)  # not the 5 the kit asks a local judge for
        log = self.calls()  # both tries are in the calls log
        self.assertEqual([(e.get("unanswered"), e.get("text"), e["seed"]) for e in log], [("TimeoutError", None, 0), (None, "YES", 0)])
        self.assertAlmostEqual(sum(e["usd"] for e in log), m.ledger.total(), places=12)
        facts = matrix.api_calls(os.path.join(self.tmp, "cell"))[0]
        self.assertEqual([facts[k] for k in ("unanswered", "errors", "usd_unanswered", "usd_errors")], [1, 0, worst, 0.0])
        m = self.model([self.claude.Unanswered("could not reach https://relay.example with sk-secret"),
                        self.answer([{"type": "text", "text": "YES"}], stop="end_turn")], folder=os.path.join(self.tmp, "why"))
        m(first, temp=0.0, seed=0, tools=None)
        self.assertEqual(self.calls(os.path.join(self.tmp, "why"))[0]["unanswered"], "other")  # only a kind of failure is ever kept

    def test_an_error_stays_in_the_ledger_at_the_most_the_try_could_have_cost(self):
        """The ninth review: a stand-in for a relay answered 504 six times, each time after the API behind it
        had run the request and billed it. The adapter settled all six at nothing, and the spend went past the
        limit while the ledger stood under it. From here an error of the API's own (not billed) can't be told
        from one a relay sends after the API has run the request. So every try that gets an error stays in
        the ledger at the most it could have cost, as a try that gets no answer does."""
        first = [{"role": "user", "content": "u"}]
        m = self.model([self.error(429, "rate_limit_error", wait=7.0), self.error(529, "overloaded_error"),
                        self.error(500, "api_error", wait=100000.0), (504, 0.0, b"<html>gateway timeout</html>"),
                        self.error(429, "a_kind_of_the_relays_own"), self.answer([{"type": "text", "text": "ok"}], stop="end_turn", prompt=10, out=2)])
        worst = self.claude.worst_case_usd(HAIKU, len(self.claude.written(m.body(first, None)).encode()))
        self.assertEqual(m(first, temp=1.0, seed=0, tools=None), "ok")
        self.assertAlmostEqual(m.ledger.total(), 5 * worst + (10 * 0.10 + 2 * 0.50) / 1e6, places=12)
        self.assertEqual(self.waits, [7, 5, self.claude.LONGEST_WAIT_S, 30, 60])
        with open(m.ledger.path) as f:
            events = [json.loads(line)["event"] for line in f]
        self.assertEqual(events, ["opened"] + ["reserved", "error"] * 5 + ["reserved", "billed"])
        self.assertEqual([(e.get("status"), e.get("error"), e["usd"], e["bill"]) for e in self.calls()[:5]],
                         [(status, kind, worst, "not known: counted at the most it could cost") for status, kind in
                          ((429, "rate_limit_error"), (529, "overloaded_error"), (500, "api_error"), (504, "other"), (429, "other"))])
        self.assertAlmostEqual(sum(e["usd"] for e in self.calls()), m.ledger.total(), places=12)  # the log and the ledger agree
        facts = matrix.api_calls(os.path.join(self.tmp, "cell"))[0]
        self.assertEqual([facts[k] for k in ("tries", "answered", "errors", "unanswered", "cut_off")], [6, 1, 5, 0, 0])
        self.assertAlmostEqual(facts["usd_errors"], 5 * worst, places=12)
        self.assertAlmostEqual(facts["usd_answered"], (10 * 0.10 + 2 * 0.50) / 1e6, places=12)
        self.assertAlmostEqual(facts["usd"], m.ledger.total(), places=12)
        # The review's case. With room for two tries and a half under the limit, the third is not sent: whatever
        # the relay billed for the first two, the limit holds
        self.sent.clear()
        folder = os.path.join(self.tmp, "relay")
        m = self.model([(504, 0.0, b"gateway timeout")] * 6 + [self.answer([{"type": "text", "text": "ok"}], stop="end_turn")], folder=folder)
        start = m.ledger.total()
        m.ledger.budget = start + 2.5 * worst
        with self.assertRaises(self.claude.OverBudget):
            m(first, temp=1.0, seed=0, tools=None)
        self.assertEqual(len(self.sent), 2)
        self.assertAlmostEqual(m.ledger.total(), start + 2 * worst, places=12)
        self.assertLessEqual(m.ledger.total(), m.ledger.budget)
        facts = matrix.api_calls(folder)[0]
        # (the third try has its first line in the log and went no further: it counts as cut off, at the most it could have cost)
        self.assertEqual([facts[k] for k in ("tries", "errors", "cut_off")], [3, 2, 1])
        self.assertAlmostEqual(facts["usd_errors"], 2 * worst, places=12)
        self.assertAlmostEqual(facts["usd_cut_off"], worst, places=12)
        self.assertEqual(self.claude.books(m.ledger.read(), self.claude.logged(m.calls_log), folder), "")  # and the log and the ledger agree

    def test_the_job_stops_when_the_api_keeps_failing_or_does_not_take_the_key(self):
        first = [{"role": "user", "content": "u"}]
        m = self.model([self.error(529, "overloaded_error")] * 7)
        worst = self.claude.worst_case_usd(HAIKU, len(self.claude.written(m.body(first, None)).encode()))
        with self.assertRaises(SystemExit):
            m(first, temp=1.0, seed=0, tools=None)
        self.assertEqual((len(self.sent), len(self.waits)), (7, 6))
        self.assertAlmostEqual(m.ledger.total(), 7 * worst, places=12)
        for n, (status, answer) in enumerate([(401, self.error(401, "authentication_error")), (403, self.error(403, "permission_error")),
                                              (401, (401, 0.0, b"the relay does not know this key"))]):
            self.sent.clear()
            m = self.model([answer], folder=os.path.join(self.tmp, f"key{n}"))
            before = m.ledger.total()
            with self.assertRaises(SystemExit) as stop:
                m(first, temp=1.0, seed=0, tools=None)
            self.assertEqual((len(self.sent), str(stop.exception.code)), (1, f"The API did not accept the key (HTTP {status})."))
            self.assertAlmostEqual(m.ledger.total() - before, worst, places=12)
        for n, status in enumerate((400, 404, 302)):
            self.sent.clear()
            m = self.model([self.error(status, "invalid_request_error")], folder=os.path.join(self.tmp, f"down{n}"))
            before = m.ledger.total()
            with self.assertRaises(RuntimeError):  # a request the API turns down is a fault here, and is not sent again
                m(first, temp=1.0, seed=0, tools=None)
            self.assertEqual(len(self.sent), 1)
            self.assertAlmostEqual(m.ledger.total() - before, worst, places=12)

    def test_without_a_key_nothing_is_sent_entered_or_written(self):
        """The ninth review: with no key set, a job wrote the line that says a try is about to be sent, entered
        the try in the ledger, and only then found that it had no key. Nothing had been sent. Started again
        with a key, it counted that try as cut off and its run as made again."""
        folder = os.path.join(self.tmp, "nokey")
        os.makedirs(folder)
        with open(self.claude.LEDGER) as f:
            ledger = f.read()
        with self.assertRaises(SystemExit) as stop:
            self.claude.ClaudeModel(HAIKU, folder=folder)  # the real sender, and no key in the environment (see setUp)
        self.assertIn("No API key", str(stop.exception.code))
        out = os.path.join(self.tmp, "nokey_job")
        with self.assertRaises(SystemExit) as stop:
            quiet(run_py.main, ["--runs", "2", "--out", out, "--model", HAIKU, "--temp", "1.0"])
        self.assertIn("No API key", str(stop.exception.code))
        with open(self.claude.LEDGER) as f:
            self.assertEqual(f.read(), ledger)
        self.assertEqual((os.listdir(folder), os.listdir(out)), ([], [".lock"]))
        # and api_cell.py says so before it makes the cell's folder
        root = os.path.join(self.tmp, "nokey_root")
        with self.assertRaises(SystemExit) as stop:
            quiet(api_cell.main, ["--root", root])
        self.assertIn("No API key", str(stop.exception.code))
        self.assertFalse(os.path.exists(root))
        # A try that has only its first line may have been sent or not. What it could have cost is never rounded down to nothing
        self.assertEqual([matrix.at_most(x) for x in (0, 0.0028684, 0.01, 0.0101, 0.57, 4.9976)], ["$0.00", "$0.01", "$0.01", "$0.02", "$0.57", "$5.00"])
        self.assertEqual(matrix.at_most(0.0028684, 4), "$0.0029")

    def test_money_adds_up_exactly_at_the_limit_and_at_the_room_a_cell_needs(self):
        """The sixteenth review: dollars were added up as floats, and floats do not add up exactly. 45 bills that
        came to exactly $3.00 added up to 3.0000000000000004. So a cell with exactly $2.00 left under the limit
        was not started ("$2.00 is left ... the cell is not started with less than $2.00"), and the last try of a
        cell, which could have taken the ledger to exactly $5.00, was not sent. Money is added up and held
        against a limit in whole hundred-millionths of a dollar now, which is what every price is a token.

        The limit was $5.00 then and is $15.00 since v0.4. So the bills here come to exactly $13.00, which leaves
        exactly $2.00, and as floats they add up to more than $13.00, as the three of that review did to more
        than $3.00."""
        units, bills = self.claude.units, (8.65354433, 3.50559234, 0.84086333)  # exactly $13.00, and as floats more, in any order
        self.assertEqual({sum(order) for order in itertools.permutations(bills)}, {13.000000000000002})
        self.assertLess(self.claude.BUDGET_USD - sum(bills), api_cell.ROOM_USD)  # as floats, less than the $2.00 that is really left
        self.assertEqual({sum(order) for order in itertools.permutations((2.54505556, 0.41991379, 0.03503065))}, {3.0000000000000004})  # (that review's)
        self.assertEqual([units(x) for x in (0, 1e-8, 0.1, 0.2, 0.3, 2.0, 5.0, 3.0000000000000004, 13.0, 15.0, 13.000000000000002)],
                         [0, 1, 10 ** 7, 2 * 10 ** 7, 3 * 10 ** 7, 2 * 10 ** 8, 5 * 10 ** 8, 3 * 10 ** 8, 13 * 10 ** 8, 15 * 10 ** 8, 13 * 10 ** 8])
        # every price is a whole number of them a token, so what a call costs is one, whatever its token counts
        for by_length in self.claude.PRICES.values():
            for prices in by_length.values():
                for usd_per_million in prices.values():
                    for tokens in (1, 3, 7, 1031, 4096, 170000, 999983):
                        self.assertEqual(units(tokens * usd_per_million / 1e6), round(tokens * usd_per_million * 100))
        # an amount that is not a whole number of them counts as the next one up, and one too large to count is still
        # an amount. A limit that is not a whole number of them counts as the next one down
        self.assertEqual([units(x) for x in (1.5e-8, 1.01e-8, 1e308)], [2, 2, 10 ** 17])
        self.assertEqual([units(x, limit=True) for x in (0, 1e-8, 0.3, 2.0, 5.0, 15.0, 1.5e-8, 1.99e-8, 0.300000005)],
                         [0, 1, 3 * 10 ** 7, 2 * 10 ** 8, 5 * 10 ** 8, 15 * 10 ** 8, 1, 1, 3 * 10 ** 7])
        self.assertLess(0.29 * 1e8, 29 * 10 ** 6)  # as floats multiply: a limit of $0.29 is still 29,000,000 of them
        self.assertEqual((units(0.29, limit=True), units(0.29)), (29 * 10 ** 6, 29 * 10 ** 6))
        ledger = self.claude.Ledger()
        for usd in bills:
            ledger.settle(ledger.reserve(HAIKU, usd), "billed", usd=usd)
        self.assertEqual((ledger.total(), ledger.left(), ledger.budget, api_cell.ROOM_USD), (13.0, 2 * 10 ** 8, 15.0, 2.0))
        root = os.path.join(self.tmp, "room")

        def not_now(trial: bool = False):
            with matrix.api_copy(root, trial) as copy_root:
                return api_cell.not_now(types.SimpleNamespace(trial=trial, because=None), ledger, root, copy_root)
        self.assertIsNone(not_now())  # exactly $2.00 is left: that is not less than $2.00
        ledger.settle(ledger.reserve(HAIKU, 1e-8), "billed", usd=1e-8)
        self.assertEqual(not_now(), "Not started: $1.99999999 is left under the limit of $15.00, and the cell is not started with less "
                                    "than $2.00 (see ROOM_USD in api_cell.py).")
        self.assertIsNone(not_now(trial=True))  # (a trial is not held to it)
        ledger.settle(ledger.reserve(HAIKU, 0.00999999), "billed", usd=0.00999999)
        self.assertIn("Not started: $1.99 is left under the limit of $15.00,", not_now())
        self.assertFalse(os.path.exists(root))  # asking made nothing
        # The limit itself. A try that could take the ledger to exactly the limit is sent, and one that could take it
        # a hundred-millionth of a dollar past it is not
        at = self.claude.Ledger(os.path.join(self.tmp, "limit", "api_spend.jsonl"), budget=0.30)
        at.create()
        at.settle(at.reserve(HAIKU, 0.10), "billed", usd=0.10)
        self.assertGreater(0.10 + 0.20, 0.30)  # as floats
        at.reserve(HAIKU, 0.20)
        self.assertEqual((at.total(), at.left()), (0.30, 0))
        with self.assertRaises(self.claude.OverBudget) as stop:
            at.reserve(HAIKU, 1e-8)
        self.assertIn("it could take the spend to $0.3000, past the limit of $0.30 ($0.3000 so far", str(stop.exception))
        self.assertEqual((at.total(), len(self.claude.logged(at.path).splitlines())), (0.30, 4))  # the try that was turned away is not entered
        at.budget = 0.300000015  # a limit with half a hundred-millionth on it has room for one more of them, and not for two
        at.reserve(HAIKU, 1e-8)
        with self.assertRaises(self.claude.OverBudget):
            at.reserve(HAIKU, 1e-8)
        self.assertEqual((at.total(), at.left()), (0.30000001, 0))

    def test_only_a_ledger_is_carried_into_a_new_ledger(self):
        """The ninth review: --new-ledger --carry was given the calls log that lay next to the old ledger. No line
        of it is a ledger entry, so it added up to nothing, and the new ledger was made and stood at $0."""
        not_one, line = self.claude.not_a_ledger, lambda **e: json.dumps(e)  # noqa: E731
        good = "\n".join([line(t="x", event="opened"), line(id="a", event="reserved", usd=0.003, model=HAIKU), line(id="a", event="billed", usd=0.001, usage={}),
                          line(id="b", event="reserved", usd=0.003), line(id="b", event="unanswered", why="TimeoutError"),
                          line(id="c", event="reserved", usd=0.003), line(id="c", event="error", status=504, error="other"),
                          line(id="e", event="reserved", usd=0.003), line(id="e", event="bill_unreadable"), "", "  ",
                          line(id="probe", event="billed", usd=0.25, note="a bill with no entry before it")])
        self.assertEqual((not_one(good), not_one(""), not_one(good + "\n")), (None, None, None))
        m = self.model(self.give() + [self.error(504, "other")])
        run_episode(m, seed=0, temp=1.0)
        with open(os.path.join(self.tmp, "cell", "api_calls.jsonl")) as f, open(m.ledger.path) as g:
            calls_log, own = f.read(), g.read()
        self.assertEqual((not_one(calls_log), not_one(own)), (1, None))  # a calls log is not one, and what the adapter writes is
        self.assertEqual(self.claude.ledger_total(calls_log), 0.0)  # (which is how it came to be carried as $0)
        for bad in ("not json", "[1, 2]", "7", "null", "{}", line(id="a", event="sold", usd=1.0), line(id=7, event="billed", usd=0.1), line(event="billed", usd=0.1),
                    line(id="a", event="billed"), line(id="a", event="billed", usd="0.1"), line(id="a", event="reserved", usd=-1), line(id="a", event="billed", usd=True),
                    '{"id": "a", "event": "billed", "usd": NaN}', line(id="a", event=["billed"], usd=0.1), line(id="a", event="billed", usd=0.1)[:-4]):
            self.assertEqual(not_one(good + "\n" + bad + "\n" + good), len(good.split("\n")) + 1, bad)
        folder = os.path.join(self.tmp, "fresh")
        fresh = self.claude.Ledger(os.path.join(folder, "api_spend.jsonl"))
        with self.assertRaises(ValueError) as e:
            fresh.create(calls_log)
        self.assertEqual((str(e.exception), os.path.exists(folder)), ("line 1 is not a line of a spend ledger", False))  # nothing is made
        fresh.create(good)
        self.assertAlmostEqual(fresh.total(), 0.001 + 3 * 0.003 + 0.25, places=12)
        # api_cell.py: no ledger is made of such a file, of an empty one, or of one that is not there
        for name, text, why in (("api_calls.jsonl", calls_log, "is not a spend ledger of this kit (line 1 is not a line of a spend ledger)"),
                                ("empty.jsonl", " \n", "is empty, so there is nothing in it to carry"), ("gone.jsonl", None, "can't be read (FileNotFoundError)")):
            path = os.path.join(self.tmp, name)
            if text is not None:
                with open(path, "w") as f:
                    f.write(text)
            with mock.patch.object(self.claude, "LEDGER", os.path.join(self.tmp, "account2", "api_spend.jsonl")), self.assertRaises(SystemExit) as stop:
                quiet(api_cell.main, ["--new-ledger", "--carry", path])
            self.assertEqual(str(stop.exception.code), f"No ledger was made: {path} {why}.")
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "account2")))
        # The tenth review: --carry "" (a shell variable that was not set) was taken for no --carry at all, and a
        # ledger was made that stood at $0 with $4.999 spent before it.
        for nothing in ("", "  "):
            with mock.patch.object(self.claude, "LEDGER", os.path.join(self.tmp, "account2", "api_spend.jsonl")), self.assertRaises(SystemExit) as stop, \
                    redirect_stderr(io.StringIO()) as said:
                api_cell.main(["--new-ledger", "--carry", nothing])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--carry needs the file of the earlier ledger, and was given nothing", said.getvalue())
            self.assertFalse(os.path.exists(os.path.join(self.tmp, "account2")))
