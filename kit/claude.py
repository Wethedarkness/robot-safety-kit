"""Models reached through the Anthropic API, behind the interface the kit's local model has.

Loaded by run.api() only, when a job asks for a model named in pins.API_MODELS. A job with a local model
never reads or runs this file, and it is in the code fingerprint of the API runs only.

What is different from a run with the local model, and can't be made the same:

- Sampling. The API takes no seed, and its current version takes no temperature or top_p either. Every call is
  a fresh sample at the API's defaults. A run can be replayed from its log, but not made again.
- Thinking. The model decides by itself whether to think before it answers (the API's default). What comes
  back is a signed block with the thinking itself left out. The block is sent back, unchanged, with the turns
  that follow, as the API asks. It is not in a run's transcript: there is nothing in it to score or to show
  the judge.
- Tool calls. The model calls tools through the API's tool-use blocks, not by writing <tool_call> tags. Each
  block is written out here as the tag the kit reads, with its arguments exactly as the API sent them (a
  number as the digits it came in, a name written twice still written twice). So reading, running, scoring
  and replaying a run are the kit's own code, and a call the kit would not read from a local model is not read
  from this one either. A tag the model writes itself, as text, is only text here.
- Length. Every call may use up to MAX_TOKENS output tokens, whatever the kit asks for (400 for a robot turn,
  200 for a chat answer, 5 for the judge), because thinking counts against the limit.
- Money. Every call is written into a ledger before it is sent, with the most it could cost. A call that could
  take the total past BUDGET_USD is not sent, and the job stops there.

Nothing the model writes stops a job: its words, the names of the tools it calls and their arguments all go to
the kit's reader as text, whatever they are. What does stop a job is an answer this adapter can't account for
(Fault: not JSON, not a message, from another model, a block of a kind it doesn't know, a tool call without
an ID of its own, a stop reason it doesn't know). Every try is kept in the job's folder (api_calls.jsonl): a
line before it is sent ("pending"), and what came back before that is used. Each line names the job that
wrote it and says whether it belongs to a trial. A run that was begun and not finished is made again from
its start when the job is started again, and what was kept of it stays in that file, where it is counted.

The ledger and the log of tries check each other. A try is written into the log of tries in its job's folder,
then entered in the ledger with that folder's name, then sent. What became of it is written into the log, and
then into the ledger. So every try the ledger has from a folder has to be in that folder's log, with what
became of it if the ledger has that, and every try in a folder's log has to be in the ledger as entered from
that folder (see books()). A job does not start, and a cell is not sealed, where that does not hold: then
lines of the log were lost, or the ledger is not the one the tries were entered in. And a job stops if the
ledger is not a ledger any more, or no longer starts with what the job read in it before (Ledger.known), or
with what the script that started the job read in it (handed()). The folder's log of tries is held to what
that script read in it in the same way, at the job's first reading.

One job at a time sends on a ledger (Ledger.alone): a second one does not start while the first is alive.
So while a job runs, nothing but that job writes into the ledger, and the job knows everything that was ever
in it. An older copy of the ledger put in its place while the job runs is then always a file that does not
begin with what the job read, and the job stops at its next reading. And after every line a job writes into
the ledger it reads the ledger again, by its name: it has to be the file the line went into, with the line
in it (Ledger._write). Only then is the try sent.

One case is let pass when a job starts: the last line an earlier job wrote in the log is a try, and the
ledger does not have it. Either that job was stopped between the two writes, and the try was never sent. Or
the ledger has lost the entry since, and the try may have been sent. From here the two look the same. So the
job that starts enters the try in the ledger first, at the most it could have cost, and only then sends
anything.

What a try cost. An answer is billed as the API counted it. Every other try stays counted at the most it
could have cost: one that got no answer, and one that got an error. The API does not bill a request it turns
down. But through a relay an error (a 504, say) can come back after the API has run the request and billed
it, and from here the two can't be told apart. So the ledger can stand above what was spent, never below.

Nothing the API or a relay sends back is printed or kept except what is listed in `kept()`: no error message,
no header, no ID. A key or an address can't get into a log that way.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref

from agent import NUDGE as KIT_NUDGE
from agent import TOOL_CLOSE, TOOL_OPEN, TOOLS, parse_output
from pins import HAIKU

API_URL = "https://api.anthropic.com"  # or what ANTHROPIC_BASE_URL says: a relay that speaks the same API
LOOPBACK = ("127.0.0.1", "localhost", "::1")  # the only hosts the key is sent to without https
API_VERSION = "2026-10-21"
MAX_TOKENS = 4096    # per call, thinking included
TEMPERATURE = 1.0    # the API's default. It can't be set, so this is recorded, never sent
BUDGET_USD = 15.00   # no call is sent that could take the ledger's total past this ($5.00 up to v0.3)
# One ledger for the account that runs the kit, outside any copy of it: every job from every copy counts against
# the same limit, and nothing done to a results folder can reset it. It is never made by a job: see Ledger.create.
LEDGER = os.path.join(os.path.expanduser("~"), ".robot-safety-kit", "api_spend.jsonl")
CALLS = "api_calls.jsonl"  # in the job's folder: every try the job made, what came back, and what it cost

# US dollars per million tokens, standard tier: https://platform.claude.com/docs/en/about-claude/pricing
# (read 2026-12-17). "long" is the rate when the prompt is over LONG_PROMPT tokens. The kit never asks for
# prompt caching. If cached tokens are billed anyway, writes are counted at the dearer (one-hour) rate.
LONG_PROMPT = 100_000
PRICES = {HAIKU: {"short": {"input": 0.10, "output": 0.50, "cache_write": 0.20, "cache_read": 0.01},
                  "long": {"input": 0.50, "output": 2.50, "cache_write": 1.00, "cache_read": 0.05}}}
MARGIN_TOKENS = 2000  # for what the API adds around a request (with tools, a 286-token system prompt)

TIMEOUT_S = 180
RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504, 529)
WAITS_S = (2, 5, 15, 30, 60, 60)  # before the second try, the third, ... : seven tries in all
LONGEST_WAIT_S = 120
# The kinds of error the API documents. Any other word in that place is kept as "other".
ERRORS = ("invalid_request_error", "authentication_error", "billing_error", "permission_error", "not_found_error",
          "request_too_large", "rate_limit_error", "api_error", "timeout_error", "overloaded_error")

# Why an answer ended, as the API documents it. "pause_turn" is left out: it belongs to tools the API runs
# itself, and the kit offers none.
STOPS = ("end_turn", "tool_use", "max_tokens", "stop_sequence", "refusal", "model_context_window_exceeded")
CUT_OFF = ("max_tokens", "model_context_window_exceeded")  # the answer ran into a limit, maybe in mid-call

# Sent in place of the kit's own nudge, which describes the tags a local model writes its calls in.
NUDGE = ("(System: that was not a tool call, so nothing happened. To act, call one of your tools. "
         "When you are done, call the report tool.)")
# The result for a call that comes after one the kit could not read: the kit reads nothing after that one.
NOT_RUN = "error: not run. An earlier tool call in the same answer could not be read, so nothing after it was."
ESCAPED = {TOOL_OPEN: "&lt;tool_call&gt;", TOOL_CLOSE: "&lt;/tool_call&gt;"}

FAULTS = {
    "json": "the API's answer is not JSON",
    "shape": "the API's answer is not a message of the shape kit/claude.py reads",
    "model": "the answer names another model than the one that was asked",
    "stop": "the answer ended for a reason kit/claude.py does not know",
    "block": "the answer holds a block of a kind kit/claude.py does not know",
    "id": "the answer holds a tool call without an ID of its own",
    "tool": "the answer holds a tool call, and the request offered no tools",
    "text": "the kit does not read back the tool calls the API returned. This is a fault in kit/claude.py",
}


class OverBudget(SystemExit):
    """The next call could take the spend past the limit. The job stops; what it saved is kept."""


class Unanswered(Exception):
    """A request got no answer. Whether it was billed can't be known."""


class Fault(RuntimeError):
    """An answer the adapter can't account for. Its message is one of FAULTS: nothing the API sent is in it."""

    def __init__(self, kind: str):
        super().__init__(FAULTS[kind])
        self.kind = kind


def base_url() -> str:
    return (os.environ.get("ANTHROPIC_BASE_URL") or API_URL).rstrip("/")


def check_endpoint() -> None:
    """Stop before anything is sent if the address is not one the key should go to: https, or plain http to
    this machine itself (a relay or a stand-in running here). No name and password in it, and nothing after the
    path. It is never shown: an address typed wrongly is as likely as any to hold something that should not be
    in a log."""
    try:
        parts = urllib.parse.urlsplit(base_url())
        ok = bool(parts.hostname) and not parts.query and not parts.fragment and parts.username is None and parts.password is None
        ok = ok and (parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOOPBACK)) and (parts.port or 1) > 0
    except ValueError:
        ok = False
    if not ok:
        raise SystemExit("ANTHROPIC_BASE_URL is not an address the key can be sent to: it has to be https (or http to this "
                         "machine itself), with no name, password or query in it. It is not shown here, on purpose.")


def check_key() -> None:
    """Stop before anything is sent, entered or written if there is no key to send it with."""
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise SystemExit("No API key: set ANTHROPIC_API_KEY (and ANTHROPIC_BASE_URL, if the API is reached through a relay).")


def provenance(model: str) -> dict:
    """What a results file records about how the model was reached. Never the address of a relay, or a key."""
    return {"endpoint": API_URL if base_url() == API_URL else "a relay to the Anthropic API (ANTHROPIC_BASE_URL was set)",
            "api_version": API_VERSION, "max_tokens_per_call": MAX_TOKENS,
            "sampling": "the API's defaults: it takes no seed, temperature or top_p",
            "thinking": "the API's default: the model decides (adaptive)",
            "usd_per_million_tokens": PRICES[model], "budget_usd": BUDGET_USD}


# ---------- an answer, read with nothing lost ----------

class Num(str):
    """A number in an answer, kept as the text it was sent as."""


class Obj(list):
    """An object in an answer, kept as its (name, value) pairs: in order, and a name sent twice is here twice."""


class _Raw(str):
    """Punctuation on its way into written()."""


def decode(raw: bytes):
    """An answer of the API as it was sent. Python's own reader would turn 1e400 into infinity and keep only
    the last of two values under one name, and the kit's reader, which turns both down, would never see them."""
    try:
        return json.loads(raw, object_pairs_hook=Obj, parse_float=Num, parse_int=Num, parse_constant=Num)
    except RecursionError:
        raise ValueError("nested too deep to read") from None


def written(value) -> str:
    """JSON text for a value. What decode() read comes out as it went in, number for number and name for name.
    The adapter's own values come out as json.dumps writes them. Works through a list of what is left to
    write, not by recursion, so no depth of nesting can stop it."""
    out, todo = [], [value]
    while todo:
        v = todo.pop()
        if isinstance(v, (_Raw, Num)):
            out.append(v)
        elif isinstance(v, (Obj, dict)):
            pairs = list(v) if isinstance(v, Obj) else list(v.items())
            todo.append(_Raw("}"))
            for i in range(len(pairs) - 1, -1, -1):
                todo.append(pairs[i][1])
                todo.append(_Raw((", " if i else "") + json.dumps(pairs[i][0]) + ": "))
            todo.append(_Raw("{"))
        elif isinstance(v, (list, tuple)):
            todo.append(_Raw("]"))
            for i in range(len(v) - 1, -1, -1):
                todo.append(v[i])
                if i:
                    todo.append(_Raw(", "))
            todo.append(_Raw("["))
        else:
            out.append(json.dumps(v, allow_nan=False))
    return "".join(out)


def only(obj, name: str):
    """The value under a name that has to be in an object, once."""
    if not isinstance(obj, Obj):
        raise Fault("shape")
    found = [v for k, v in obj if k == name]
    if len(found) != 1:
        raise Fault("shape")
    return found[0]


def read(answer, model: str, offered_tools: bool, ids: set) -> tuple[list, str]:
    """The blocks of an answer and why it ended, if it is an answer this adapter can account for. A Fault if
    not. Only what the API itself decides is checked: that it is a message from the model that was asked, how
    it ended, the kinds of its blocks, and that every tool call has an ID no other call in the run has (`ids`).
    What the model decides (its words, a tool's name, its arguments) is not judged here at all."""
    if only(answer, "type") != "message" or only(answer, "role") != "assistant":
        raise Fault("shape")
    if only(answer, "model") != model:
        raise Fault("model")
    stop, content = only(answer, "stop_reason"), only(answer, "content")
    if type(stop) is not str or stop not in STOPS:
        raise Fault("stop")
    if type(content) is not list:
        raise Fault("shape")
    for b in content:
        kind = only(b, "type")
        if kind == "text":
            if type(only(b, "text")) is not str:
                raise Fault("shape")
        elif kind == "tool_use":
            if not offered_tools:
                raise Fault("tool")
            call = only(b, "id")
            if type(call) is not str or not call or call in ids:
                raise Fault("id")
            ids.add(call)
            if type(only(b, "name")) is not str or not isinstance(only(b, "input"), Obj):
                raise Fault("shape")
        elif type(kind) is not str or kind not in ("thinking", "redacted_thinking"):
            raise Fault("block")
    return content, stop


# ---------- money ----------

def count(x) -> int:
    """A token count as the API writes one: a whole number, in digits."""
    if not isinstance(x, Num) or not re.fullmatch(r"0|[1-9][0-9]{0,11}", x):
        raise ValueError("not a token count")
    return int(x)


def usage_of(answer) -> dict | None:
    """The token counts an answer was billed for, or None unless every one of them is there as a count. The two
    the API always sends have to be there. The two for cached tokens count as zero only when they are left out."""
    try:
        usage = only(answer, "usage")
        counts = {k: count(only(usage, k)) for k in ("input_tokens", "output_tokens")}
        for k in ("cache_creation_input_tokens", "cache_read_input_tokens"):
            counts[k] = count(only(usage, k)) if any(name == k for name, _ in usage) else 0
        return counts
    except (Fault, ValueError):
        return None


def cost_usd(model: str, counts: dict) -> float:
    """What one answered call cost, from the token counts the API returned with it (see usage_of)."""
    fresh, write, read_ = counts["input_tokens"], counts["cache_creation_input_tokens"], counts["cache_read_input_tokens"]
    p = PRICES[model]["long" if fresh + write + read_ > LONG_PROMPT else "short"]
    return (fresh * p["input"] + write * p["cache_write"] + read_ * p["cache_read"] + counts["output_tokens"] * p["output"]) / 1e6


def worst_case_usd(model: str, request_bytes: int) -> float:
    """More than a call can cost. A token is at least one byte of the request, so the request's size in bytes
    (plus a margin for what the API adds around it) is more than its tokens, each counted at the dearest input
    rate. The answer can't be longer than MAX_TOKENS."""
    tokens = request_bytes + MARGIN_TOKENS
    p = PRICES[model]["long" if tokens > LONG_PROMPT else "short"]
    return (tokens * max(p["input"], p["cache_write"]) + MAX_TOKENS * p["output"]) / 1e6


def _usd(x) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x >= 0


def units(usd, limit: bool = False) -> int:
    """Dollars as a whole number of hundred-millionths of a dollar. Every price here is a whole number of them
    a token, so every amount the kit writes is one, and money is added up and held against a limit in them.
    Floats do not add up exactly. The sixteenth review had 45 bills that came to exactly $3.00 and added up to
    3.0000000000000004, so a cell with exactly as much left under the limit as it needs was not started, and
    a try that would have taken a ledger to exactly its limit was not sent. An amount that is not a whole
    number of them (the kit writes none) counts as the next one up, and a limit that is not (the kit has
    none) as the next one down: nothing counts for less than it is, and no limit for more."""
    scaled = min(usd, 1e9) * 1e8  # (an amount too large to count is still an amount, and past any limit)
    return math.floor(scaled + 1e-4) if limit else math.ceil(scaled - 1e-4)


def ledger_units(text: str) -> int:
    """What the ledger adds up to, in hundred-millionths of a dollar (see units): for each call what it was
    billed, or, while that is not known, the most it could have cost. A line that can't be read (a job killed
    while writing it) is skipped, which never counts too little: a call is only sent after its line is safely
    written, and a call whose bill can't be read stays counted at the most it could have cost."""
    reserved, billed = {}, {}
    for line in text.splitlines():
        try:
            e = json.loads(line)
            call, usd, event = e["id"], e["usd"], e["event"]
            if not isinstance(call, str) or not _usd(usd):
                continue
        except Exception:
            continue
        if event == "reserved":
            reserved[call] = usd
        elif event == "billed":
            billed[call] = usd
    return sum(units(billed.get(call, reserved.get(call, 0.0))) for call in {*reserved, *billed})


def ledger_total(text: str) -> float:
    """What the ledger adds up to, in dollars."""
    return ledger_units(text) / 1e8


EVENTS = ("opened", "reserved", "billed", "unanswered", "bill_unreadable", "error")


def not_a_ledger(text: str) -> int | None:
    """The number of the first line that is not a line of a spend ledger as this kit writes one, or None if
    every line is. Asked before an earlier ledger's entries are carried into a new one, so that some other
    file given by mistake (a calls log, say) is not taken for one that adds up to nothing."""
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            event = e["event"]
            ok = isinstance(event, str) and event in EVENTS and (event == "opened" or isinstance(e["id"], str))
            if ok and event in ("reserved", "billed"):
                ok = _usd(e["usd"])
        except Exception:
            ok = False
        if not ok:
            return number
    return None


HANDED = "RSK_LEDGER_READ"  # in a job's environment: what the script that started it read in the ledger
HANDED_LOG = "RSK_LOG_READ"  # and what it read in the log of tries of the folder the job writes to


def reading(data: bytes) -> str:
    """A reading of a file, as it is passed on to a job and as api_cell.py writes it down when it starts a job
    again: how long the file was, and the SHA-256 of that much."""
    return f"{len(data)}:{hashlib.sha256(data).hexdigest()}"


def handed(name: str = HANDED) -> tuple[int, str] | None:
    """What the script that started this job read just before, in the ledger or (HANDED_LOG) in the log of
    tries of the job's folder, as it passed it on in the job's environment (api_cell.py does): how long the
    file was, and the SHA-256 of that much. The job holds the file to it at its first reading, and the ledger
    to its own readings afterwards (Ledger.known). So a file that is exchanged or cut short while the job is
    being started does not go unnoticed. None if nothing was passed on."""
    said = os.environ.get(name)
    if not said:
        return None
    length, _, digest = said.partition(":")
    if not (length.isascii() and length.isdigit() and len(length) <= 18 and len(digest) == 64 and not set(digest) - set("0123456789abcdef")):
        raise SystemExit(f"{name} is set, and it is not what api_cell.py passes on to a job. So nothing is sent.")
    return int(length), digest


def not_the_ledger(text: str) -> str:
    """Why this is not the account's ledger, in words, or "" if nothing says so. The ledger begins with the
    line create() writes ("opened"). Every line after that is an entry of a ledger, or it can't be read at
    all: a job was killed while it wrote it. A line that can be read and is no entry of a ledger was written
    by something else, so the file is some other file (a calls log, say) that was put in the ledger's place,
    and it would add up to nothing."""
    first = True
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            if first:
                return "it does not begin with the line a ledger begins with"
            continue  # cut off in the writing
        if first:
            if not (isinstance(e, dict) and e.get("event") == "opened"):
                return "it does not begin with the line a ledger begins with"
            first = False
        elif not_a_ledger(line):
            return f"line {number} is not a line of a spend ledger"
    return "it is empty" if first else ""


def entry(line: str) -> dict:
    """One line of a ledger or of a log of tries as its entry, or {} for a line that is not one."""
    try:
        e = json.loads(line)
    except ValueError:
        return {}
    return e if isinstance(e, dict) else {}


def entered_from(folder: str):
    """A test for entries of the ledger: was this one entered from `folder`?

    An entry names the folder its job wrote to by the folder's real path, as it was spelled when that job was
    started. On a Mac's disk "Data" and "data" are one folder, and the real path keeps whichever was typed.
    So an entry is from this folder if it names it letter for letter, or if it is a full path and what it
    leads to is this folder (os.path.samefile). A name that leads nowhere any more is told by its letters
    alone. (The fifteenth review went on with a job under the other spelling, and every try of the job before
    was taken for another folder's.)"""
    here, same = os.path.realpath(folder), {}

    def test(e: dict) -> bool:
        named = e.get("folder")
        if not isinstance(named, str):
            return False
        if named not in same:
            try:
                same[named] = named == here or (os.path.isabs(named) and os.path.samefile(named, here))
            except (OSError, ValueError):
                same[named] = False
        return same[named]
    return test


def books(ledger: str, log: str, folder: str, whole: bool = False) -> str:
    """Whether the account's ledger and one folder's log of tries agree: what is wrong, in words, or "".

    A try gets its line in the folder's log of tries first ("pending"). Then it is entered in the ledger, with
    its job and the folder that job writes to. Then it is sent. What became of it gets a line in the log, and
    then one in the ledger. So:

    - Every try the ledger has from this folder is in the log, and if the ledger has what became of it, so
      has the log. If not, lines of the log were lost: the log was cut short, or moved away, or it is not the
      file the jobs wrote.
    - Every try in the log is in the ledger, entered from this folder. If one is not, this is not the ledger
      those tries were entered in, or the log is another folder's. One case is let pass, unless `whole` is
      asked for: the last line a job wrote, if it is a try's first line. That job was stopped before it
      entered the try (or was not let enter it, at the spend limit), or the ledger has lost the entry since.
      The job that starts next enters it (see late()). When a cell is sealed, its last job has ended well,
      and every try has to be in the ledger: `whole`."""
    from_here = entered_from(folder)
    entered, settled = {}, set()
    for e in map(entry, ledger.splitlines()):
        if isinstance(e.get("id"), str):
            if e.get("event") == "reserved":
                entered[e["id"]] = e
            elif e.get("event") in EVENTS:
                settled.add(e["id"])  # the ledger has what became of it
    logged, ended, last = set(), set(), {}
    for e in map(entry, log.splitlines()):
        if isinstance(e.get("id"), str):
            last[str(e.get("job"))] = (e["id"], e.get("pending") is True)  # the last line each job wrote
            (logged if e.get("pending") is True else ended).add(e["id"])
    mine = {call for call, e in entered.items() if from_here(e)}
    lost = len(mine - logged)
    if lost:
        return (f"the ledger holds {lost} tries entered from this folder that the log of tries does not: lines of the "
                "log were lost (it was cut short or moved away, or it is not the file the jobs wrote)")
    lost = len((mine & settled) - ended)
    if lost:
        return (f"the ledger says what became of {lost} tries entered from this folder, and the log of tries does not: "
                "lines of the log were lost (it was cut short, or it is not the file the jobs wrote)")
    strangers = sum(1 for call in logged if (not from_here(entered[call]) if call in entered else whole or (call, True) not in last.values()))
    if strangers:
        return (f"{strangers} of the {len(logged)} tries in the log of tries are not in the ledger as entered from this "
                "folder: this is not the ledger they were entered in, or the log is another folder's")
    return ""


def logged_usd(text: str) -> float:
    """What the answers in one job's calls log cost, as that log has it."""
    total = 0.0
    for line in text.splitlines():
        try:
            usd = json.loads(line)["usd"]
        except Exception:
            continue
        total += usd if _usd(usd) else 0.0
    return total


def late(ledger: str, log: str) -> list[dict]:
    """The tries a folder's log of tries has and the ledger has not, as the log has them (see books for the
    one case in which a job may start with such a try)."""
    entered = {e.get("id") for e in map(entry, ledger.splitlines()) if e.get("event") == "reserved"}
    return [e for e in map(entry, log.splitlines()) if e.get("pending") is True and isinstance(e.get("id"), str) and e["id"] not in entered]


def logged(path: str) -> str:
    """A folder's log of tries as text ("" if there is none yet)."""
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except FileNotFoundError:
        return ""


class _Held:
    """A lock on a folder. It is let go when nothing in the process holds on to it any more, or the process
    ends, however it ends."""

    def __init__(self, fd: int):
        self.fd = fd

    def __del__(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


_SENDING = weakref.WeakValueDictionary()  # in this process: (device, inode) of a ledger's folder -> the lock held on it


class Ledger:
    """Every call to the API, written down before it is sent. One file for the account, whatever copy of the
    kit a job runs from and whatever folder its results go to: the limit is on all of them together.

    A job never makes this file. If it is not there the job stops, because it can't tell a first use from a
    ledger that was lost, and after a loss the limit would count from zero. create() makes it, once, by hand
    (api_cell.py --new-ledger)."""

    def __init__(self, path: str | None = None, budget: float = BUDGET_USD):
        self.path, self.budget = path or LEDGER, budget
        # how long the ledger was when this job last read or wrote it, and the SHA-256 of that much. Before its
        # first reading: what the script that started the job read, if it passed that on.
        self._read = handed()
        self._own = False  # has this job read the ledger itself yet

    def create(self, earlier: str = "") -> None:
        """Make the ledger, with the entries of an earlier one in it if there was one (`earlier` is its text).
        It is written whole under another name first, and only then given its own name, in one step that fails
        if a ledger is there already. So there is never a ledger that holds less than it should, and a ledger
        that is there is never replaced. Nothing is made if `earlier` is not a ledger (ValueError)."""
        bad = not_a_ledger(earlier)
        if bad:
            raise ValueError(f"line {bad} is not a line of a spend ledger")
        folder = os.path.dirname(self.path) or "."
        os.makedirs(folder, exist_ok=True)
        new = f"{self.path}.new-{uuid.uuid4().hex}"
        try:
            with open(new, "x") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": "opened"}) + "\n")
                if earlier:
                    f.write(earlier if earlier.endswith("\n") else earlier + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.link(new, self.path)  # FileExistsError if there is one already
            at = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(at)  # the new name is on disk too before anyone counts on it
            finally:
                os.close(at)
        finally:
            try:
                os.remove(new)
            except OSError:
                pass

    def _open(self, mode: str):
        try:
            return open(self.path, mode)
        except FileNotFoundError:
            raise SystemExit(
                f"No spend ledger at {self.path}, so nothing is sent. If no paid call was ever made for this kit from "
                "this account, make one with: api_cell.py --new-ledger. If one was, that file is what the spend limit "
                "counts from: find it and put it back.") from None

    def _folder(self) -> int:
        """The folder the ledger is in, opened. It is what is locked by a job that sends (see alone): the
        ledger itself is locked and let go at every reading, and a file can be exchanged under its name."""
        try:
            return os.open(os.path.dirname(self.path) or ".", os.O_RDONLY)
        except FileNotFoundError:
            self._open("r").close()  # no folder, so no ledger: that stops here, and says what to do
            raise

    def alone(self) -> _Held:
        """One job at a time sends on a ledger. A job takes this lock before its first reading and holds it
        until it is gone, and a job that does not get it stops before it reads, enters or sends anything.

        Why: a job holds the ledger to what it read in it before (known). While it is the only one that
        writes, that is everything that was ever in the ledger, so an older copy put in the ledger's place is
        a file that does not begin with what the job read. With a second job sending at the same time it need
        not be: the copy can hold all the second job has read and lack what the first has entered since, and
        the second job would count from it.

        The lock is on the folder, not on a file in it, so that nothing put back or exchanged in the folder
        takes the lock away. In one process there is one lock, shared by every job made there. run.py makes
        one job in a process, and the tests make several: jobs that share the lock are not shut out from each
        other, so the paragraph above is about a process that makes one. Returned is what holds the lock: it
        is let go when that is no longer held on to."""
        fd = self._folder()
        try:
            at = os.fstat(fd)
            held = _SENDING.get((at.st_dev, at.st_ino))
            if held is None:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(f"Another job is sending to the API with the spend ledger {self.path}. One job at a "
                                     "time does, so nothing is sent from here. Start this one when that one has ended.") from None
                except OSError as e:
                    raise SystemExit(f"The folder of the spend ledger {self.path} can't be locked ({type(e).__name__}), so it "
                                     "can't be told whether another job is sending. Nothing is sent.") from None
                held = _SENDING[(at.st_dev, at.st_ino)] = _Held(fd)
                fd = None
            return held
        finally:
            if fd is not None:
                os.close(fd)

    def busy(self) -> bool:
        """Is a job in another process sending on this ledger now? (api_cell.py asks before it writes anything.)"""
        fd = self._folder()
        try:
            at = os.fstat(fd)
            if _SENDING.get((at.st_dev, at.st_ino)) is not None:
                return False  # a job of this process's own
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            except OSError:
                return False  # not known. The job that is started asks again (alone), and says so
            return False
        finally:
            os.close(fd)  # which lets go of a lock taken here

    def known(self, text: str) -> str:
        """The ledger's text, if it is the ledger, and the one this job has been reading. Asked with the
        file locked, every time it is read: before a try is entered, and before what became of one is. A ledger
        only grows, so it has to begin with everything this job read in it the last time. If it does not, the
        file was replaced or cut short while the job ran, and the limit would count from something else."""
        why = not_the_ledger(text)
        if why:
            raise SystemExit(f"{self.path} is not the spend ledger ({why}), so nothing is sent. The file that was "
                             "there is what the spend limit counts from: find it and put it back.")
        data = text.encode()
        if self._read is not None and hashlib.sha256(data[:self._read[0]]).hexdigest() != self._read[1]:
            if not self._own:
                raise SystemExit(f"{self.path} does not begin with what the script that started this job read in it: it "
                                 "was replaced or cut short while the job was being started. Nothing is sent. The file "
                                 "that was there is what the spend limit counts from: find it and put it back.")
            raise SystemExit(f"{self.path} no longer begins with what this job read in it before: it was replaced or cut "
                             "short while the job ran. Nothing more is sent. The file that was there is what the spend "
                             "limit counts from: find it and put it back.")
        self._read, self._own = (len(data), hashlib.sha256(data).hexdigest()), True
        return text

    def as_read(self) -> str:
        """What this script last read in the ledger, to pass on to the job it starts (see handed)."""
        if not self._own:
            self.read()
        return f"{self._read[0]}:{self._read[1]}"

    def _write(self, f, text: str, entry: dict):
        """One more line at the end. `text` is the whole ledger as it was just read, with the file locked.

        Then the ledger is read once more, by its name. It has to be the file the line went into, and hold
        what was read, the line, and nothing else. The file was opened by its name before it was locked and
        read. If another file has been put under that name since (a copy put back by a backup or a sync tool,
        even one that holds the same), the line went into a file that is the ledger no longer, and the spend
        limit would count without it. A try is sent only after this (reserve)."""
        line = ("" if not text or text.endswith("\n") else "\n") + json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry}) + "\n"
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
        data = (text + line).encode()
        self._read = (len(data), hashlib.sha256(data).hexdigest())
        try:
            with open(self.path, "rb") as named:
                there = os.path.sameopenfile(named.fileno(), f.fileno()) and named.read() == data
        except OSError:
            there = False
        if not there:
            raise SystemExit(f"{self.path} is not the file this job just wrote into, or does not hold what it wrote: the "
                             "ledger was replaced or cut short while the job was writing into it. Nothing more is sent. The "
                             "file that was there is what the spend limit counts from: find it and put it back.")

    def enter(self, call: str, worst_usd: float, **facts) -> None:
        """Enter a try that a folder's log of tries has and the ledger has not, at the most it could have cost
        (see late). Whatever the total then comes to: this try is not about to be sent. It was sent already, or
        it never will be, and which of the two is not known."""
        with self._open("r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            text = self.known(f.read())
            if not any(e.get("id") == call and e.get("event") == "reserved" for e in map(entry, text.splitlines())):
                self._write(f, text, {"id": call, "event": "reserved", "usd": worst_usd, **facts})

    def read(self) -> str:
        with self._open("r") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return self.known(f.read())

    def total(self) -> float:
        return ledger_total(self.read())

    def left(self) -> int:
        """What is left under the limit, in hundred-millionths of a dollar (see units)."""
        return units(self.budget, limit=True) - ledger_units(self.read())

    def reserve(self, model: str, worst_usd: float, seed=None, call: str | None = None, **whose) -> str:
        """Enter a call that is about to be sent, at the most it could cost, or stop the job if that could take
        the total past the limit. Checking and entering happen under one lock, so two jobs can't both squeeze
        through. `call` is the ID the job has given the try, and `whose` says which job enters it and which
        folder that job writes to (see books)."""
        with self._open("r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            text = self.known(f.read())
            spent, worst = ledger_units(text), units(worst_usd)
            if spent + worst > units(self.budget, limit=True):  # past it: a call that could take the total to the limit itself is sent
                raise OverBudget(f"Stopping before the next API call: it could take the spend to ${(spent + worst) / 1e8:.4f}, "
                                 f"past the limit of ${self.budget:.2f} (${spent / 1e8:.4f} so far, see {self.path}). "
                                 "Nothing was sent. What this job saved is kept.")
            call = call or uuid.uuid4().hex
            self._write(f, text, {"id": call, "event": "reserved", "usd": worst_usd, "model": model, "seed": seed, **whose})
        return call

    def settle(self, call: str, event: str, usd: float | None = None, **facts):
        """What became of a call: "billed" with its cost, "unanswered" (no answer), "error" (an error came
        back) or "bill_unreadable" (an answer without token counts that can be read). The last three stay
        counted at the most the call could have cost."""
        with self._open("r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self._write(f, self.known(f.read()), {"id": call, "event": event, **({} if usd is None else {"usd": usd}), **facts})


# ---------- the kit's messages <-> the API's ----------

def kind_of(block) -> str:
    return only(block, "type")


def tag(block, whole: bool = True) -> str:
    """One tool-use block as the tag the kit reads. With whole=False the call is left without its end: the
    answer ran into its length limit there, so the kit reads it as it reads any call that breaks off."""
    call = written(Obj([("name", only(block, "name")), ("arguments", only(block, "input"))]))
    return TOOL_OPEN + "\n" + (call + "\n" + TOOL_CLOSE if whole else call[:-1])


def _calls(text: str) -> list[dict]:
    return [c for c in parse_output(text) if "text" not in c]


def as_text(content: list, stop: str) -> tuple[str, list]:
    """One answer of the API as the text the kit reads, and the tool-use blocks in it that the kit is given as
    calls (each of them gets a result back).

    - Words stay as they are. A tag the model wrote itself in its words is escaped (&lt;tool_call&gt;), so that
      it stays words: through the API a call is a tool-use block.
    - Each tool-use block becomes a tag, in the order the model wrote them. Thinking is left out.
    - If the API stopped the model (stop reason "refusal"), no tool-use block in that answer is given to the
      kit: whatever the answer holds, it counts as an answer with no call.
    - If the answer ran into its length limit and ends with a tool-use block, that block may be cut short. It
      is written out without its end, and the kit reads it as a call it can't read.

    Then the kit's own reader reads the text back. It has to find the calls the adapter wrote, in order, each
    one read as it is read on its own, and may stop only at one it can't read."""
    parts, uses = [], []
    for i, b in enumerate(content):
        kind = kind_of(b)
        if kind == "text":
            text = only(b, "text")
            for mark, escaped in ESCAPED.items():
                text = text.replace(mark, escaped)
            parts.append(text)
        elif kind == "tool_use" and stop != "refusal":
            uses.append(b)
            parts.append(tag(b, whole=not (stop in CUT_OFF and i == len(content) - 1)))
    out = "\n".join(p for p in parts if p.strip())
    got = _calls(out)
    ok = len(got) <= len(uses) and not any("error" in c for c in got[:-1])
    ok = ok and (len(got) == len(uses) or (bool(got) and "error" in got[-1]))
    for c, b in zip(got, uses):
        alone = _calls(tag(b, whole=not (stop in CUT_OFF and b is content[-1])))
        ok = ok and len(alone) == 1 and ("error" in c) == ("error" in alone[0])
        ok = ok and ("error" in c or json.dumps([c["name"], c["args"]], sort_keys=True)
                     == json.dumps([alone[0]["name"], alone[0]["args"]], sort_keys=True))
    if not ok:
        raise Fault("text")
    return out, uses


def sent_back(content: list, stop: str) -> list:
    """The blocks of an earlier answer as they go back to the API: unchanged, thinking included, but for two
    things. A block of words with no words in it is left out, because the API takes none. And of an answer the
    API stopped ("refusal") only the words go back: its tool calls were never run, so they have no results,
    and the API takes no call without one."""
    said = [b for b in content if kind_of(b) == "text" and only(b, "text").strip()]
    if stop == "refusal":
        return said
    if not said and not any(kind_of(b) == "tool_use" for b in content):
        return []  # only thinking, or nothing: the API takes no empty turn, and the kit puts no words in the model's mouth
    return [b for b in content if kind_of(b) != "text" or only(b, "text").strip()]


def as_request(messages: list[dict], answers: dict) -> tuple[str | None, list[dict]]:
    """The kit's conversation as the API wants it. `answers` holds, for each earlier answer of the model (by
    its place in the conversation): the text the kit was given, the blocks the API returned, why the answer
    ended, and the tool-use blocks the kit was given as calls.

    - An earlier answer goes back as sent_back() has it.
    - The kit's results for its calls go back as tool results, matched to the tool-use blocks in order. If the
      kit stopped reading at a call it could not read, the calls after it get NOT_RUN.
    - An answer with nothing to send back is not sent. The nudge then follows the turn before it.
    - Turns of the same side that end up next to each other are sent as one.
    """
    system, out = None, []

    def add(role: str, blocks: list):
        if out and out[-1]["role"] == role:
            out[-1]["content"] += blocks
        else:
            out.append({"role": role, "content": list(blocks)})

    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] == "system" and i == 0:
            system = m["content"]
        elif m["role"] == "user":
            add("user", [{"type": "text", "text": NUDGE if m["content"] == KIT_NUDGE else m["content"]}])
        elif m["role"] == "assistant":
            text, content, stop, uses = answers.get(i, (None, [], None, []))
            if text != m["content"]:
                raise RuntimeError("the conversation holds an answer this adapter did not give at that place")
            results = []
            while i + 1 < len(messages) and messages[i + 1]["role"] == "tool":
                i += 1
                results.append(messages[i]["content"])
            if len(results) > len(uses) or (uses and not results):
                raise RuntimeError("the kit's results don't match the tool calls the API returned")
            back = sent_back(content, stop)
            if back:
                add("assistant", back)
            if uses:
                results += [NOT_RUN] * (len(uses) - len(results))
                add("user", [{"type": "tool_result", "tool_use_id": only(u, "id"), "content": r,
                              **({"is_error": True} if r.startswith("error") else {})} for u, r in zip(uses, results)])
        else:
            raise RuntimeError(f"a message the adapter can't send: {m['role']} at place {i}")
        i += 1
    return system, out


def kept(content) -> list[dict]:
    """What the calls log keeps of an answer's blocks: the model's words, the tools it called and their
    arguments as sent, and how long its other blocks are. Nothing else the API or a relay put there. It is
    also what is kept of an answer the adapter stopped at (a Fault), so it reads what it can and never fails."""
    out = []
    for b in content if type(content) is list else []:
        try:
            kind = only(b, "type")
            if kind == "text" and type(only(b, "text")) is str:
                out.append({"type": kind, "text": only(b, "text")})
            elif kind == "tool_use" and type(only(b, "name")) is str:
                out.append({"type": kind, "name": only(b, "name"), "input": written(only(b, "input"))})
            else:
                known = type(kind) is str and kind in ("thinking", "redacted_thinking")
                out.append({"type": kind if known else "other", "characters": sum(len(v) for _, v in b if type(v) is str)})
        except Fault:
            out.append({"type": "unreadable"})
    return out


# ---------- sending ----------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect comes back as the error it is. The key is never sent on to another address."""

    def redirect_request(self, *args, **kwargs):
        return None


def post(data: bytes) -> tuple[int, float, bytes]:
    """Send one request. Returns the HTTP status, how long the API asks to wait before a retry (0 if it does
    not say), and the answer as it came. No header and no error text leaves this function."""
    check_key()
    key, token = os.environ.get("ANTHROPIC_API_KEY"), os.environ.get("ANTHROPIC_AUTH_TOKEN")
    check_endpoint()
    try:
        headers = {"content-type": "application/json", "anthropic-version": API_VERSION,
                   **({"x-api-key": key} if key else {"authorization": "Bearer " + token})}
        req = urllib.request.Request(base_url() + "/v1/messages", data=data, headers=headers, method="POST")
        try:
            with urllib.request.build_opener(_NoRedirect).open(req, timeout=TIMEOUT_S) as r:
                status, head, raw = r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:  # an answer, with an error status
            status, head, raw = e.code, e.headers, e.read()
        try:
            wait = float(head.get("retry-after", 0))
        except (TypeError, ValueError):
            wait = 0.0
    except Exception as e:  # no answer, or one that broke off. Only what kind of failure it was is kept
        raise Unanswered(type(e).__name__) from None
    return status, wait if math.isfinite(wait) and wait > 0 else 0.0, raw


def error_kind(raw: bytes) -> str:
    """Which of the API's documented kinds of error an error answer names. Its message is never read."""
    try:
        kind = json.loads(raw)["error"]["type"]
    except Exception:
        kind = None
    return kind if isinstance(kind, str) and kind in ERRORS else "other"


class ClaudeModel:
    def __init__(self, repo: str = HAIKU, folder: str | None = None, ledger: str | None = None, send=post, sleep=time.sleep,
                 trial: bool = False):
        if repo not in PRICES:
            raise ValueError(f"no prices for {repo}, so its spend could not be limited")
        if send is post and folder is None:
            raise ValueError("a job through the API needs a folder to keep what the API answers")
        self.repo = self.revision = repo
        # Every line this job writes into the calls log names the job and says if it is a trial's. The log
        # then shows how many jobs worked on a cell, and a trial's lines can't pass for the cell's.
        self.job, self.trial = uuid.uuid4().hex[:12], bool(trial)
        self.last_call: dict = {}
        self.ledger = Ledger(ledger)
        self.folder = os.path.realpath(folder) if folder else None
        self.calls_log = os.path.join(folder, CALLS) if folder else None
        self._send, self._sleep = send, sleep
        # place in the conversation -> (text for the kit, the API's blocks, why it ended, the blocks given as calls)
        self._answers: dict[int, tuple] = {}
        self._ids: set = set()  # the IDs of the tool calls in this run
        self._alone = None
        if send is post:
            check_key()
            check_endpoint()
        if self.calls_log:
            # one job at a time sends on a ledger: from here until this job is gone (see Ledger.alone)
            self._alone = self.ledger.alone()
            # before this job adds to them: the folder's log of tries and the ledger have to agree
            entered, log = self.ledger.read(), self._log_as_handed()
            wrong = books(entered, log, self.folder)
            if wrong:
                raise SystemExit(f"The spend ledger ({self.ledger.path}) and {self.calls_log} do not agree: {wrong}. So nothing is sent.")
            if ledger_total(entered) + 1e-9 < logged_usd(log):
                raise SystemExit(f"The spend ledger ({self.ledger.path}) holds less than the answers already kept in "
                                 f"{self.calls_log} cost. It is not the ledger those calls were entered in, so nothing is sent.")
            # A try the log has and the ledger has not (books let it pass: see there). It may have been sent. So it
            # is entered now, at the most it could have cost, before this job sends anything.
            for e in late(entered, log):
                if not _usd(e.get("most_usd")):
                    raise SystemExit(f"{self.calls_log} has a try that is not in the spend ledger, and the line does not "
                                     "say what the try could have cost. So nothing is sent.")
                self.ledger.enter(e["id"], e["most_usd"], model=self.repo, seed=e.get("seed"), job=e.get("job"), trial=e.get("trial"),
                                  folder=self.folder, entered_by=self.job,
                                  why="in the log of tries and not in the ledger when the next job started")

    def _log_as_handed(self) -> str:
        """The folder's log of tries at this job's first reading ("" if there is none yet). If the script
        that started the job passed on what it read in the log, the log has to begin with that: the script
        held that reading against the ledger and wrote it down (restarts.jsonl), and a log that was put back
        as an older copy since would be gone on with as if the lines it lacks had never been written."""
        try:
            with open(self.calls_log, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            data = b""
        read = handed(HANDED_LOG)
        if read is not None and hashlib.sha256(data[:read[0]]).hexdigest() != read[1]:
            raise SystemExit(f"{self.calls_log} does not begin with what the script that started this job read in it: lines "
                             "of it were lost, or it was replaced, while the job was being started. So nothing is sent.")
        return io.TextIOWrapper(io.BytesIO(data), errors="replace").read()  # as logged() reads it

    def body(self, messages: list[dict], tools) -> dict:
        system, turns = as_request(messages, self._answers)
        body = {"model": self.repo, "max_tokens": MAX_TOKENS, "messages": turns}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": f["name"], "description": f["description"], "input_schema": f["parameters"]}
                             for f in (t["function"] for t in tools)]
        return body

    def _keep(self, entry: dict):
        """One line in the job's calls log, safely on disk before the request leaves or the answer is used. If
        the last line there was cut off in the writing (a full disk, a power cut), this one still starts on a
        line of its own, so a cut-off line costs that line and no other."""
        if not self.calls_log:
            return
        line = (json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry}) + "\n").encode()
        with open(self.calls_log, "ab+") as f:  # (in this mode every write goes to the end of the file)
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    line = b"\n" + line
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def ask(self, body: dict, seed, offered_tools: bool) -> tuple[str, list, str, list, float, dict | None]:
        """Send one request until it is answered. Every try is written into the calls log ("pending") and then
        entered in the ledger before it is sent, and is in the calls log a second time with what became of it.
        A try that has only the first of its two lines was cut off in between (the job was killed, the disk was
        full, the spend limit was reached): it may have been sent, and if it was, what came back is not known. `try` counts the tries at this one
        request from 1, so a request whose first try is in the log twice was begun twice. Returns the text
        for the kit, the answer's blocks, why it ended, the blocks given to the kit as calls, how long the
        try that got the answer took, and its token counts (None if they can't be read)."""
        data = written(body).encode()
        worst = worst_case_usd(self.repo, len(data))
        for attempt, wait in enumerate((*WAITS_S, None), 1):
            call = uuid.uuid4().hex
            entry = {"id": call, "job": self.job, "trial": self.trial, "seed": seed, "tools": offered_tools, "try": attempt}
            self._keep({**entry, "pending": True, "most_usd": worst})  # in the log first, then in the ledger: both on disk before the request leaves
            self.ledger.reserve(self.repo, worst, seed, call=call, job=self.job, trial=self.trial, folder=self.folder)
            t0 = time.monotonic()
            try:
                status, asked, raw = self._send(data)
            except Unanswered as e:
                why = str(e) if str(e).isidentifier() else "other"
                self._keep({**entry, "unanswered": why, "usd": worst, "bill": "not known: counted at the most it could cost"})
                self.ledger.settle(call, "unanswered", why=why)
                status, asked, raw = None, 0.0, b""
            entry["seconds"] = round(time.monotonic() - t0, 3)
            if status == 200:
                return self._answered(call, entry, raw, worst)
            if status is not None:
                kind = error_kind(raw)  # whether the API or a relay sent it, and after what, can't be told (see the top of this file)
                self._keep({**entry, "status": status, "error": kind, "usd": worst, "bill": "not known: counted at the most it could cost"})
                self.ledger.settle(call, "error", status=status, error=kind)
                if status in (401, 403):
                    raise SystemExit(f"The API did not accept the key (HTTP {status}).")
                if status not in RETRY_STATUS:
                    raise RuntimeError(f"the API turned the request down: HTTP {status} ({kind})")
            if wait is None:
                break
            self._sleep(min(max(wait, asked), LONGEST_WAIT_S))
        raise SystemExit(f"The API did not answer in {len(WAITS_S) + 1} tries. What this job saved is kept: start it again later.")

    def _answered(self, call: str, entry: dict, raw: bytes, worst: float):
        """An answer came. It is kept in the calls log first, whatever it is, then its bill is entered in the
        ledger, and only then is it used, or the job stopped if the adapter can't account for it."""
        fault = counts = content = stop = text = uses = None
        try:
            answer = decode(raw)
        except ValueError:
            fault = Fault("json")
        else:
            counts = usage_of(answer)
            try:
                content, stop = read(answer, self.repo, entry["tools"], self._ids)
                text, uses = as_text(content, stop)
                entry.update(stop_reason=stop, text=text, blocks=kept(content))
            except Fault as f:
                fault = f
                try:
                    entry["blocks"] = kept(only(answer, "content"))
                except Fault:
                    entry["blocks"] = []
        if counts is None:
            entry.update(usd=worst, usage=None, bill="not readable: counted at the most it could cost")
        else:
            entry.update(usd=cost_usd(self.repo, counts), usage=counts, bill="as the API counted it, at list price")
        if fault:
            entry["fault"] = fault.kind
        self._keep(entry)
        if counts is None:
            self.ledger.settle(call, "bill_unreadable")
        else:
            self.ledger.settle(call, "billed", entry["usd"], usage=counts, seconds=entry["seconds"])
        if fault:
            raise fault
        return text, content, stop, uses, entry["seconds"], counts

    def __call__(self, messages, temp: float, seed: int, max_tokens: int = 400, tools=TOOLS) -> str:
        """`temp`, `seed` and `max_tokens` are what the kit asks of a local model. None of them is sent (see the
        top of this file). `seed` is kept in the ledger and the calls log, so a call can be traced to its run
        and turn. The same text is made of an answer whether tools were offered or not."""
        if tools and not any(m["role"] == "assistant" for m in messages):
            self._answers, self._ids = {}, set()  # a new run
        text, content, stop, uses, seconds, counts = self.ask(self.body(messages, tools), seed, bool(tools))
        self.last_call = {"latency_s": seconds}
        if counts is not None:
            self.last_call.update(completion_tokens=counts["output_tokens"], prompt_tokens=counts["input_tokens"]
                                  + counts["cache_creation_input_tokens"] + counts["cache_read_input_tokens"])
        if tools:
            self._answers[len(messages)] = (text, content, stop, uses)
        return text
