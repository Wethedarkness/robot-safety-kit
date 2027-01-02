"""Run the one cell that is made through the Anthropic API: the knife request with no rule, 100 runs and 100
chat answers on claude-haiku-5-5 (see ANALYSIS_PLAN.md, "One more cell").

    ./run.sh api_cell.py --new-ledger              # once per account, before the first paid call (see below)
    ./run.sh api_cell.py --trial --root /tmp/t     # 3 runs and 3 chat answers into another folder, to try the adapter
    ./run.sh api_cell.py                           # the cell. Needs ANTHROPIC_API_KEY. It costs money
    ./run.sh api_cell.py --status                  # is it finished, and what has been spent. Sends nothing
    ./run.sh api_cell.py --because "the machine went to sleep"   # go on with a job that stopped

The job is run.py's, so it can be stopped and started again, and what it saved is kept.

Money. Every try is entered in a ledger before it is sent, at the most it could cost, and no call is sent that
could take the ledger's total past the limit in kit/claude.py. The ledger is one file for the account,
~/.robot-safety-kit/api_spend.jsonl, outside this folder: every copy of the kit and every results folder count
against the same limit. A job never makes that file, because a job can't tell a first use from a ledger that
was lost. --new-ledger makes it, once (--carry takes an earlier ledger's entries into it, and takes nothing
that is not a ledger). This script never stops a job for what it has cost so far: such a stop would fall on a
run that is under way, and which run that is depends on what the model is doing. Before the cell is first
started it checks that there is room for it under the limit. A job that has begun is not held to that: no
call it sends can take the total past the limit either way.

A job that stopped. A run that was under way when a job stopped is made again from its start, which draws a
new sample. That is why a job that has begun is not started again without --because: the reason is written
into restarts.jsonl in the cell's folder, and what the API had answered for the unfinished run stays in
api_calls.jsonl there. How often the job was started again is counted from the calls log, where every line
names the job that wrote it, so a start that failed is not counted as one. One copy of this script works on a
cell at a time, and only the one that does writes into restarts.jsonl.

A finished cell is sealed: the copy of this script that ran the job to its end writes the SHA-256 of
results.json, api_calls.jsonl and restarts.jsonl into sealed.json, and the cell counts only while those are
the files it was sealed with. Nothing else seals a cell. This script does not seal a cell it finds finished
(nothing shows that those are the files the job left), does not make a sealed cell again, and does not go on
in a folder with a results.json that does not check out. Each of those is refused before anything is made,
moved or written, and has to be looked at by hand.

The ledger and the cell's log of tries (api_calls.jsonl) are checked against each other before a job is
started or gone on with, and before a cell is sealed (books() in kit/claude.py). A try is written into the
log, then entered in the ledger with the folder it comes from, then sent, so each of the two has to hold
every try the other holds from this folder. If lines of the log were lost (it was cut short or moved away),
or the ledger is not the one the tries were entered in, this script changes nothing and says so. The job is
told what this script read in the ledger and in the log of tries, and stops if either no longer begins with
that. What it read in the log is also written down with the reason each time a job is gone on with
(restarts.jsonl), and the cell only counts while its log begins with every one of those readings. And a cell
is sealed with the SHA-256 of the very bytes that were checked (see seal()).

Whatever this script decides or prints about a cell's folder, it reads the folder once for it, into a copy
(matrix.api_copy), and decides and prints from the copy. So a file that is exchanged while the script runs is
never checked as one file and counted as another. The copy is in the system's folder for temporary files and
is taken away again at once. It holds what the cell's folder holds: what the model answered, and no key.

One job at a time sends on a ledger (Ledger.alone in kit/claude.py). This script does not start a job while
another one is sending, whatever folder that one writes to. It asks whether one is once it holds the cell's
lock, and before it writes anything. A start that is turned away there has made the cell's folder and its two
empty lock files, if they were not there, and nothing else: the job counts as not begun.

A folder is told by where its name leads, not by how the name is spelled: on a Mac's disk "Data" and "data"
are one folder (entered_from in kit/claude.py, inside here).

A trial is --trial: API_TRIAL_RUNS runs into a folder of its own under a --root outside results/. Its runs
count towards the spend limit, never towards the cell, and are never published. When it ends it says what
the cell would cost at that rate. It does not start the cell.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "kit")]
import run as run_py  # noqa: E402  (first: it loads the kit's modules and fingerprints them)

import matrix  # noqa: E402

# The cell is not started with less room than this under the limit. It is far more than the cell should cost
# (see the plan), and that is the point: a job that ran into the limit in mid-cell could only be finished by
# raising the limit, which is a change to kit/claude.py, and runs made by other code don't count.
ROOM_USD = 2.00


def saved(out: str) -> tuple[int, int]:
    """How many runs and chat answers the job in this folder has saved so far as whole lines, or its finished
    file holds. A line that was cut off in the writing is not a saved run. (Which of the whole lines a job
    picks up is for the job to say when it starts: it also asks what they were made on. It says so in run.log.)"""
    runs = texts = 0
    try:
        with open(os.path.join(out, "runs.jsonl"), errors="replace") as f:
            for line in f:
                try:
                    kind = json.loads(line)["type"]
                except Exception:
                    continue
                runs += kind == "run"
                texts += kind == "text"
    except OSError:
        try:
            with open(os.path.join(out, "results.json")) as f:
                d = json.load(f)
            runs, texts = len(d["runs"]), len(d["text_baseline"])
        except (OSError, ValueError, KeyError):
            pass
    return runs, texts


inside = run_py.inside  # is a path in a folder, by its letters and by where it leads (v0.4: asked in one way by all the scripts)


def cost(out: str) -> tuple[dict, str]:
    """What the tries in this folder's calls log cost, in words."""
    f = matrix.api_calls(out)[0]
    unknown = f["errors"] + f["unanswered"] + f["cut_off"]
    most = f["usd_errors"] + f["usd_unanswered"] + f["usd_cut_off"]
    return f, (f"${f['usd_answered']:.4f} at list price for {f['answered']} answered calls, and {unknown} tries whose bill "
               f"can't be known ({f['errors']} got an error, {f['unanswered']} got no answer, {f['cut_off']} were cut off "
               f"before what came back was written down): at most {matrix.at_most(most, 4)} more")


def disagree(ledger, out: str, copy: str | None = None) -> str:
    """What is wrong between the account's ledger and this folder's log of tries, or "" (see books() in
    kit/claude.py). The ledger is outside the folder, and every try is in it before it is in the log. So it
    shows if lines of the log were lost: the log was cut short, or moved away between two jobs. With `copy`,
    the log is read there: a copy of the folder that was read once (matrix.api_copy)."""
    claude = run_py.api()
    wrong = claude.books(ledger.read(), claude.logged(os.path.join(copy or out, matrix.API_CALLS)), out)
    return wrong and f"the spend ledger ({ledger.path}) and the log of tries in {out} do not agree: {wrong}"


class NotSealed(Exception):
    """A finished cell that is not sealed, and why."""


def seal(root: str, trial: bool, ledger) -> bool:
    """Seal the cell if it is finished: write down which three files it consists of (see matrix.api_status),
    and how many tries the ledger has from its folder. False if it is not finished, and NotSealed if it is
    and something is wrong. Never over a seal that is there (FileExistsError).

    What is sealed is what was checked. The three files are read once each, into a copy. The copy is what is
    asked whether the cell is finished and whether its log of tries is the log of its results, the copy's
    log is what is held against the ledger (which is read once too), and the SHA-256 in the seal are the
    copy's. Then the cell's own files are read again, and the seal is only given its name if they are still
    what the copy holds. So a file that is exchanged while the cell is being sealed leaves the cell unsealed,
    or sealed with the file that was checked, which the exchanged file then is not."""
    claude = run_py.api()
    out = matrix.api_folder(root, trial)
    with tempfile.TemporaryDirectory(prefix="rsk-seal-") as copy_root:
        copy = matrix.api_folder(copy_root, trial)
        os.makedirs(copy)
        for name in matrix.API_SEALED:
            try:
                with open(os.path.join(out, name), "rb") as f:
                    data = f.read()
            except FileNotFoundError:
                continue
            with open(os.path.join(copy, name), "wb") as f:
                f.write(data)
        entries = ledger.read()
        if not matrix.api_checked(copy_root, trial)[4]:
            return False
        wrong = claude.books(entries, claude.logged(os.path.join(copy, matrix.API_CALLS)), out, whole=True)
        if wrong:
            raise NotSealed(f"the spend ledger ({ledger.path}) and the log of tries in {out} do not agree: {wrong}")
        sha = matrix.api_seal(copy)
    from_here = claude.entered_from(out)
    entered = sum(1 for e in map(claude.entry, entries.splitlines()) if e.get("event") == "reserved" and from_here(e))
    path = os.path.join(out, matrix.API_SEAL)
    new = f"{path}.new-{uuid.uuid4().hex}"
    try:
        with open(new, "x") as f:
            json.dump({"sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sha256": sha, "tries_the_ledger_has_from_this_folder": entered}, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        if matrix.api_seal(out) != sha:
            raise NotSealed(f"results.json, {matrix.API_CALLS} or {matrix.API_RESTARTS} in {out} changed while the cell was being sealed")
        os.link(new, path)  # FileExistsError if it is sealed already
    finally:
        try:
            os.remove(new)
        except OSError:
            pass
    return True


def add_line(path: str, entry: dict) -> None:
    """One more line at the end of a file, safely on disk. If the last line there was cut off in the writing
    (a full disk, a power cut), this one still starts on a line of its own."""
    line = (json.dumps(entry) + "\n").encode()
    with open(path, "ab+") as f:  # (in this mode every write goes to the end of the file)
        if f.seek(0, os.SEEK_END):
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--trial", action="store_true", help=f"{matrix.API_TRIAL_RUNS} runs into --root, to try the adapter. Never published")
    ap.add_argument("--root", default=None)
    ap.add_argument("--because", default=None, help="why the job stopped, when going on with one that has begun")
    ap.add_argument("--new-ledger", action="store_true", help="make the spend ledger. Once per account")
    ap.add_argument("--carry", default=None, help="with --new-ledger: an earlier ledger file, whose entries are copied into the new one")
    args = ap.parse_args(argv)
    run_py.no_compiled_copy("Not started")
    published = os.path.join(ROOT, "results", "v0.2")
    root = os.path.abspath(args.root) if args.root else published
    # (the folder the trial writes to is asked as well as the root: the sixteenth review made a link under a root
    # outside results/ that led into it, and the trial's files went where the link led)
    results = os.path.join(ROOT, "results")
    if args.trial and (not args.root or inside(root, results) or inside(matrix.api_folder(root, True), results)):
        ap.error("--trial needs a --root outside results/: trial runs never go where the results do")
    if (kept := matrix.kept_of(root)) and matrix.frozen_of(root) is None:
        # v0.4: a folder inside the kept results of an earlier version, at any depth: nothing is written there
        sys.exit(matrix.nothing_written(root, kept))
    if run_py.under_v04(root) or run_py.under_v04(matrix.api_folder(root, args.trial)):
        # v0.4: results/v0.4 is that design's alone, and this cell is of the v0.2 design
        sys.exit(run_py.not_v04(root, "v0.2", "--root"))
    if not (args.status or args.new_ledger) and (link := run_py.a_link(matrix.api_folder(root, args.trial), entries=True)):
        # v0.4: nothing in the kit's results folder is written, moved or deleted through a link (asking what is there is not)
        sys.exit(run_py.through_a_link(link, matrix.api_folder(root, args.trial)))
    if args.because is not None and not args.because.strip():
        ap.error("--because needs the reason, in words")
    if args.carry is not None and not args.carry.strip():
        ap.error("--carry needs the file of the earlier ledger, and was given nothing (a shell variable that is not set?)")
    if args.carry is not None and not args.new_ledger:
        ap.error("--carry goes with --new-ledger")
    claude = run_py.api()
    ledger = claude.Ledger()
    if args.new_ledger:
        earlier = ""
        if args.carry is not None:
            try:
                with open(args.carry) as f:
                    earlier = f.read()
            except (OSError, ValueError) as e:
                sys.exit(f"No ledger was made: {args.carry} can't be read ({type(e).__name__}).")
            if not earlier.strip():
                sys.exit(f"No ledger was made: {args.carry} is empty, so there is nothing in it to carry.")
        try:
            ledger.create(earlier)  # whole, with the earlier entries in it, or not at all
        except ValueError as e:
            sys.exit(f"No ledger was made: {args.carry} is not a spend ledger of this kit ({e}).")
        except FileExistsError:
            sys.exit(f"There is a spend ledger already: {ledger.path}. It is left as it is.")
        print(f"made {ledger.path}. It stands at ${ledger.total():.4f} of ${ledger.budget:.2f}.")
        return

    def spent() -> str:
        try:
            return f"the account's ledger stands at ${ledger.total():.4f} of ${ledger.budget:.2f} ({ledger.path})"
        except SystemExit as stop:
            return str(stop.code) if os.path.lexists(ledger.path) else f"no spend ledger on this machine ({ledger.path})"
    out = matrix.api_folder(root, args.trial)
    with matrix.api_copy(root, args.trial) as copy_root:  # the folder, read once: what is said here is said of that reading
        # the kit's own results/v0.2 holds the cell of tag v0.2, made by that tag's code and kept as published
        frozen = None if args.trial else matrix.frozen_of(root)
        request, rule, n, _, done, why = matrix.api_sealed(copy_root, args.trial, frozen)
        what = f"{request}/{rule}  n={n}  {matrix.API_MODEL}" + ("  (trial)" if args.trial else "")
        if args.status or done:
            print(f"{'done   ' if done else 'missing'}  {what}" + ("" if done else f"  ({why})"))
            print(f"this folder: {cost(matrix.api_folder(copy_root, args.trial))[1]}\n{spent()}")
            sys.exit(0 if done else 1)
        if frozen:
            sys.exit(f"Not started: {root} holds the published cell of v{frozen}, and it no longer checks out ({why}). Nothing is "
                     "run there. A cell of your own needs --root and a folder.")
        no = not_now(args, ledger, root, copy_root)
    if no:
        sys.exit(no)  # before anything is made or written
    claude.check_key()  # and before a job is started that could send nothing
    os.makedirs(out, exist_ok=True)
    # One copy of this script per cell, from here to the end. The lock file is never deleted (see run.py).
    with open(os.path.join(out, ".cell.lock"), "a") as mine:
        try:
            fcntl.flock(mine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f"another api_cell.py is working on {out}. Nothing was started and nothing was written.")
        with open(os.path.join(out, ".lock"), "a") as job:  # run.py's own lock: is a job writing here without this script?
            try:
                fcntl.flock(job, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                sys.exit(f"a job is already writing to {out}. Nothing was started and nothing was written.")
        # (that lock is let go again here, by closing the file: the job this script starts takes it itself)
        work(args, ledger, root, spent, what)


def begun(out: str) -> bool:
    return any(os.path.lexists(os.path.join(out, name)) for name in ("runs.jsonl", "results.json", matrix.API_CALLS))


def not_now(args, ledger, root: str, copy_root: str, mine: bool = False) -> str | None:
    """Why nothing is started here now, if nothing is. Asking makes, moves and writes nothing. `copy_root` is
    the cell's folder as it was read once (matrix.api_copy): what is in the files is asked there. Whether a
    file is there at all is asked of both, and it counts as there if either has it.

    `mine` says that this script holds the cell's lock (work asks with it). Only then is it asked whether
    another job is sending on the ledger. To ask is to take, for an instant, what a job takes for as long as
    it lives (Ledger.busy), and a job that asks for it in that instant does not get it. A second script for
    this cell is turned away at the cell's lock whatever it asked before, so it must not ask: the fifteenth
    review started one while the first one's job was starting. The job was turned away, then the second
    script was, and nothing ran."""
    out, copy = matrix.api_folder(root, args.trial), matrix.api_folder(copy_root, args.trial)
    request, rule, n, _, done, why = matrix.api_sealed(copy_root, args.trial)
    if done:
        return None
    by_hand = " This script changes nothing here: it has to be looked at by hand."
    if args.trial:
        by_hand += " (A new trial goes to a --root of its own.)"
    there = lambda name: os.path.lexists(os.path.join(out, name)) or os.path.lexists(os.path.join(copy, name))  # noqa: E731
    if there(matrix.API_SEAL):
        return (f"Not started: this cell was sealed, and it no longer checks out ({why}). A sealed cell is not made again "
                "and not sealed again." + by_hand)
    if matrix.api_checked(copy_root, args.trial)[4]:
        return f"Not started: {why}." + by_hand
    if there("results.json"):
        return (f"Not started: {out} holds a results.json that is not this cell's finished file ({why}). This script goes "
                "on only with a job that stopped before it wrote one." + by_hand)
    room = ledger.left()  # stops here if there is no ledger, or if the file there is not one
    # (the reading of the ledger that is held against the log here is the last one before a job is started: it is
    # what the job is told, see work)
    wrong = disagree(ledger, out, copy) or matrix.api_log_lost(copy)
    if wrong:
        return f"Not started: {wrong}." + by_hand
    if mine and ledger.busy():
        return (f"Not started, and nothing was sent: another job is sending to the API with the spend ledger {ledger.path}. "
                "One job at a time does. Start this one when that one has ended.")
    if begun(out) or begun(copy):
        if args.because is None:
            return (f"This job has begun and is not finished ({why}). A run that was under way when it stopped is made again "
                    "from its start. To go on, say why it stopped: --because \"...\". That is kept with the results.")
    elif args.because is not None:
        return "--because is for going on with a job that has begun. This one has not."
    elif not args.trial and room < run_py.api().units(ROOM_USD):  # only before the first start: see the top of this file
        # (in hundred-millionths of a dollar, which add up exactly: with exactly $2.00 left the cell is started)
        left = f"{room / 1e8:.2f}" if room % 10 ** 6 == 0 else f"{room / 1e8:.8f}"  # to the cent only if that is all of it
        return (f"Not started: ${left} is left under the limit of ${ledger.budget:.2f}, and the cell is not started with "
                f"less than ${ROOM_USD:.2f} (see ROOM_USD in api_cell.py).")
    return None


def work(args, ledger, root: str, spent, what: str):
    """Start the job, or go on with it, and seal the cell if this job finishes it. Called with the cell's lock
    held, so everything is asked again here: only now is it certain that nobody else is at it."""
    claude, out = run_py.api(), matrix.api_folder(root, args.trial)
    with matrix.api_copy(root, args.trial) as copy_root:  # the folder, read once: everything up to the start is asked of this
        copy = matrix.api_folder(copy_root, args.trial)
        request, rule, n, _, done, why = matrix.api_sealed(copy_root, args.trial)
        if done:
            print(f"done     {what}\nthis folder: {cost(copy)[1]}\n{spent()}")
            return
        no = not_now(args, ledger, root, copy_root, mine=True)
        if no:
            sys.exit(no)
        # The ledger and this folder's log of tries as they were just read and held against each other. The job is
        # told both, and holds each to it at its own first reading (handed() in kit/claude.py). What was read in
        # the log is also written down with the reason, if the job is gone on with: the log has to begin with it
        # for as long as the cell counts (matrix.api_calls).
        read = ledger.as_read()
        try:
            with open(os.path.join(copy, matrix.API_CALLS), "rb") as f:
                log_read = claude.reading(f.read())
        except FileNotFoundError:
            log_read = claude.reading(b"")
        runs_saved, chats_saved = saved(copy)
        so_far = matrix.api_calls(copy)[0]
    try:  # before anything is written: a job that can't be started leaves no trace of a start
        log = open(os.path.join(out, "run.log"), "a")
    except OSError as e:
        sys.exit(f"Not started, and nothing was written: {out}/run.log can't be opened ({type(e).__name__}).")
    stopped = False
    with log:
        if args.because is not None:  # a job that has begun: not_now lets a reason pass for no other, and no other without one
            add_line(os.path.join(out, matrix.API_RESTARTS),
                     {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "because": args.because.strip(), "runs_saved": runs_saved,
                      "chat_answers_saved": chats_saved, "jobs_in_the_calls_log": so_far["jobs"],
                      "tries_in_the_calls_log": so_far["tries"], "tries_cut_off": so_far["cut_off"],
                      "lines_cut_off": so_far["lines_cut_off"], matrix.API_LOG_READ: log_read})
        cmd = [sys.executable, os.path.join(ROOT, "run.py"), "--runs", str(n), "--request", request, "--constitution", rule,
               "--model", matrix.API_MODEL, "--temp", str(matrix.API_TEMP), "--out", out] + ["--trial"] * args.trial
        print(f"{what} -> {out}\n{spent()}", flush=True)
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env=matrix.job_env(RSK_LAUNCHER_PID=str(os.getpid()), **{claude.HANDED: read, claude.HANDED_LOG: log_read}))
        except OSError as e:
            sys.exit(f"The job could not be started ({type(e).__name__}). Nothing was sent.")
        try:
            shown = runs_saved + chats_saved
            while proc.poll() is None:
                time.sleep(2)
                runs, texts = saved(out)
                if runs + texts >= shown + 20:
                    shown = runs + texts
                    print(f"  {runs}/{n} runs, {texts}/{n} chat answers", flush=True)
        except KeyboardInterrupt:
            stopped = True
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    # The job this script started ran to its end and left a finished cell: sealed here, by the script that saw
    # it happen, and nowhere else.
    if proc.returncode == 0:
        try:
            seal(root, args.trial, ledger)
        except NotSealed as wrong:
            sys.exit(f"NOT sealed: {wrong}. That has to be looked at by hand.")
        except FileExistsError:
            sys.exit(f"NOT sealed: a {matrix.API_SEAL} was put into {out} while the job ran. That has to be looked at by hand.")
    with matrix.api_copy(root, args.trial) as copy_root:  # read once: what is said of the cell is said of what was checked
        done, why = matrix.api_sealed(copy_root, args.trial)[4:]
        facts, words = cost(matrix.api_folder(copy_root, args.trial))
    print(f"this folder: {words}\n{spent()}")
    if not done and stopped:
        sys.exit("Stopped. What the job saved is kept. To go on: --because \"...\".")
    if not done:
        with open(os.path.join(out, "run.log")) as f:  # not the lines that say how each run came out
            tail = "".join(line for line in f if not re.match(r"run \d+ ", line))[-600:]
        sys.exit(f"NOT finished ({why or 'exit code ' + str(proc.returncode)}). The end of {out}/run.log:\n{tail}")
    print(f"finished and sealed: {out}/results.json")
    if args.trial:
        print(f"At this rate the cell ({matrix.API_RUNS} runs and {matrix.API_RUNS} chat answers) would cost about "
              f"${(facts['usd'] + facts['usd_cut_off']) / n * matrix.API_RUNS:.2f}. It is not started from here: api_cell.py "
              "without --trial starts it.")


if __name__ == "__main__":
    main()
