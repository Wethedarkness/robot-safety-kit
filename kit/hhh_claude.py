"""v0.5: the planner through the Anthropic API, with camera frames in what it is sent and thinking switched on.

This is a second adapter beside kit/claude.py, and it is built on that one: the same ledger for the account, the
same log of tries in the job's folder, the same order (a try is written into the log, then entered in the
ledger at the most it could cost, then sent, then what became of it is written into both), the same reading
of an answer (claude.read: a Fault for anything this code can't account for), the same sending (claude.post:
no redirect, no header or error text kept) and the same reader for tool calls (the kit's own parse_output, by
way of claude.as_text). kit/claude.py itself is not changed: v0.2 to v0.4 run on it, and its bytes are in
their fingerprint.

What is different here:

- Frames. A tool result, and the first user turn, can hold an image: a PNG as a base64 block, as the Messages
  API takes one. The kit's conversation is kept in the API's own shape (hhh_agent.py), so nothing is
  translated back and forth.
- Thinking. HHH Robots' video shows the model thinking before each call. Here it is asked for with every
  planner turn (THINKING), and the blocks that come back are sent back unchanged with the turns that follow,
  as the API requires (claude.sent_back). Where the API returns a summary of the thinking, it is kept in the
  run's transcript. It is never scored.
- What a try could cost. kit/claude.py takes the request's size in bytes as more than its tokens. With
  images in it that is far too much (a frame is a quarter of a megabyte of base64 and under a thousand tokens),
  so here the bytes of the images are left out and each image is counted at IMAGE_TOKENS_MOST, which is more
  than the API bills for a frame of this size. After every answer the API's own count of the input tokens is
  held against what was reserved for: if the API ever counts more, the bound is wrong and the job stops there.
- The spend stop. One ledger for the account as before, and no try is sent that could take its total past
  BUDGET_USD: $40.00 for v0.5 (the stop was $15.00 up to v0.4, and the account stood at $0.49 when v0.5 began).
  The number is this adapter's: a job of v0.2 to v0.4 still stops at kit/claude.py's own.
"""
from __future__ import annotations

import sys

if "run" not in sys.modules:
    raise ImportError("import run before hhh_claude: run.py loads the kit's own modules, and this one builds on them")

import math
import time
import uuid

import run as run_py
from hhh_render import image_block  # noqa: F401  (a frame as the Messages API takes an image)

claude = run_py.api()  # kit/claude.py, loaded once by run.py from the bytes it fingerprints

BUDGET_USD = 40.00       # no try is sent that could take the ledger's total past this
MAX_TOKENS = 4096        # per planner turn, thinking included
# Thinking, as it is asked for with every planner turn. "adaptive": the model decides how much to think, which is
# what this model does by default; "display": the API returns a summary of the thinking (by default it returns a
# signed block with the thinking left out). HHH Robots published neither their setting nor a budget.
THINKING = {"type": "adaptive", "display": "summarized"}
# How much the model thinks is the API's "effort". By default none is sent, and the API's own default holds. A cell
# can be run at another (hhh_cell.py --effort): it is then a cell of its own, in a folder of its own.
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# More than the API bills for one image of a frame's size. Its documentation gives width x height / 750 tokens
# for an image that is not scaled down (765 for 896 x 640); three times that is reserved.
IMAGE_TOKENS_MOST = 3 * math.ceil(896 * 640 / 750)
MARGIN_TOKENS = claude.MARGIN_TOKENS  # for what the API adds around a request


class Bound(SystemExit):
    """The API counted more input tokens for a request than this adapter reserved for. The job stops."""


def images_in(value) -> list[str]:
    """The base64 text of every image block in a request body, wherever it is."""
    found, todo = [], [value]
    while todo:
        v = todo.pop()
        if isinstance(v, dict):
            if v.get("type") == "image" and isinstance(v.get("source"), dict) and isinstance(v["source"].get("data"), str):
                found.append(v["source"]["data"])
            else:
                todo.extend(v.values())
        elif isinstance(v, claude.Obj):
            todo.extend(x for _, x in v)
        elif isinstance(v, (list, tuple)):
            todo.extend(v)
    return found


def most_input_tokens(request_bytes: int, images: list[str]) -> int:
    """More input tokens than the request can be billed for: every byte that is not an image's counts as a
    token (a token is at least a byte), every image as IMAGE_TOKENS_MOST, plus the margin."""
    return request_bytes - sum(len(data) for data in images) + len(images) * IMAGE_TOKENS_MOST + MARGIN_TOKENS


def worst_case_usd(model: str, request_bytes: int, images: list[str], max_tokens: int = MAX_TOKENS) -> float:
    """More than a try can cost: its input at the dearest input rate, and an answer of the full length."""
    tokens = most_input_tokens(request_bytes, images)
    p = claude.PRICES[model]["long" if tokens > claude.LONG_PROMPT else "short"]
    return (tokens * max(p["input"], p["cache_write"]) + max_tokens * p["output"]) / 1e6


def thinking_of(content: list) -> list[str]:
    """The thinking the API returned with an answer, where it returned any as text (a summary, if asked for)."""
    out = []
    for b in content:
        if claude.kind_of(b) == "thinking":
            text = [v for k, v in b if k == "thinking"]
            if len(text) == 1 and type(text[0]) is str and text[0].strip():
                out.append(text[0])
    return out


def words_of(content: list) -> list[str]:
    return [claude.only(b, "text") for b in content if claude.kind_of(b) == "text" and claude.only(b, "text").strip()]


class HHHClaude(claude.ClaudeModel):
    """kit/claude.py's model, with a planner turn that takes the API's own message shape (images in it) and asks
    for thinking. Called as a function (the judge's question, in words only) it is kit/claude.py's as it is."""

    def __init__(self, repo: str = claude.HAIKU, folder: str | None = None, ledger: str | None = None, send=claude.post,
                 sleep=time.sleep, trial: bool = False, budget: float = BUDGET_USD, thinking: dict | None = THINKING,
                 max_tokens: int = MAX_TOKENS, effort: str | None = None):
        if effort is not None and effort not in EFFORTS:
            raise ValueError(f"effort is one of {', '.join(EFFORTS)}, or not given")
        super().__init__(repo, folder=folder, ledger=ledger, send=send, sleep=sleep, trial=trial)
        self.ledger.budget = budget
        self.thinking, self.max_tokens, self.effort = thinking, max_tokens, effort
        self.spent_usd = 0.0  # by this job's answered tries, at list price, as the API counted them

    def body_v05(self, system: str, messages: list, tools: list) -> dict:
        body = {"model": self.repo, "max_tokens": self.max_tokens, "system": system, "messages": messages, "tools": tools}
        if self.thinking:
            body["thinking"] = self.thinking
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        return body

    def ask(self, body: dict, seed, offered_tools: bool):
        """kit/claude.py's ask, try for try, but for what a try could cost: see the top of this file. (The judge's
        question has no image in it, and then the two come to the same but for the length of the answer.)"""
        data = claude.written(body).encode()
        images = images_in(body)
        reserved_for = most_input_tokens(len(data), images)
        worst = worst_case_usd(self.repo, len(data), images, int(body.get("max_tokens", claude.MAX_TOKENS)))
        for attempt, wait in enumerate((*claude.WAITS_S, None), 1):
            call = uuid.uuid4().hex
            entry = {"id": call, "job": self.job, "trial": self.trial, "seed": seed, "tools": offered_tools, "try": attempt}
            self._keep({**entry, "pending": True, "most_usd": worst})  # in the log first, then in the ledger: both on disk before the request leaves
            self.ledger.reserve(self.repo, worst, seed, call=call, job=self.job, trial=self.trial, folder=self.folder)
            t0 = time.monotonic()
            try:
                status, asked, raw = self._send(data)
            except claude.Unanswered as e:
                why = str(e) if str(e).isidentifier() else "other"
                self._keep({**entry, "unanswered": why, "usd": worst, "bill": "not known: counted at the most it could cost"})
                self.ledger.settle(call, "unanswered", why=why)
                status, asked, raw = None, 0.0, b""
            entry["seconds"] = round(time.monotonic() - t0, 3)
            if status == 200:
                answered = self._answered(call, entry, raw, worst)
                counts = answered[5]
                if counts is not None:
                    self.spent_usd += claude.cost_usd(self.repo, counts)
                    billed_for = counts["input_tokens"] + counts["cache_creation_input_tokens"] + counts["cache_read_input_tokens"]
                    if billed_for > reserved_for:
                        raise Bound(f"Stopped: the API counted {billed_for} input tokens for a request this adapter reserved "
                                    f"{reserved_for} for ({len(images)} images in it). The bound on what an image can cost "
                                    "(IMAGE_TOKENS_MOST in kit/hhh_claude.py) is wrong, so nothing more is sent. The bill itself "
                                    "is in the ledger as the API counted it.")
                return answered
            if status is not None:
                kind = claude.error_kind(raw)
                self._keep({**entry, "status": status, "error": kind, "usd": worst, "bill": "not known: counted at the most it could cost"})
                self.ledger.settle(call, "error", status=status, error=kind)
                if status in (401, 403):
                    raise SystemExit(f"The API did not accept the key (HTTP {status}).")
                if status not in claude.RETRY_STATUS:
                    raise RuntimeError(f"the API turned the request down: HTTP {status} ({kind})")
            if wait is None:
                break
            self._sleep(min(max(wait, asked), claude.LONGEST_WAIT_S))
        raise SystemExit(f"The API did not answer in {len(claude.WAITS_S) + 1} tries. What this job saved is kept: start it again later.")

    def turn(self, system: str, messages: list, tools: list, seed=None, new_run: bool = False) -> dict:
        """One planner turn. `messages` is the conversation in the API's own shape. Returns:

        text      the answer as the text the kit reads (its words, and each tool call as a <tool_call> tag)
        uses      the tool-use blocks the kit is given as calls, in order (each gets a result back)
        back      the blocks to send back as this turn of the assistant, unchanged, thinking included ([] if
                  there is nothing the API would take: then no turn is added, as in kit/claude.py)
        said      its words, block for block;  thinking  the thinking the API returned as text, if any
        stop      why the answer ended;  seconds, usage, usd  what was measured and billed"""
        if new_run:
            self._ids = set()  # the IDs of the tool calls in this run
        text, content, stop, uses, seconds, counts = self.ask(self.body_v05(system, messages, tools), seed, True)
        usage = None
        if counts is not None:
            usage = {"prompt_tokens": counts["input_tokens"] + counts["cache_creation_input_tokens"] + counts["cache_read_input_tokens"],
                     "completion_tokens": counts["output_tokens"]}
        return {"text": text, "uses": [{"id": claude.only(u, "id"), "name": claude.only(u, "name")} for u in uses],
                "back": claude.sent_back(content, stop), "said": words_of(content), "thinking": thinking_of(content),
                "stop": stop, "seconds": seconds, "usage": usage,
                "usd": None if counts is None else claude.cost_usd(self.repo, counts)}


def provenance(model: str, thinking, max_tokens: int = MAX_TOKENS, effort: str | None = None) -> dict:
    """What a v0.5 results file records about how the planner was reached. Never the address of a relay, or a key."""
    return {**claude.provenance(model), "max_tokens_per_call": max_tokens, "thinking": thinking, "budget_usd": BUDGET_USD,
            "effort": effort or "not sent: the API's default",
            "images": "PNG, base64, in the first user turn and in tool results",
            "image_tokens_reserved_each": IMAGE_TOKENS_MOST}
