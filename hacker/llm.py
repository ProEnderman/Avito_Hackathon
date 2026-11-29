"""Minimal OpenAI-compatible chat client for the Qwen Coder endpoint (stdlib only).

Quota rules of the contest API: while a request runs the server reserves quota (prompt + max_tokens with
a margin); afterwards the provider's usage is charged. If the usage is unknown (e.g. the client aborted
the request), the reservation stays charged. Hence:
  * long timeouts and at most 2 failures per call that may have reached the model (5xx, resets, timeouts);
  * rejections that cost nothing (429 rate limit, 503 overload, connect errors) are retried with backoff,
    honouring Retry-After, and never while holding a concurrency slot;
  * "paused / stage not active" -> wait and probe (up to LLM_PAUSE_WAIT), not a permanent stop;
  * a bad key or an exhausted quota stops every LLM call of the run;
  * LLM_TOKEN_BUDGET is a hard stop that also counts requests in flight and possibly charged failures.

Every call is logged to runs/<run_id>/llm/ with live progress in dialogue.log.
LLM_BASE_URL=mock:<dir> replays canned answers from <dir>/[<tag>/]<kind>.md (pipeline self-tests).
"""
from __future__ import annotations

import collections
import http.client
import itertools
import json
import re
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .config import ROOT, SETTINGS


class LLMError(RuntimeError):
    pass


class LLMUnavailable(LLMError):
    """Fatal for the whole run: bad key, quota or token budget exhausted, API closed, run interrupted."""


class Reply(str):
    """The model's text; also carries finish_reason and usage."""

    finish_reason: str = ""
    usage: dict = {}

    @classmethod
    def make(cls, text: str, finish_reason: str = "", usage: dict | None = None) -> "Reply":
        r = cls(text)
        r.finish_reason = finish_reason or ""
        r.usage = usage or {}
        return r

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


_QUOTA_HINTS = ("insufficient", "exhausted", "quota", "budget", "balance", "credit", "limit", "лимит", "квот")
_PAUSE_HINTS = ("paused", "suspended", "not active", "inactive", "stage", "closed", "not started")
_WINDOW_HINTS = ("hour", "час", "minute", "минут", "rate", "retry", "too many", "concurren", "slow down",
                 "try again", "попробуйте")


def _retry_after(headers) -> float | None:
    try:
        value = headers.get("Retry-After") if headers is not None else None
        return min(120.0, max(0.0, float(value))) if value else None
    except (TypeError, ValueError):
        return None


_CONTEXT_RE = re.compile(r"maximum context length (?:is|of) (\d+)", re.I)
_PROMPT_RE = re.compile(r"(\d+) (?:tokens )?in the messages|has (\d+) input tokens|(\d+) tokens from the input", re.I)
_MIN_COMPLETION = 1024
_JOURNAL_REQUEST = re.compile(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] REQUEST #([0-9]{1,9}) task=")


def _last_log_id(log_dir: Path | None) -> int:
    if log_dir is None:
        return 0
    last = max((int(match[1]) for path in log_dir.glob("*.json")
                if (match := re.match(r"([0-9]{1,9})-", path.name))), default=0)
    try:
        with (log_dir / "dialogue.log").open(encoding="utf-8", errors="replace") as stream:
            # An interrupted run can have a request in the journal with no final JSON record.
            previous_blank = True
            for line in stream:
                if previous_blank and (match := _JOURNAL_REQUEST.match(line)):
                    last = max(last, int(match[1]))
                previous_blank = line == "\n"
    except OSError:
        pass
    return last


def _smaller_completion(msg: str, max_tokens: int) -> int | None:
    """max_tokens that fits after a 400 "context length" answer: vLLM/SGLang state the context and the prompt size;
    otherwise half. None if not smaller or below _MIN_COMPLETION (then the prompt itself is the problem)."""
    ctx, prompt = _CONTEXT_RE.search(msg), _PROMPT_RE.search(msg)
    if ctx and prompt:
        fit = int(ctx.group(1)) - int(next(g for g in prompt.groups() if g)) - 64
    else:
        fit = max_tokens // 2
    return fit if _MIN_COMPLETION <= fit < max_tokens else None


def estimate_prompt_tokens(messages: list[dict]) -> int:
    """Conservative: the contest model averages ~3.1 characters per prompt token (2.7 at worst) in our logs."""
    return int(sum(len(str(m.get("content") or "")) for m in messages) / 2.5) + 20


class LLM:
    backoff_scale = 1.0     # multiplies every retry sleep (tests set it to ~0)
    window_seconds = 3600.0  # the API's hourly limits (tests shorten it)

    def __init__(self, log_dir: Path | None = None):
        self.log_dir = log_dir
        self._sem = threading.Semaphore(SETTINGS.llm_concurrency)
        self._seq = itertools.count(_last_log_id(log_dir) + 1)
        self._journal_lock = threading.Lock()
        self._lock = threading.Lock()
        self._shrink_noted = False
        self.calls = 0
        self.failed_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.charged_estimate = 0     # tokens of failed requests that may have been charged anyway
        self.disabled: str | None = None
        self.paused_until = 0.0
        self._pause_started = 0.0
        # Usage accounting against the API's limits: finished requests of the last hour (wall-clock time,
        # input, output), reservations of requests in flight, and the stage totals (all runs on this machine).
        self._window: collections.deque = collections.deque()
        self._res_in = 0
        self._res_out = 0
        self.stage_in = 0
        self.stage_out = 0
        self._limit_note = 0.0
        if not SETTINGS.llm_base_url.startswith("mock:"):
            self._seed_usage()

    def _seed_usage(self) -> None:
        """Earlier runs count too: read their per-call logs (runs/*/llm/*.json) for the hour and stage totals."""
        now = time.time()
        recent = []
        for f in Path(SETTINGS.runs_dir).glob("*/llm/*.json"):
            try:
                usage = json.loads(f.read_text(encoding="utf-8")).get("usage") or {}
                t_in, t_out = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
                mtime = f.stat().st_mtime
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            self.stage_in += t_in
            self.stage_out += t_out
            if mtime > now - self.window_seconds and (t_in or t_out):
                recent.append((mtime, t_in, t_out))
        self._window.extend(sorted(recent))

    def usage_line(self) -> str:
        with self._lock:
            h_in, h_out = self._hour_usage(time.time())
        return (f"[llm] tokens used this stage (logs on this machine): input {self.stage_in:,}/"
                f"{SETTINGS.llm_input_per_stage:,}, output {self.stage_out:,}/{SETTINGS.llm_output_per_stage:,}; "
                f"last hour: input {h_in:,}/{SETTINGS.llm_input_per_hour:,}, "
                f"output {h_out:,}/{SETTINGS.llm_output_per_hour:,}")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    # ------------------------------------------------------------------ public
    def chat(
        self,
        messages: list[dict],
        kind: str,
        tag: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Reply:
        temperature = SETTINGS.llm_temperature if temperature is None else temperature
        max_tokens = max_tokens or SETTINGS.llm_max_tokens
        est_in = estimate_prompt_tokens(messages)
        start = time.monotonic()
        call_id = next(self._seq)
        label = f"#{call_id:05d} task={tag} {kind}"
        if self.log_dir is not None:
            self._journal(f"REQUEST {label} model={SETTINGS.llm_model} max_tokens={max_tokens}",
                          "\n\n".join(f"[{m.get('role', '')}]\n{m.get('content', '')}" for m in messages))
        try:
            if SETTINGS.llm_base_url.startswith("mock:"):
                with self._sem:
                    with self._lock:
                        if self.disabled:
                            raise LLMUnavailable(self.disabled)
                    reply = Reply.make(self._mock(kind, tag), "stop")
                    with self._lock:
                        self.calls += 1
            else:
                reply = self._remote(messages, temperature, max_tokens, est_in, label)
        except Exception as exc:  # noqa: BLE001 - every client-side failure becomes an LLMError
            with self._lock:
                self.failed_calls += 1
            seconds = time.monotonic() - start
            self._log(call_id, kind, tag, messages, f"<<ERROR>> {exc!r}", {}, seconds, temperature, "", max_tokens)
            self._journal(f"ERROR {label} elapsed={seconds:.1f}s", str(exc))
            if isinstance(exc, LLMError):
                raise
            raise LLMError(f"unexpected client error: {exc!r}") from exc
        seconds = time.monotonic() - start
        self._log(call_id, kind, tag, messages, str(reply), reply.usage, seconds, temperature,
                  reply.finish_reason, max_tokens)
        self._journal(f"RESPONSE {label} elapsed={seconds:.1f}s finish={reply.finish_reason} "
                      f"tokens_in={reply.usage.get('prompt_tokens', '?')} "
                      f"tokens_out={reply.usage.get('completion_tokens', '?')}", str(reply))
        return reply

    def ping(self) -> str:
        return self.chat([{"role": "user", "content": "Reply with the single word: pong"}], kind="ping",
                         temperature=0.0, max_tokens=8)

    def stop(self, reason: str) -> None:
        """Refuse every further call (e.g. Ctrl+C). Requests already in flight finish normally."""
        with self._lock:
            self.disabled = self.disabled or reason

    def stats(self) -> dict:
        return {"llm_calls": self.calls, "llm_failed_calls": self.failed_calls,
                "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "charged_estimate": self.charged_estimate, "stage_input_used": self.stage_in,
                "stage_output_used": self.stage_out, "disabled": self.disabled}

    # ---------------------------------------------------------------- internal
    def _hour_usage(self, now: float) -> tuple[int, int]:  # caller holds self._lock
        while self._window and self._window[0][0] <= now - self.window_seconds:
            self._window.popleft()
        return sum(e[1] for e in self._window), sum(e[2] for e in self._window)

    def _admit(self, est_in: int, est_out: int) -> float:
        """Reserve the request (returns 0), or return how long to wait for the hourly limits. Raises when the
        run is stopped, or the stage limits / LLM_TOKEN_BUDGET would be exceeded."""
        with self._lock:
            if self.disabled:
                raise LLMUnavailable(self.disabled)
            est = est_in + est_out
            inflight = self._res_in + self._res_out
            budget = SETTINGS.llm_token_budget
            if budget and self.total_tokens + self.charged_estimate + inflight + est > budget:
                if inflight == 0:
                    self.disabled = (f"token budget exhausted ({self.total_tokens}+{self.charged_estimate} used, "
                                     f"next request ~{est}, LLM_TOKEN_BUDGET={budget})")
                    print(f"[llm] STOP: {self.disabled}", flush=True)
                raise LLMUnavailable(f"token budget: request of ~{est} tokens does not fit")
            if (self.stage_in + self._res_in + est_in > SETTINGS.llm_input_per_stage * 0.98
                    or self.stage_out + self._res_out + est_out > SETTINGS.llm_output_per_stage * 0.98):
                if inflight == 0:
                    self.disabled = (f"stage token limit reached (input {self.stage_in:,}/"
                                     f"{SETTINGS.llm_input_per_stage:,}, output {self.stage_out:,}/"
                                     f"{SETTINGS.llm_output_per_stage:,})")
                    print(f"[llm] STOP: {self.disabled}", flush=True)
                raise LLMUnavailable("stage token limit: the request does not fit")
            now = time.time()
            h_in, h_out = self._hour_usage(now)
            lim_in = SETTINGS.llm_input_per_hour * SETTINGS.llm_limit_margin
            lim_out = SETTINGS.llm_output_per_hour * SETTINGS.llm_limit_margin
            over_in = h_in + self._res_in + est_in - lim_in
            over_out = h_out + self._res_out + est_out - lim_out
            if (over_in > 0 or over_out > 0) and (self._window or inflight):
                freed_in = freed_out = 0
                for t, t_in, t_out in self._window:  # oldest first: when has enough of the hour expired?
                    freed_in += t_in
                    freed_out += t_out
                    if freed_in >= over_in and freed_out >= over_out:
                        return max(1.0, t + self.window_seconds - now)
                return 30.0  # requests in flight must finish first
            self._res_in += est_in
            self._res_out += est_out
            return 0.0

    def _release(self, est_in: int, est_out: int, used: tuple[int, int] | None) -> None:
        with self._lock:
            self._res_in -= est_in
            self._res_out -= est_out
            if used is not None:
                self._window.append((time.time(), used[0], used[1]))
                self.stage_in += used[0]
                self.stage_out += used[1]

    def _note_limit(self, wait: float) -> None:
        now = time.monotonic()
        with self._lock:
            if now - self._limit_note < 60:
                return
            self._limit_note = now
            h_in, h_out = self._hour_usage(time.time())
        print(f"[llm] pacing to the hourly token limits: waiting ~{wait:.0f}s (last hour: input {h_in:,}/"
              f"{SETTINGS.llm_input_per_hour:,}, output {h_out:,}/{SETTINGS.llm_output_per_hour:,})", flush=True)

    def _disable(self, reason: str) -> LLMUnavailable:
        with self._lock:
            if not self.disabled:
                self.disabled = reason
                print(f"[llm] STOP: {reason}", flush=True)
        return LLMUnavailable(reason)

    def _wait_if_paused(self) -> None:
        while True:
            with self._lock:
                left = self.paused_until - time.monotonic()
                started = self._pause_started
            if left <= 0:
                return
            if self.disabled:
                raise LLMUnavailable(self.disabled)
            if started and time.monotonic() - started > SETTINGS.llm_pause_wait:
                raise self._disable(f"LLM API paused/inactive for more than {SETTINGS.llm_pause_wait:.0f}s")
            time.sleep(min(30.0, left, max(0.05, left * self.backoff_scale)))

    def _pause(self, why: str, seconds: float) -> None:
        with self._lock:
            now = time.monotonic()
            if not self._pause_started:
                self._pause_started = now
                print(f"[llm] the API refuses requests for now (pause or rate/token limit); waiting and retrying "
                      f"for up to {SETTINGS.llm_pause_wait:.0f}s: {why[:200]}", flush=True)
            self.paused_until = max(self.paused_until, now + seconds)

    def _on_success(self) -> None:
        with self._lock:
            if self._pause_started:
                print("[llm] API is available again", flush=True)
            self._pause_started = 0.0

    def _remote(self, messages, temperature, max_tokens, est_in, label) -> Reply:
        if not SETTINGS.llm_base_url:
            raise self._disable("LLM_BASE_URL is not set (see .env.example)")
        if not SETTINGS.llm_api_key:
            raise self._disable("no API key: set HACK_TOKEN (or LLM_API_KEY) in .env")
        url = SETTINGS.llm_base_url.rstrip("/") + "/chat/completions"

        def make_body(limit: int) -> bytes:
            # Plain UTF-8, not \uXXXX escapes: Cyrillic statements would otherwise triple the request size (and
            # any size-based quota reservation on the server side).
            return json.dumps({
                "model": SETTINGS.llm_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": limit,
                "stream": False,
            }, ensure_ascii=False).encode("utf-8")

        body = make_body(max_tokens)
        headers = {"Content-Type": "application/json; charset=utf-8",
                   "Authorization": f"Bearer {SETTINGS.llm_api_key}"}
        last, charged, attempt = "?", 0, 0
        http_attempt = 0
        est_out = max_tokens
        while attempt < 6:
            self._wait_if_paused()  # outside the concurrency slot
            wait = 0.0
            with self._sem:
                wait = self._admit(est_in, est_out)
                if not wait:
                    used = None
                    try:
                        http_attempt += 1
                        self._journal(f"HTTP attempt={http_attempt} {label} timeout={SETTINGS.llm_timeout:g}s "
                                      f"max_tokens={max_tokens}", "")
                        sent_at = time.monotonic()
                        kind, info = self._post(url, body, headers)
                        if kind != "ok":
                            self._journal(f"HTTP failure {label} attempt={http_attempt} "
                                          f"elapsed={time.monotonic() - sent_at:.1f}s", info["msg"])
                        if kind == "ok":
                            usage = info.usage
                            if usage.get("prompt_tokens") is None and usage.get("completion_tokens") is None:
                                used = (est_in, est_out)  # unknown usage: assume the reservation was charged
                            else:
                                used = (int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))
                            with self._lock:
                                self.calls += 1
                                self.prompt_tokens += used[0]
                                self.completion_tokens += used[1]
                        elif info.get("charged"):
                            used = (est_in, est_out)  # usage unknown: the reservation may stay charged
                    finally:
                        self._release(est_in, est_out, used)
            if wait:  # the hourly limits are spent: wait outside the slot, no attempt is used up
                self._note_limit(wait)
                time.sleep(min(wait, 30.0))
                continue
            if kind == "ok":
                self._on_success()
                return info
            last = info["msg"]
            if kind == "fatal":
                raise self._disable(f"LLM API refused the request ({last})")
            if kind == "error":
                smaller = _smaller_completion(last, max_tokens) if info.get("too_long") else None
                if smaller is None:
                    raise LLMError(last)
                # prompt + max_tokens exceed the server's context: a shorter answer limit still fits (a 400 is free)
                with self._lock:
                    first, self._shrink_noted = not self._shrink_noted, True
                if first:
                    print(f"[llm] prompt + max_tokens {max_tokens} do not fit the model's context on the server: "
                          f"retrying with max_tokens {smaller} (lower LLM_LONG_MAX_TOKENS / LLM_MAX_TOKENS to avoid "
                          f"this): {last[:200]}", flush=True)
                max_tokens = est_out = smaller
                body = make_body(max_tokens)
                continue
            if kind == "pause":
                retry_after = info.get("retry_after")
                if retry_after is None:  # no quota / concurrency limit: retry soon; a paused API: once a minute
                    retry_after = SETTINGS.llm_retry_429 if info.get("code") in (429, 200) else 60.0
                self._pause(last, retry_after)
                continue  # waiting for the API does not use up attempts
            if info.get("charged"):
                charged += 1
                with self._lock:
                    self.charged_estimate += est_in + est_out
                if charged >= 2:  # each such failure may have burnt a reservation: do not keep paying
                    raise LLMError(f"LLM request failed twice after reaching the server: {last}")
            attempt += 1
            if attempt < 6:
                time.sleep(self.backoff_scale * max(min(60.0, 3.0 * 2 ** (attempt - 1)),
                                                    info.get("retry_after") or 0.0))
        raise LLMError(f"LLM request failed: {last}")

    def _post(self, url: str, body: bytes, headers: dict) -> tuple[str, Any]:
        """One HTTP attempt -> ("ok", Reply) or (kind, {"msg", "charged", "retry_after"})."""
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=SETTINGS.llm_timeout) as resp:
                raw = resp.read()
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("response is not a JSON object")
            if data.get("error") and not data.get("choices"):
                return self._classify(200, json.dumps(data["error"], ensure_ascii=False)[:800], None)
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError("no choices in the response")
            msg = choices[0].get("message")
            if not isinstance(msg, dict):
                raise ValueError("no message in the response")
            content = msg.get("content") or ""
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            return "ok", Reply.make(content if isinstance(content, str) else str(content),
                                    choices[0].get("finish_reason") or "", usage)
        except urllib.error.HTTPError as exc:
            try:
                text = exc.read()[:800].decode(errors="replace")
            except Exception:  # noqa: BLE001
                text = ""
            return self._classify(exc.code, text, _retry_after(exc.headers))
        except urllib.error.URLError as exc:
            # Raised while connecting/sending: the request normally did not reach the model.
            timeout = isinstance(exc.reason, TimeoutError) or "timed out" in str(exc)
            return "retry", {"msg": repr(exc), "charged": timeout, "retry_after": None}
        except (OSError, http.client.HTTPException) as exc:
            # Timeouts, resets, TLS EOF, IncompleteRead, BadStatusLine after the request was sent.
            return "retry", {"msg": repr(exc), "charged": True, "retry_after": None}
        except (ValueError, LookupError, TypeError, AttributeError) as exc:
            return "retry", {"msg": f"malformed response: {exc!r}", "charged": True, "retry_after": None}

    @staticmethod
    def _classify(code: int, text: str, retry_after: float | None) -> tuple[str, Any]:
        low = text.lower()
        info = {"msg": f"HTTP {code}: {text}", "charged": False, "retry_after": retry_after, "code": code}
        if code == 401:
            return "fatal", info
        if code in (403, 423, 429, 503, 200) and any(h in low for h in _PAUSE_HINTS):
            return "pause", info
        # Rate and token limits (per minute / per hour): wait and retry, never give up the run because of them.
        if code == 429 or (code in (402, 403, 200) and any(h in low for h in _WINDOW_HINTS)):
            return "pause", info
        if code in (402, 403):
            return "fatal", info
        if code == 200 and any(h in low for h in _QUOTA_HINTS):
            return "pause", info  # quota-like error body: wait; LLM_PAUSE_WAIT bounds the waiting
        if code == 400 and ("context" in low or "too long" in low or "maximum" in low):
            return "error", dict(info, msg=f"prompt too long: {info['msg']}", too_long=True)
        if code in (408, 409, 425, 503):
            return "retry", info  # rejected before processing: free to retry
        if code in (500, 502, 504, 200):
            return "retry", dict(info, charged=True)  # may have been processed: counts as a charged failure
        return "error", info

    def _mock(self, kind: str, tag: str) -> str:
        base = Path(SETTINGS.llm_base_url[len("mock:"):])
        if not base.is_absolute():
            base = ROOT / base
        parts = kind.split("-")
        for k in range(len(parts), 0, -1):  # "tests-t1-3-r0-general" -> ... -> "tests"
            name = "-".join(parts[:k])
            for cand in (base / tag / f"{name}.md", base / f"{name}.md"):
                if cand.exists():
                    return cand.read_text(encoding="utf-8")
        raise LLMError(f"mock: no canned answer for kind={kind!r} tag={tag!r} in {base}")

    def _journal(self, header: str, body: str) -> None:
        if self.log_dir is None:
            return
        with self._journal_lock:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                with (self.log_dir / "dialogue.log").open("a", encoding="utf-8", errors="backslashreplace") as stream:
                    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {header}\n{body}", file=stream)
            except OSError as exc:
                print(f"[llm] cannot write dialogue log: {exc}", flush=True)

    def _log(self, call_id, kind, tag, messages, text, usage, seconds, temperature, finish_reason, max_tokens):
        if not self.log_dir:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            name = f"{call_id:05d}-{tag or 'x'}-{kind}.json".replace("/", "_")
            (self.log_dir / name).write_text(json.dumps({
                "call_id": call_id, "kind": kind, "tag": tag, "max_tokens": max_tokens,
                "seconds": round(seconds, 2), "temperature": temperature,
                "finish_reason": finish_reason, "usage": usage, "messages": messages, "response": text,
            }, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass


# --------------------------------------------------------------------- parsing

_FENCE_RE = re.compile(r"^[ \t]*```[ \t]*([\w+.-]*)[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
_OPEN_FENCE_RE = re.compile(r"^[ \t]*```[ \t]*([\w+.-]*)[^\n]*\n(.*)\Z", re.M | re.S)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_PY_LANGS = ("", "python", "py", "python3")


def _clean(text: str) -> str:
    return _THINK_RE.sub("", str(text)).replace("\r\n", "\n")


def _blocks(text: str) -> list[tuple[str, str]]:
    blocks = [(lang.lower(), textwrap.dedent(code)) for lang, code in _FENCE_RE.findall(text)]
    if not blocks:  # an unclosed final fence
        m = _OPEN_FENCE_RE.search(text)
        if m:
            blocks = [(m.group(1).lower(), textwrap.dedent(m.group(2)))]
    return blocks


def _compiles(code: str) -> bool:
    try:
        compile(code, "<llm>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def extract_python(text: str, required: str | None = None) -> str | None:
    """Pick the python code block that defines `required` (longest compiling block wins); tolerate CRLF,
    indented or unclosed fences, info strings, and bare code after a prose preamble."""
    text = _clean(text)
    cands = [code for lang, code in _blocks(text) if lang in _PY_LANGS]
    if required:
        cands = [c for c in cands if re.search(rf"^\s*def {re.escape(required)}\s*\(", c, re.M)]
    if cands:
        good = [c for c in cands if _compiles(c)]
        return max(good or cands, key=len)
    if required and "```" not in text:
        m = re.search(r"^(import |from |def |class |@|#)", text, re.M)  # drop a prose preamble
        code = text[m.start():] if m else text
        if re.search(rf"^def {re.escape(required)}\s*\(", code, re.M):
            return code
    return None


def extract_json(text: str) -> dict | None:
    """The first JSON object in the text (fenced or inline); never a scalar or a list."""
    objs = _json_objects(text)
    return objs[0] if objs else None


def _json_objects(text: str) -> list[dict]:
    text = _clean(text)
    dec = json.JSONDecoder()
    out = []
    for cand in [code for _, code in _FENCE_RE.findall(text)] + [text[m.start():] for m in re.finditer(r"\{", text)]:
        try:
            obj, _ = dec.raw_decode(cand.strip())
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def json_bool(text: str, key: str) -> bool | None:
    """Value of a boolean field in the model's (final) JSON answer; None when it cannot be determined."""
    for obj in reversed(_json_objects(text)):
        if key in obj:
            v = obj[key]
            if isinstance(v, bool):
                return v
            if isinstance(v, str) and v.strip().lower() in ("true", "yes", "false", "no"):
                return v.strip().lower() in ("true", "yes")
    m = re.findall(rf'"?{re.escape(key)}"?\s*[:=]\s*"?(true|false|yes|no)\b', _clean(text), re.I)
    return None if not m else m[-1].lower() in ("true", "yes")
