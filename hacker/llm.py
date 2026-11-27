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

Every call is logged to runs/<run_id>/llm/ so experiments can be analysed for the defense.
LLM_BASE_URL=mock:<dir> replays canned answers from <dir>/[<tag>/]<kind>.md (pipeline self-tests).
"""
from __future__ import annotations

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


_QUOTA_HINTS = ("insufficient", "exhausted", "quota", "budget", "balance", "credit")
_PAUSE_HINTS = ("paused", "suspended", "not active", "inactive", "stage", "closed", "not started")
_RATE_HINTS = ("rate", "per minute", "per second", "retry", "too many", "concurren", "slow down")


def _retry_after(headers) -> float | None:
    try:
        value = headers.get("Retry-After") if headers is not None else None
        return min(120.0, max(0.0, float(value))) if value else None
    except (TypeError, ValueError):
        return None


class LLM:
    backoff_scale = 1.0  # multiplies every retry sleep (tests set it to ~0)

    def __init__(self, log_dir: Path | None = None):
        self.log_dir = log_dir
        self._sem = threading.Semaphore(SETTINGS.llm_concurrency)
        self._seq = itertools.count(1)
        self._lock = threading.Lock()
        self.calls = 0
        self.failed_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.charged_estimate = 0     # tokens of failed requests that may have been charged anyway
        self._inflight = 0            # reserved estimate of requests being processed right now
        self.disabled: str | None = None
        self.paused_until = 0.0
        self._pause_started = 0.0
        self._quota_since = 0.0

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
        est = sum(len(str(m.get("content") or "")) for m in messages) // 3 + max_tokens
        start = time.monotonic()
        try:
            if SETTINGS.llm_base_url.startswith("mock:"):
                with self._sem:
                    self._admit(0)
                    reply = Reply.make(self._mock(kind, tag), "stop")
                    with self._lock:
                        self.calls += 1
            else:
                reply = self._remote(messages, temperature, max_tokens, est)
        except Exception as exc:  # noqa: BLE001 - every client-side failure becomes an LLMError
            with self._lock:
                self.failed_calls += 1
            self._log(kind, tag, messages, f"<<ERROR>> {exc!r}", {}, time.monotonic() - start, temperature, "")
            if isinstance(exc, LLMError):
                raise
            raise LLMError(f"unexpected client error: {exc!r}") from exc
        self._log(kind, tag, messages, str(reply), reply.usage, time.monotonic() - start, temperature,
                  reply.finish_reason)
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
                "charged_estimate": self.charged_estimate, "disabled": self.disabled}

    # ---------------------------------------------------------------- internal
    def _admit(self, est: int) -> None:
        """Refuse the call if the run is stopped or would exceed the token budget; reserve `est` otherwise."""
        with self._lock:
            if self.disabled:
                raise LLMUnavailable(self.disabled)
            budget = SETTINGS.llm_token_budget
            if budget and self.total_tokens + self.charged_estimate + self._inflight + est > budget:
                if self._inflight == 0:
                    self.disabled = (f"token budget exhausted ({self.total_tokens}+{self.charged_estimate} used, "
                                     f"next request ~{est}, LLM_TOKEN_BUDGET={budget})")
                    print(f"[llm] STOP: {self.disabled}", flush=True)
                raise LLMUnavailable(f"token budget: request of ~{est} tokens does not fit")
            self._inflight += est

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
                print(f"[llm] API paused/inactive, waiting and probing (up to {SETTINGS.llm_pause_wait:.0f}s): "
                      f"{why[:200]}", flush=True)
            self.paused_until = max(self.paused_until, now + seconds)

    def _on_success(self) -> None:
        with self._lock:
            if self._pause_started:
                print("[llm] API is available again", flush=True)
            self._pause_started = 0.0
            self._quota_since = 0.0

    def _remote(self, messages, temperature, max_tokens, est) -> Reply:
        if not SETTINGS.llm_base_url:
            raise self._disable("LLM_BASE_URL is not set (see .env.example)")
        if not SETTINGS.llm_api_key:
            raise self._disable("no API key: set HACK_TOKEN (or LLM_API_KEY) in .env")
        url = SETTINGS.llm_base_url.rstrip("/") + "/chat/completions"
        body = json.dumps({
            "model": SETTINGS.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {SETTINGS.llm_api_key}"}
        last, charged, attempt = "?", 0, 0
        while attempt < 6:
            self._wait_if_paused()  # outside the concurrency slot
            with self._sem:
                self._admit(est)
                try:
                    kind, info = self._post(url, body, headers)
                    if kind == "ok":
                        usage = info.usage
                        with self._lock:
                            self.calls += 1
                            if usage.get("prompt_tokens") is None and usage.get("completion_tokens") is None:
                                self.prompt_tokens += est  # unknown usage: assume the reservation was charged
                            else:
                                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                finally:
                    with self._lock:
                        self._inflight -= est
            if kind == "ok":
                self._on_success()
                return info
            last = info["msg"]
            if kind == "fatal":
                raise self._disable(f"LLM API refused the request ({last})")
            if kind == "error":
                raise LLMError(last)
            if kind == "pause":
                self._pause(last, info.get("retry_after") or 60.0)
                continue  # waiting for the API does not use up attempts
            if kind == "quota":
                with self._lock:
                    self._quota_since = self._quota_since or time.monotonic()
                    persisting = time.monotonic() - self._quota_since
                if persisting > 600:
                    raise self._disable(f"quota errors for {persisting:.0f}s ({last})")
            if info.get("charged"):
                charged += 1
                with self._lock:
                    self.charged_estimate += est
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
        info = {"msg": f"HTTP {code}: {text}", "charged": False, "retry_after": retry_after}
        if code == 401:
            return "fatal", info
        if code in (403, 423, 503, 200) and any(h in low for h in _PAUSE_HINTS):
            return "pause", info
        if code in (402, 403):
            return "fatal", info
        if code in (429, 200) and any(h in low for h in _QUOTA_HINTS) and retry_after is None \
                and not any(h in low for h in _RATE_HINTS):
            return "quota", info
        if code == 400 and ("context" in low or "too long" in low or "maximum" in low):
            return "error", dict(info, msg=f"prompt too long: {info['msg']}")
        if code in (408, 409, 425, 429, 503):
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

    def _log(self, kind, tag, messages, text, usage, seconds, temperature, finish_reason):
        if not self.log_dir:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            name = f"{next(self._seq):05d}-{tag or 'x'}-{kind}.json".replace("/", "_")
            (self.log_dir / name).write_text(json.dumps({
                "kind": kind, "tag": tag, "seconds": round(seconds, 2), "temperature": temperature,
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
