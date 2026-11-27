"""Running LLM-written helper modules (validator / generator / checker / targeted tests) safely."""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .config import SETTINGS

DRIVER = Path(__file__).with_name("_driver.py")
_SANDBOX_EXEC = "/usr/bin/sandbox-exec"


def clean_env() -> dict[str, str]:
    """Environment for code we did not write (model helpers, solutions): no secrets. HACK_TOKEN and the
    other keys from .env live in os.environ of the orchestrator and must never reach that code."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": tempfile.gettempdir()}
    for key in ("LANG", "LC_ALL", "LC_CTYPE"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def _sandbox_profile() -> str:
    tmp = os.path.realpath(tempfile.gettempdir()).replace('"', "")
    return ("(version 1)(allow default)(deny network*)(deny file-write*)"
            f'(allow file-write* (literal "/dev/null") (literal "/dev/dtracehelper") (subpath "{tmp}"))')


@functools.lru_cache(maxsize=1)
def sandbox_prefix() -> tuple[str, ...]:
    """Command prefix that isolates model-written code, or () if none works on this machine.
    macOS: sandbox-exec, no network and no file writes outside the temp dir.
    Linux: an unprivileged user + network namespace (no network), when the kernel allows it."""
    cands: list[tuple[str, ...]] = []
    if sys.platform == "darwin" and os.path.exists(_SANDBOX_EXEC):
        cands.append((_SANDBOX_EXEC, "-p", _sandbox_profile()))
    elif sys.platform.startswith("linux"):
        cands.append(("unshare", "--user", "--map-root-user", "--net"))
    for prefix in cands:
        try:
            r = subprocess.run([*prefix, sys.executable, "-I", "-c", "print('ok')"], capture_output=True,
                               text=True, timeout=20, env=clean_env())
            if r.returncode == 0 and r.stdout.strip() == "ok":
                return prefix
        except (OSError, subprocess.SubprocessError):
            pass
    return ()


def sandbox_description() -> str:
    prefix = sandbox_prefix()
    if not prefix:
        return "no sandbox available: model code runs without secrets and with resource limits only"
    if prefix[0] == _SANDBOX_EXEC:
        return "macOS sandbox-exec: no network, writes only to the temp dir, no secrets, resource limits"
    return "Linux user+net namespace: no network, no secrets, resource limits"
JOB_KEYS = {"gen": "jobs", "validate": "tests", "check": "cases"}  # modes made of independent jobs


class ScriptError(RuntimeError):
    """The helper module failed as a whole (import error, interpreter crash, time limit of the call)."""


@dataclass
class Item:
    value: object | None
    error: str | None = None
    infra: bool = False   # the helper itself failed on this job (time limit, recursion/memory): not a verdict


def _item(r: dict) -> Item:
    return Item(r.get("ok"), r.get("error"), bool(r.get("infra")))


def _messages(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def call(module: Path, mode: str, payload: dict | None = None, budget: float = 60.0,
         job_seconds: float | None = None) -> list[Item]:
    """Run `mode` of the helper module. `budget`: seconds for the whole call (jobs not started by then are
    reported as infra errors); `job_seconds`: limit for one job (default HELPER_JOB_SECONDS)."""
    job = job_seconds if job_seconds is not None else SETTINGS.helper_job_seconds
    started = time.monotonic()
    timeout = budget + job + 30  # the driver stops on its own well before this; this is the last resort
    try:
        res = subprocess.run(
            [*sandbox_prefix(), sys.executable, "-I", str(DRIVER), str(module), mode],
            input=json.dumps(dict(payload or {}, job_seconds=job, budget=budget, cpu_seconds=timeout)),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=clean_env(),
        )
        stdout = res.stdout
        cut = res.stderr.rfind("Timeout (")  # faulthandler stopped a job stuck in uninterruptible C code
        why = (f"timed out: stuck in code that cannot be interrupted\n{res.stderr[cut:cut + 1200]}" if cut >= 0
               else f"the helper process died (exit={res.returncode}), stderr: {res.stderr[-1500:]}")
    except subprocess.TimeoutExpired as exc:
        raw = exc.stdout or b""
        stdout = raw.decode(errors="replace") if isinstance(raw, bytes) else raw
        why = f"timed out after {timeout:.0f}s"
    msgs = _messages(stdout)
    last = msgs[-1] if msgs else {}
    if "fatal" in last:
        raise ScriptError(f"{mode}: {last['fatal']}")
    if "results" in last:
        return [_item(r) for r in last["results"]]
    key = JOB_KEYS.get(mode)
    jobs = list((payload or {}).get(key) or []) if key else []
    got: dict[int, dict] = {}
    for m in msgs:
        if isinstance(m.get("k"), int) and isinstance(m.get("r"), dict):
            got.setdefault(m["k"], m["r"])
    if "streamed" in last:
        return [_item(got.get(k, {"error": "no result from the driver", "infra": True})) for k in range(len(jobs))]
    if not (key and jobs and any(m.get("loaded") for m in msgs)):
        if stdout.strip() and not msgs:
            raise ScriptError(f"{mode}: malformed driver output: {stdout[:300]}")
        raise ScriptError(f"{mode}: {why}")
    # The process ended during a job (stuck in C code that holds the GIL, or a crash): keep the finished
    # jobs, blame the first unfinished one and run the rest again in a new process.
    items: list[Item | None] = [_item(got[k]) if k in got else None for k in range(len(jobs))]
    stuck = next((k for k, it in enumerate(items) if it is None), None)
    if stuck is None:
        return items  # type: ignore[return-value]
    items[stuck] = Item(None, f"time limit: the job never returned ({why[:1200]})", True)
    rest = [k for k in range(stuck + 1, len(jobs)) if items[k] is None]
    left = budget - (time.monotonic() - started)
    sub = [Item(None, "skipped: the time budget of the call is exhausted", True)] * len(rest)
    if rest and left >= 1:
        try:
            sub = call(module, mode, dict(payload or {}, **{key: [jobs[k] for k in rest]}), budget=left,
                       job_seconds=job)
        except ScriptError as exc:
            sub = [Item(None, str(exc), True)] * len(rest)
    for k, it in zip(rest, sub):
        items[k] = it
    return items  # type: ignore[return-value]


def write_module(path: Path, code: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return path
