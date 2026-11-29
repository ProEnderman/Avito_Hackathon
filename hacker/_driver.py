"""Isolated driver for LLM-written helper code. Run as:  python3 -I _driver.py <module.py> <mode>

Reads a JSON payload from stdin and writes JSON lines to the ORIGINAL stdout: fd 1 is redirected to
stderr before the helper is imported, so a stray print() cannot corrupt the result. The helper runs in a
worker thread with a large stack; every job has its own time limit, and the whole call has a time budget.
A job stuck in C code that holds the GIL (catastrophic regex, huge big-int arithmetic) cannot be interrupted;
faulthandler's own C thread then ends the process, and the caller keeps the results already sent.

Contract of the helper module:
    validate(inp: str) -> None                      raise (e.g. AssertionError) if the input is invalid
    gen(rng: random.Random, size: str) -> str       size in {"tiny", "small", "medium", "large"}
    enumerate_small() -> list[str]                  optional exhaustive list of tiny inputs
    tests() -> list[str]                            hand-crafted targeted tests
    check(inp: str, expected: str, got: str) -> bool   for problems with several correct answers

Output: {"results": [{"ok": value} | {"error": text, "infra": bool}, ...]} or {"fatal": text}; for gen /
validate / check: {"loaded": true}, then {"k": index, "r": result} per job as soon as it is known, then
{"streamed": n}. Without the last line the process was ended during a job (see scripts.call).
"infra" marks a failure of the helper itself (time limit, recursion or memory exhaustion), not a verdict.
"""
import ctypes
import faulthandler
import importlib.util
import itertools
import json
import os
import random
import sys
import threading
import time
import traceback

STACK_BYTES = 512 << 20
MAX_TESTS = 50
HARD_EXTRA = 15.0  # seconds past its limit after which a job that ignores JobTimeout ends the process


class JobTimeout(BaseException):
    """Injected into the worker thread; BaseException so that `except Exception` in helper code does not eat it."""


class InputRejected(Exception):
    """An invalid-input verdict whose reason can be shown without a Python traceback."""


def _err(exc):
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return ("".join(tb[-3:]))[-1500:]


def _as_text(x):
    if isinstance(x, (bytes, bytearray)):
        x = bytes(x).decode(errors="replace")
    if isinstance(x, (list, tuple)):
        x = "\n".join(" ".join(map(str, e)) if isinstance(e, (list, tuple)) else
                      (bytes(e).decode(errors="replace") if isinstance(e, (bytes, bytearray)) else str(e))
                      for e in x)
    x = str(x)
    return x if x.endswith("\n") else x + "\n"


def _run_jobs(fns, job_seconds, deadline, emit=None, hard_extra=HARD_EXTRA):
    """Run callables one by one in a big-stack worker thread; per-job time limit; overall deadline.
    Returns (results, complete); `emit` receives every result as soon as it is known."""
    n = len(fns)
    results: list = [None] * n
    state = {"i": -1, "t0": 0.0}
    timeout_res = {"error": f"time limit: the job took more than {job_seconds:g}s", "infra": True}
    fired: dict = {}  # job index -> when JobTimeout was injected; read by the worker as well

    def put(k, res):
        results[k] = res
        if emit is not None:
            emit({"k": k, "r": res})

    def worker():
        nxt = 0
        while nxt < n:
            try:
                while nxt < n:
                    k = nxt
                    if time.monotonic() > deadline:
                        for j in range(k, n):
                            put(j, {"error": "skipped: the time budget of the call is exhausted", "infra": True})
                        nxt = n
                        break
                    state["t0"] = time.monotonic()
                    state["i"] = k
                    # Hard limit that needs no GIL: the watchdog below cannot run while C code holds it.
                    faulthandler.dump_traceback_later(job_seconds + hard_extra, exit=True)
                    try:
                        res = {"ok": fns[k]()}
                    except JobTimeout:
                        res = dict(timeout_res)
                    except InputRejected as exc:
                        res = {"error": f"rejected input: {str(exc)[:300]}"}
                    except (RecursionError, MemoryError) as exc:
                        res = {"error": _err(exc), "infra": True}
                    except BaseException as exc:  # noqa: BLE001 - report anything (AssertionError, ...)
                        res = {"error": _err(exc)}
                    faulthandler.cancel_dump_traceback_later()
                    if k in fired or time.monotonic() - state["t0"] > job_seconds:
                        # Over its limit: whatever the helper returned (a bare `except:` swallows JobTimeout
                        # and turns it into False / AssertionError / "valid") is not a verdict.
                        res = dict(timeout_res)
                    state["i"] = -1
                    put(k, res)
                    nxt = k + 1
            except JobTimeout:  # delivered just outside the job's own try
                faulthandler.cancel_dump_traceback_later()
                state["i"] = -1
                if nxt < n and results[nxt] is None:
                    put(nxt, dict(timeout_res))
                nxt += 1

    threading.stack_size(STACK_BYTES)
    th = threading.Thread(target=worker, daemon=True)
    th.start()
    complete = True
    while th.is_alive():
        th.join(0.05)
        k = state["i"]
        if k < 0:
            continue
        running = time.monotonic() - state["t0"]
        if k not in fired and running > job_seconds:
            fired[k] = time.monotonic()
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(th.ident or 0), ctypes.py_object(JobTimeout))
        elif k in fired and time.monotonic() - fired[k] > 10:
            complete = False
            break  # stuck inside C code that ignores the async exception: give up on the rest
    return [r if r is not None else {"error": "time limit: the job did not stop", "infra": True}
            for r in results], complete


def _load(path):
    spec = importlib.util.spec_from_file_location("helper", path)
    assert spec is not None and spec.loader is not None, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules["helper"] = mod  # dataclasses, pickle and typing look the module up here
    spec.loader.exec_module(mod)
    return mod


def _validate_one(mod, t):
    try:
        r = mod.validate(t)
    except (AssertionError, ValueError) as exc:
        raise InputRejected(str(exc).strip() or "validator rejected the input") from None
    if r is False:
        raise InputRejected("validate() returned False")
    if isinstance(r, str) and r.strip():
        raise InputRejected(r.strip())
    return True


def _gen_one(mod, seed, size):
    random.seed(seed)  # helpers that use the global `random` must not repeat themselves across calls
    return _as_text(mod.gen(random.Random(seed), size))


def _tests_list(mod, tagged=False):
    r = mod.tests()
    if isinstance(r, (str, bytes, bytearray, dict)):
        r = [r]
    results = []
    for t in itertools.islice(r, MAX_TESTS):
        if tagged and isinstance(t, dict):
            row = {k: v for k, v in t.items() if k in ("hypothesis_id", "scale", "size")
                   and type(v) in (int, str)}
            if isinstance(t.get("input"), (str, bytes, bytearray)):
                row["input"] = _as_text(t["input"])
            results.append(row)
        else:
            results.append(_as_text(t))
    return results


def _enum_list(mod, limit):
    fn = getattr(mod, "enumerate_small", None)
    return [_as_text(t) for t in itertools.islice(fn(), limit)] if fn else []


def run(path, mode, payload, emit):
    job = float(payload.get("job_seconds", 20))
    budget = float(payload.get("budget", 600))
    deadline = time.monotonic() + budget
    holder = {}

    def load():
        holder["mod"] = _load(path)
    first = _run_jobs([load], min(budget, max(job, 30.0)), deadline + 1)[0][0]
    if "error" in first:
        return {"fatal": "import failed: " + first["error"]}
    mod = holder["mod"]

    fns = None
    if mode == "gen":
        fns = [lambda s=s, z=z: _gen_one(mod, s, z) for s, z in payload["jobs"]]
    elif mode == "validate":
        fns = [lambda t=t: _validate_one(mod, t) for t in payload["tests"]]
    elif mode == "check":
        fns = [lambda c=c: bool(mod.check(c["inp"], c["expected"], c["got"])) for c in payload["cases"]]
    if fns is not None:
        emit({"loaded": True})
        results, complete = _run_jobs(fns, job, deadline, emit, float(payload.get("hard_extra", HARD_EXTRA)))
        return {"streamed": len(results)} if complete else None  # None: the caller reruns the rest
    if mode in ("tests", "enum"):
        left = max(1.0, deadline - time.monotonic())
        if mode == "tests":
            one = _run_jobs([lambda: _tests_list(mod, payload.get("tagged", False))], left, deadline + 1)[0][0]
        else:
            one = _run_jobs([lambda: _enum_list(mod, int(payload.get("limit", 3000)))], left, deadline + 1)[0][0]
        if "error" in one:
            return {"fatal": f"{mode}: " + one["error"]}
        return {"results": [{"ok": t} for t in one["ok"]]}
    return {"fatal": f"unknown mode {mode}"}


def _limit_resources(cpu_seconds):
    """Hard limits for this process before any model-written code runs (it cannot raise them again)."""
    try:
        import resource
    except ImportError:
        return
    limits = [(resource.RLIMIT_CPU, int(cpu_seconds) + 1), (resource.RLIMIT_FSIZE, 64 << 20),
              (resource.RLIMIT_CORE, 0)]
    if sys.platform.startswith("linux"):
        limits.append((resource.RLIMIT_AS, 8 << 30))  # not enforced on macOS
    for res, value in limits:
        try:
            _, hard = resource.getrlimit(res)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(res, (value, value))
        except (ValueError, OSError):
            pass


def main():
    real_out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    path, mode = sys.argv[1], sys.argv[2]

    def emit(obj):
        real_out.write(json.dumps(obj) + "\n")
        real_out.flush()
    try:
        payload = json.loads(sys.stdin.read() or "{}")
        _limit_resources(float(payload.get("cpu_seconds", 900)))
        sys.setrecursionlimit(10 ** 6)
        out = run(path, mode, payload, emit)
    except BaseException as exc:  # noqa: BLE001
        out = {"fatal": _err(exc)}
    if out is not None:
        emit(out)
    os._exit(0 if out is not None else 3)  # do not wait for a worker thread that may still be stuck


if __name__ == "__main__":
    main()
