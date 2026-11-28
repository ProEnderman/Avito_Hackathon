"""Running LLM-written helper modules (validator / generator / checker / targeted tests) safely."""
from __future__ import annotations

import atexit
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .config import ROOT, SETTINGS

DRIVER = Path(__file__).with_name("_driver.py")
_SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# Credential stores in the home directory that model-written code has no reason to read.
_HOME_SECRETS = (".ssh", ".gnupg", ".aws", ".azure", ".config", ".docker", ".kube", ".netrc", ".git-credentials",
                 ".claude", ".pypirc", "Library/Keychains")


# Model-written helpers (tests, generators, validators) handle numbers of thousands of digits, and Python 3.11+
# refuses int <-> str conversions longer than 4300 digits. -I (isolated mode) ignores PYTHON* environment
# variables, so the limit is lifted on the command line (older interpreters ignore an unknown -X option).
HELPER_PY_FLAGS = ("-X", "int_max_str_digits=0")


def clean_env() -> dict[str, str]:
    """Environment for code we did not write (model helpers, solutions): no secrets. HACK_TOKEN and the
    other keys from .env live in os.environ of the orchestrator and must never reach that code."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TMPDIR": tempfile.gettempdir()}
    for key in ("LANG", "LC_ALL", "LC_CTYPE"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


# ---------------------------------------------------------------- staging: model code never runs from the project

_stage_lock = threading.Lock()
_stage_dir: list[Path] = []


def stage_dir() -> Path:
    """Private temp dir holding the driver and copies of the helper modules (the project dir stays unreadable)."""
    with _stage_lock:
        if not _stage_dir:
            d = Path(os.path.realpath(tempfile.mkdtemp(prefix="hacker-helpers-")))
            atexit.register(shutil.rmtree, d, True)
            _stage_dir.append(d)
        return _stage_dir[0]


def _stage(path: Path, name: str | None = None) -> Path:
    """Copy into the stage dir; an existing copy is re-checked byte for byte before every use (the sandbox cannot
    write there, and this also catches tampering when no sandbox is available)."""
    data = path.read_bytes()
    target = stage_dir() / (name or f"m{hashlib.sha1(data).hexdigest()[:20]}.py")
    try:
        if target.read_bytes() == data:
            return target
    except OSError:
        pass
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, target)
    return target


def _driver_path() -> Path:
    return _stage(DRIVER, "_driver.py")


def _real(p) -> str:
    return os.path.realpath(str(p)).replace('"', "")


def _python_dirs() -> list[str]:
    exe = _real(sys.executable)
    return sorted({_real(sys.prefix), _real(sys.base_prefix), _real(sys.exec_prefix), os.path.dirname(exe)})


def _inside(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


# ---------------------------------------------------------------- sandboxes

def _macos_profile(stage: Path) -> str:
    tmp, home, root = _real(tempfile.gettempdir()), _real(Path.home()), _real(ROOT)
    denied = [root] + [f"{home}/{p}" for p in _HOME_SECRETS]
    profile = ("(version 1)(allow default)(deny network*)(deny file-write*)"
               f'(allow file-write* (literal "/dev/null") (literal "/dev/dtracehelper") (subpath "{tmp}"))'
               f'(deny file-write* (subpath "{_real(stage)}"))'  # trusted copies: read-only for model code
               "(deny file-read* " + " ".join(f'(subpath "{d}")' for d in denied) + ")")
    back = [d for d in _python_dirs() if _inside(d, denied)] + [_real(stage)]  # e.g. a venv inside the project
    return profile + "(allow file-read* " + " ".join(f'(subpath "{d}")' for d in back) + ")"


def _bwrap_args(stage: Path) -> tuple[str, ...]:
    home, root = _real(Path.home()), _real(ROOT)
    args = ["bwrap", "--die-with-parent", "--unshare-all", "--ro-bind", "/", "/", "--dev", "/dev",
            "--proc", "/proc", "--tmpfs", home]
    if not _inside(root, [home]):
        args += ["--tmpfs", root]
    args += ["--tmpfs", "/tmp"]
    for d in _python_dirs():  # python itself may live in the hidden dirs (pyenv, a venv)
        if _inside(d, [home, root, "/tmp"]):
            args += ["--ro-bind", d, d]
    return (*args, "--ro-bind", str(stage), str(stage))  # trusted copies: read-only; scratch is the /tmp tmpfs


_KIND = {"sandbox-exec": "macOS sandbox-exec: no network; the project dir and credential dirs are unreadable; "
                         "writes only to the temp dir",
         "bwrap": "bubblewrap: no network; home and project dirs hidden; writes only to a private temp dir",
         "unshare": "network namespace only: no network, but files (e.g. .env) are NOT protected",
         "none": "no sandbox: files (e.g. .env) are NOT protected"}


def _probe(prefix: tuple[str, ...], stage: Path) -> bool:
    """Run the real driver on a tiny staged module through `prefix`."""
    try:
        mod = stage / "probe_helper.py"
        mod.write_text("def validate(inp):\n    assert inp == 'ok'\n")
        r = subprocess.run([*prefix, sys.executable, "-I", *HELPER_PY_FLAGS, str(_driver_path()), str(mod), "validate"],
                           input=json.dumps({"tests": ["ok", "no"], "job_seconds": 5, "budget": 20}),
                           capture_output=True, text=True, timeout=60, env=clean_env(), cwd=stage)
        res = [m for m in _messages(r.stdout) if "k" in m]
        return [("ok" in m["r"]) for m in sorted(res, key=lambda m: m["k"])] == [True, False]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return False


@functools.lru_cache(maxsize=1)
def _sandbox() -> tuple[str, tuple[str, ...]]:
    stage = stage_dir()
    cands: list[tuple[str, tuple[str, ...]]] = []
    if sys.platform == "darwin" and os.path.exists(_SANDBOX_EXEC):
        cands.append(("sandbox-exec", (_SANDBOX_EXEC, "-p", _macos_profile(stage))))
    elif sys.platform.startswith("linux"):
        if shutil.which("bwrap"):
            cands.append(("bwrap", _bwrap_args(stage)))
        if shutil.which("unshare"):
            cands.append(("unshare", ("unshare", "--user", "--map-root-user", "--net")))
    for kind, prefix in cands:
        if _probe(prefix, stage):
            return kind, prefix
    return "none", ()


def sandbox_prefix() -> tuple[str, ...]:
    return _sandbox()[1]


def sandbox_kind() -> str:
    return _sandbox()[0]


def sandbox_description() -> str:
    return (f"{_KIND[sandbox_kind()]}; always: no secrets in the environment, resource limits"
            + ("" if sandbox_kind() in ("sandbox-exec", "bwrap") else
               " — run on macOS or install bubblewrap (bwrap) to protect files as well"))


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
            [*sandbox_prefix(), sys.executable, "-I", *HELPER_PY_FLAGS, str(_driver_path()), str(_stage(module)), mode],
            input=json.dumps(dict(payload or {}, job_seconds=job, budget=budget, cpu_seconds=timeout)),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=clean_env(),
            cwd=stage_dir(),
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
