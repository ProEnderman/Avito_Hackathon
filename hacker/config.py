"""Runtime settings, all overridable through environment variables (or a .env file)."""
from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def parse_dotenv_line(line: str) -> tuple[str, str] | None:
    """KEY=VALUE with optional `export `, quotes and unquoted inline `# comments` (standard dotenv syntax)."""
    line = line.strip()
    if line.startswith("export "):
        line = line[len("export "):].lstrip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, _, value = line.partition("=")
    key, value = key.strip(), value.strip()
    if not key:
        return None
    quote = value[:1]
    if quote in ("'", '"') and value.find(quote, 1) > 0:
        value = value[1:value.find(quote, 1)]
    else:
        value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
    return key, value


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():  # -sig: tolerate a BOM
        kv = parse_dotenv_line(raw)
        if kv:
            os.environ.setdefault(*kv)


_load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _num(name: str, default: str) -> float:
    raw = os.environ.get(name, "").strip() or default
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"config error: {name}={raw!r} is not a number (check .env)") from None


def _int(name: str, default: str) -> int:
    raw = os.environ.get(name, "").strip() or default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"config error: {name}={raw!r} is not an integer (check .env)") from None


def _find_cxx() -> str:
    # bits/stdc++.h needs real GCC; Apple clang (/usr/bin/g++) does not ship it.
    for cand in ("g++-15", "g++-14", "g++-13", "g++"):
        path = shutil.which(cand)
        if path:
            return path
    return "g++"


def _api_key() -> str:
    # One team key serves both the model API and client.py (HACK_TOKEN). LLM_API_KEY is an explicit override.
    return _env("LLM_API_KEY", "") or _env("HACK_TOKEN", "") or _env("TEAM_API_KEY", "")


def key_warnings() -> list[str]:
    """Silent key mix-ups are expensive (401 disables the LLM for the whole run): report them up front."""
    out = []
    hack, llm, team = _env("HACK_TOKEN", ""), _env("LLM_API_KEY", ""), _env("TEAM_API_KEY", "")
    if llm and hack and llm != hack:
        out.append("LLM_API_KEY differs from HACK_TOKEN: the model API uses LLM_API_KEY, client.py uses HACK_TOKEN")
    if team and hack and team != hack and not llm:
        out.append("TEAM_API_KEY differs from HACK_TOKEN: the model API uses HACK_TOKEN")
    if not (hack or llm or team):
        out.append("no key: put HACK_TOKEN=<team key> into .env")
    return out


@dataclass
class Settings:
    # --- LLM (OpenAI-compatible endpoint serving Qwen Coder, provided by FKN) ---
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://hack-contest.hse-hack-club.ru/v1"))
    llm_api_key: str = field(default_factory=_api_key)
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "Qwen/Qwen3-Coder-Next"))
    llm_temperature: float = field(default_factory=lambda: _num("LLM_TEMPERATURE", "0.4"))
    # The API reserves quota for prompt + max_tokens while a request runs: keep it modest.
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", "6000"))
    # Answers that are long by nature (targeted tests, exhaustive enumerators, biased generators): with 3000-4000
    # tokens many of them were cut off and had to be written again.
    llm_long_max_tokens: int = field(default_factory=lambda: _int("LLM_LONG_MAX_TOKENS", "12288"))
    # Long timeout on purpose: an aborted request leaves its quota reservation charged.
    llm_timeout: float = field(default_factory=lambda: _num("LLM_TIMEOUT", "600"))
    llm_concurrency: int = field(default_factory=lambda: _int("LLM_CONCURRENCY", "4"))
    # Stop issuing new LLM requests after this many total tokens in one run (0 = unlimited).
    llm_token_budget: int = field(default_factory=lambda: _int("LLM_TOKEN_BUDGET", "0"))
    # How long to wait for a paused / not yet active / rate-limited API before giving up for this run (seconds).
    llm_pause_wait: float = field(default_factory=lambda: _num("LLM_PAUSE_WAIT", "3600"))
    # Retry interval after a 429 (no quota left / too many concurrent generations), unless the server sends
    # Retry-After. Refused requests cost nothing, so retrying often resumes work as soon as quota frees up.
    llm_retry_429: float = field(default_factory=lambda: _num("LLM_RETRY_429", "5"))
    # Team limits of the contest API (shown on the team page): tokens per hour and per stage, input and output.
    # The client paces itself to stay below LLM_LIMIT_MARGIN of the hourly limits and stops at the stage limits.
    llm_input_per_hour: int = field(default_factory=lambda: _int("LLM_INPUT_PER_HOUR", "10000000"))
    llm_output_per_hour: int = field(default_factory=lambda: _int("LLM_OUTPUT_PER_HOUR", "10000000"))
    llm_input_per_stage: int = field(default_factory=lambda: _int("LLM_INPUT_PER_STAGE", "20000000"))
    llm_output_per_stage: int = field(default_factory=lambda: _int("LLM_OUTPUT_PER_STAGE", "10000000"))
    llm_limit_margin: float = field(default_factory=lambda: _num("LLM_LIMIT_MARGIN", "0.9"))

    # --- contest client (vendor/client.py, official) ---
    client_py: Path = field(default_factory=lambda: Path(_env("CLIENT_PY", str(ROOT / "vendor" / "client.py"))))
    submit_interval: float = field(default_factory=lambda: _num("SUBMIT_INTERVAL", "30"))
    # Also auto-submit flagged finds (~ platform risk, u/! uncertain WA, ? unvalidated or flaky). The organizers
    # confirmed there is no penalty for a failed hack, and a test the judge does not accept reopens the pair.
    submit_flagged: bool = field(default_factory=lambda: _env("SUBMIT_FLAGGED", "1").strip().lower()
                                 in ("1", "true", "yes", "on"))
    submit_max_bytes: int = field(default_factory=lambda: _int("SUBMIT_MAX_BYTES", str(14 * 1024 * 1024)))
    # Targeted rounds tell the model which lines of a wrong C++ solution never ran on our tests (gcov): the bug
    # most likely hides behind them. 0 = off.
    coverage_hints: bool = field(default_factory=lambda: _env("COVERAGE_HINTS", "1").strip().lower()
                                 in ("1", "true", "yes", "on"))
    # Tests a wrong C++ solution passes are also run on probe builds (libstdc++ bounds checks; on macOS the default
    # 8 MiB stack): undefined behaviour found there is recorded as a flagged find (Judge.ub_probe). On by default
    # only on macOS, whose heap layout hides what the Linux judge shows; on a Linux machine like the judge's the
    # normal build already behaves as there.
    ub_probe: bool = field(default_factory=lambda: _env("UB_PROBE", "1" if sys.platform == "darwin" else "0")
                           .strip().lower() in ("1", "true", "yes", "on"))
    # Upload limits announced by the organizers: 10 MB for one test file, 15 MB for a ZIP, 20 MB for a ZIP after
    # unpacking. Tests above MAX_TEST_BYTES are treated as invalid, so the model is told to make them smaller.
    max_test_bytes: int = field(default_factory=lambda: _int("MAX_TEST_BYTES", "10000000"))
    submit_max_unzipped: int = field(default_factory=lambda: _int("SUBMIT_MAX_UNZIPPED", "19000000"))

    # --- toolchain ---
    cxx: str = field(default_factory=lambda: _env("CXX", _find_cxx()))
    cxx_flags: str = field(default_factory=lambda: _env("CXX_FLAGS", "-std=c++17 -O2 -pipe"))
    python: str = field(default_factory=lambda: _env("SOLUTION_PYTHON", "python3"))
    # Python solutions run with this int<->str digit limit (PYTHONINTMAXSTRDIGITS). Python 3.11+ limits int(str)
    # to 4300 digits by default, but the contest judge runs without that limit (it rejected every such RE), so
    # "0" (no limit) makes local verdicts match the judge. Empty = the interpreter's own default.
    py_int_max_str_digits: str = field(default_factory=lambda: _env("PY_INT_MAX_STR_DIGITS", "0"))

    # --- judging ---
    # A run counts as TLE only if local CPU time exceeds time_limit * tle_factor.
    # Conservative default: the judge's "TL threshold" was announced as 2x the limit.
    tle_factor: float = field(default_factory=lambda: _num("TLE_FACTOR", "2.0"))
    # How many times a found test is re-run on the wrong solution (catches randomized solutions).
    confirm_runs: int = field(default_factory=lambda: _int("CONFIRM_RUNS", "3"))
    # Time limit for one job of LLM-written helper code (one validate/check/gen call on one input).
    helper_job_seconds: float = field(default_factory=lambda: _num("HELPER_JOB_SECONDS", "20"))

    # --- search budgets ---
    workers: int = field(default_factory=lambda: _int("WORKERS", str(max(2, (os.cpu_count() or 4) - 2))))
    problem_workers: int = field(default_factory=lambda: _int("PROBLEM_WORKERS", "5"))
    stress_seconds: float = field(default_factory=lambda: _num("STRESS_SECONDS", "60"))
    analysis_rounds: int = field(default_factory=lambda: _int("ANALYSIS_ROUNDS", "5"))
    # Comma-separated round kinds for this run (e.g. "exhaustive,deep"); empty = the default cycle.
    focus_order: str = field(default_factory=lambda: _env("FOCUS_ORDER", ""))
    repair_attempts: int = field(default_factory=lambda: _int("REPAIR_ATTEMPTS", "3"))

    # --- paths ---
    build_dir: Path = field(default_factory=lambda: Path(_env("BUILD_DIR", str(ROOT / "build"))))
    runs_dir: Path = field(default_factory=lambda: Path(_env("RUNS_DIR", str(ROOT / "runs"))))
    out_dir: Path = field(default_factory=lambda: Path(_env("OUT_DIR", str(ROOT / "out"))))


SETTINGS = Settings()
