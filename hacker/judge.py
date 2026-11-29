"""Local judge: validates a candidate test and decides whether it breaks a wrong solution."""
from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from . import scripts
from .config import SETTINGS
from .problem import Problem, Solution
from .runner import COMPILE_NOTES, IS_ARM_MAC, IS_MAC, CompileError, RunResult, executable, run_cmd

# Prefix of a validation result meaning "the validator itself failed" (time limit, crash): the test is
# unverifiable, which is different from "invalid", and must never be reported to the model as its mistake.
VALIDATOR_FAILED = "VALIDATOR_FAILED:"
# pair ("9-3") -> (time limit, TL threshold) in seconds, as the contest server reports them (submit.refresh_limits)
OFFICIAL_LIMITS: dict[str, tuple[float, float]] = {}
# pair -> the largest input file the server accepts, bytes (submit.refresh_limits)
OFFICIAL_INPUT_BYTES: dict[str, int] = {}
# Prefix of a validation result for an input larger than the server accepts: invalid whatever the validator says.
INPUT_TOO_LARGE = "INPUT_TOO_LARGE:"


def max_input_bytes(pair: str | None = None) -> int:
    """The largest test the testing system accepts: MAX_TEST_BYTES, or the server's limit for the pair if smaller."""
    official = OFFICIAL_INPUT_BYTES.get(pair) if pair else None
    return min(SETTINGS.max_test_bytes, official) if official else SETTINGS.max_test_bytes


def size_error(test: str, limit: int | None = None) -> str | None:
    """An input above the limit cannot even be uploaded (UPLOAD_TOO_LARGE): invalid whatever the validator says."""
    cap = SETTINGS.max_test_bytes if limit is None else min(limit, SETTINGS.max_test_bytes)
    n = len(test.encode())
    if n > cap:
        return (f"{INPUT_TOO_LARGE} the input is {n} bytes, but the testing system accepts at most {cap} bytes "
                f"per test: make it smaller (fewer or shorter numbers)")
    return None


def validator_failed(err: str | None) -> bool:
    return bool(err) and err.startswith(VALIDATOR_FAILED)  # type: ignore[union-attr]


class _RWLock:
    """Many concurrent ordinary runs, or one exclusive run (used to re-measure TLE without noise)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False

    def shared(self):
        lock = self

        class _Ctx:
            def __enter__(self):
                with lock._cond:
                    while lock._writer:
                        lock._cond.wait()
                    lock._readers += 1

            def __exit__(self, *exc):
                with lock._cond:
                    lock._readers -= 1
                    lock._cond.notify_all()
        return _Ctx()

    def exclusive(self):
        lock = self

        class _Ctx:
            def __enter__(self):
                with lock._cond:
                    while lock._writer:
                        lock._cond.wait()
                    lock._writer = True
                    while lock._readers:
                        lock._cond.wait()

            def __exit__(self, *exc):
                with lock._cond:
                    lock._writer = False
                    lock._cond.notify_all()
        return _Ctx()


CPU_SLOTS = threading.BoundedSemaphore(SETTINGS.workers)
TIMING_LOCK = _RWLock()

# ------------------------------------------------------------------------------------ output comparison

_CASE_FREE = {"yes", "no"}  # checkers conventionally accept YES/NO in any case


def _is_float_literal(tok: str) -> bool:
    if not any(c in tok for c in ".eE"):
        return False
    try:
        return math.isfinite(float(tok))
    except ValueError:
        return False


def tokens_equal(a: str, b: str, allow_float: bool | None = None) -> bool:
    """Token-wise comparison. Numeric tolerance (1e-6, absolute or relative) only for real-valued outputs:
    allow_float=True/False decides for the whole problem; None = only where the expected token is a float."""
    ta, tb = a.split(), b.split()
    if len(ta) != len(tb):
        return False
    for x, y in zip(ta, tb):
        if x == y:
            continue
        if x.lower() == y.lower() and x.lower() in _CASE_FREE:
            continue
        use_float = allow_float if allow_float is not None else _is_float_literal(x)
        if not use_float:
            return False
        try:
            fx, fy = float(x), float(y)
        except ValueError:
            return False
        if not (math.isfinite(fx) and math.isfinite(fy)) or not abs(fx - fy) <= 1e-6 * max(1.0, abs(fx)):
            return False
    return True


# ------------------------------------------------------------------------------------ solution traits

_RANDOM_RE = re.compile(r"\b(s?rand\s*\(|random_device|mt19937|default_random_engine|minstd_rand|random_shuffle|"
                        r"uniform_int_distribution|shuffle\s*\(|__rdtsc|getpid|import\s+random|from\s+random\s+import|"
                        r"random\.)")
_TIME_SEED_RE = re.compile(r"(\btime\s*\(|chrono::|\bclock\s*\(|time\.time\s*\(|time\.perf_counter|time_ns|"
                           r"__rdtsc|getpid)")
_LONG_DOUBLE_RE = re.compile(r"\blong\s+double\b|\b(sqrt|pow|cbrt|exp|log|log2|log10|atan2|hypot|fabs|floor|ceil|"
                             r"round|sin|cos|tan|atan|acos|asin|fmod)l\s*\(|__float80")
_LD_ALIAS_RE = re.compile(r"\btypedef\s+long\s+double\s+(\w+)\s*;|\busing\s+(\w+)\s*=\s*long\s+double\s*;|"
                          r"#\s*define\s+(\w+)\s+long\s+double\b")
# A seed that differs between runs (then confirm() re-runs in different seconds); any other seed is fixed.
_ENTROPY_RE = re.compile(r"\b(?:time|clock|chrono|getpid|random_device|__rdtsc|new)\b|&\s*\w")
# The solution defines its own rand (function, macro or callable object): not libc's.
_OWN_RAND_RE = re.compile(r"\brand\s*\(\s*(?:void\s*)?\)\s*(?:const\s*)?(?:noexcept\s*)?\{|#\s*define\s+rand\b|"
                          r"\brand\s*=(?!=)")


def _call_args(src: str, name: str):
    """Argument text of each free-function call `name(...)` (not a member call, not a longer identifier)."""
    for m in re.finditer(rf"(?<![\w.>:]){name}\s*\(", src):
        depth, i = 1, m.end()
        while i < len(src) and depth:
            depth += {"(": 1, ")": -1}.get(src[i], 0)
            i += 1
        yield src[m.end():i - 1]


def _top_level_commas(args: str) -> int:
    depth = n = 0
    for c in args:
        depth += (c in "([{") - (c in ")]}")
        n += c == "," and depth == 0
    return n


def _seed_has_entropy(src: str, arg: str) -> bool:
    if _ENTROPY_RE.search(arg):
        return True
    for name in re.findall(r"[A-Za-z_]\w*", arg):  # srand(seed) with `seed = time(0)` set elsewhere
        for m in re.finditer(rf"\b{re.escape(name)}\s*(?:=(?!=)|\(|\{{)([^;]*)", src):
            if _ENTROPY_RE.search(m.group(1)):
                return True
    return False


def _libc_rand(src: str) -> bool:
    """C rand() (directly or via 2-argument random_shuffle) without a seed or with a fixed one: deterministic,
    but macOS and glibc produce different sequences."""
    if _OWN_RAND_RE.search(src):
        return False
    uses = any(not a.strip() or a.strip() == "void" for a in _call_args(src, r"(?:std::|::)?rand")) or \
        any(_top_level_commas(a) == 1 for a in _call_args(src, r"(?:std::)?random_shuffle"))
    return uses and not any(_seed_has_entropy(src, a) for a in _call_args(src, r"(?:std::|::)?srand"))


def _uses_long_double(src: str) -> bool:
    """long double in actual use: an alias (typedef/using/#define) that nothing uses does not count."""
    aliases = [a for m in _LD_ALIAS_RE.finditer(src) for a in m.groups() if a]
    body = _LD_ALIAS_RE.sub(" ", src)
    return bool(_LONG_DOUBLE_RE.search(body)) or any(re.search(rf"\b{re.escape(a)}\b", body) for a in aliases)


@dataclass
class Traits:
    randomized: bool        # output may differ between runs: more confirmations
    time_seeded: bool       # seed derived from the clock: confirmations must start in different seconds
    libc_rand: bool         # C rand() with no or a fixed seed: deterministic, but macOS and glibc sequences differ
    long_double: bool       # long double is 64-bit on Apple Silicon, 80-bit on x86-64


def solution_traits(sol: Solution) -> Traits:
    src = sol.source
    if sol.lang == "cpp":  # ignore comments
        src = re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.S)
    else:
        src = re.sub(r"#[^\n]*", "", src)
    rnd = bool(_RANDOM_RE.search(src))
    return Traits(
        randomized=rnd,
        time_seeded=rnd and bool(_TIME_SEED_RE.search(src)),
        libc_rand=sol.lang == "cpp" and _libc_rand(src),
        long_double=sol.lang == "cpp" and _uses_long_double(src),
    )


def _next_second() -> None:
    s = int(time.time())
    while int(time.time()) == s:
        time.sleep(0.02)


# ------------------------------------------------------------------------------------ outcomes

@dataclass
class Outcome:
    status: str          # BROKEN | PASSED | INVALID | UNVERIFIABLE | CORRECT_FAILED
    verdict: str = ""    # WA | RE | TLE | MLE | OLE (when BROKEN)
    detail: str = ""
    cpu: float = 0.0
    confirmed: int = 0   # how many of the confirmation re-runs also failed
    runs: int = 0
    got: str = ""        # the wrong solution's output (WA only, truncated)
    disputed: str = ""   # set when the model judged the "wrong" output acceptable
    rss: float = 0.0     # peak memory of the wrong solution, MiB (0 = not measured)
    ub: str = ""         # only a probe build fails (Judge.ub_probe): undefined behaviour, a bet on the judge

    @property
    def broken(self) -> bool:
        return self.status == "BROKEN"


def _out_of_memory(stderr: str) -> bool:
    return "MemoryError" in stderr or "bad_alloc" in stderr


def _short(s: str, n: int = 300) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n] + f"... [{len(s)} chars]"


class Judge:
    def __init__(self, problem: Problem):
        self.p = problem
        self.correct_cmd = executable(problem.correct)
        self.wrong_cmds: dict[str, list[str]] = {}
        self.compile_errors: dict[str, str] = {}
        for w in problem.wrongs:
            try:
                self.wrong_cmds[w.name] = executable(w)
            except CompileError as exc:
                self.compile_errors[w.name] = str(exc)
        self.compile_notes = {s.name: COMPILE_NOTES[s.name] for s in [problem.correct, *problem.wrongs]
                              if s.name in COMPILE_NOTES}
        self._probe_cmds: dict[tuple[str, str], list[str] | None] = {}
        self._probe_lock = threading.Lock()
        self.validator: Path | None = None
        self.checker: Path | None = None
        # False for multi-answer problems without a working checker: then only RE/TLE/MLE/OLE count.
        self.wa_trusted = True
        # False when it is unknown whether the answer is unique and no checker exists: WA is kept, not submitted.
        self.wa_certain = True
        self.float_output: bool | None = None  # see detect_output_kind()
        self.checker_inconsistent = 0
        self.validator_failures = 0
        self._traits = {s.name: solution_traits(s) for s in [problem.correct, *problem.wrongs]}
        self._expected: dict[str, RunResult] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------- limits
    @property
    def wrong_limit(self) -> float:
        """Local default: time_limit * TLE_FACTOR (used when the server does not report a threshold)."""
        return self.p.time_limit * SETTINGS.tle_factor

    def _probe_cmd(self, wrong: Solution, variant: str) -> list[str] | None:
        key = (wrong.name, variant)
        with self._probe_lock:
            if key in self._probe_cmds:
                return self._probe_cmds[key]
        try:
            cmd: list[str] | None = executable(wrong, variant)
        except (CompileError, OSError, ValueError):
            cmd = None  # e.g. the checked build does not compile: no probe for this solution
        with self._probe_lock:
            self._probe_cmds[key] = cmd
        return cmd

    def ub_probe(self, wrong: Solution, test: str) -> str:
        """The normal build of `wrong` passed `test`. Does a build with libstdc++ bounds checks abort, or (macOS) one
        with the default 8 MiB stack crash? Such undefined behaviour is harmless here, but on the Linux judge reading
        past a vector returns malloc's bookkeeping instead of zeros, and its stack may be smaller: a bet worth an
        upload. Returns why ('' = nothing found or probing off)."""
        if not SETTINGS.ub_probe or wrong.lang != "cpp" or wrong.name not in self.wrong_cmds:
            return ""
        for variant in ("checked", "stack8m"):
            if variant == "stack8m" and not IS_MAC:
                continue  # elsewhere the stack is what the run limits make it
            cmd = self._probe_cmd(wrong, variant)
            if cmd is None:
                continue
            with TIMING_LOCK.shared(), CPU_SLOTS:
                res = run_cmd(cmd, test, cpu_limit=self.tle_limit(wrong.name), memory_mb=self.p.memory_mb,
                              stack_mb=8 if variant == "stack8m" else None)
            if res.verdict != "RE":
                continue
            if variant == "checked":
                line = next((x.strip() for x in res.stderr.splitlines() if "ssert" in x), "")
                if not line:
                    continue  # crashed for another reason
                return f"out-of-bounds access found by a bounds-checked build: {line[-200:]}"
            return "crashes with an 8 MiB stack (deep recursion): fails on the judge if its stack is that small"
        return ""

    def tle_limit(self, wrong_name: str) -> float:
        """CPU seconds above which a wrong solution counts as TLE: the official threshold of the pair when
        the server reports one (the jury may change it during the contest), else the local default."""
        official = OFFICIAL_LIMITS.get(wrong_name)
        return official[1] if official else self.wrong_limit

    @property
    def correct_limit(self) -> float:
        return max(self.p.time_limit * SETTINGS.tle_factor * 2, 5.0)

    @property
    def correct_memory(self) -> int:
        return self.p.memory_mb * 3  # the reference is trusted: this is only a runaway guard

    def traits(self, sol: Solution) -> Traits:
        return self._traits[sol.name]

    def platform_risk(self, wrong: Solution, verdict: str) -> str:
        """Why a local verdict may not reproduce on an x86-64 Linux judge ('' = no known reason)."""
        t = self.traits(wrong)
        if IS_MAC and t.libc_rand:
            return "C rand() with a fixed or missing seed: macOS and glibc produce different sequences"
        if IS_ARM_MAC and verdict == "WA" and (t.long_double or self.traits(self.p.correct).long_double):
            return "long double is 64-bit on Apple Silicon but 80-bit on x86-64: confirm on x86-64 Linux"
        return ""

    def detect_output_kind(self) -> None:
        """Real-valued outputs get a numeric tolerance; integer/string outputs are compared exactly."""
        outs = [o for _, o in self.p.samples]
        outs += [r.stdout for r in (self.expected(i) for i, _ in self.p.samples) if r.ok]
        if outs:
            self.float_output = any(_is_float_literal(tok) for o in outs for tok in o.split())

    # ---------------------------------------------------------- primitives
    def _run(self, cmd: list[str], inp: str, limit: float, memory_mb: int) -> RunResult:
        with TIMING_LOCK.shared(), CPU_SLOTS:
            return run_cmd(cmd, inp, cpu_limit=limit, memory_mb=memory_mb)

    def input_limit(self) -> int | None:
        """The largest input (bytes) the server accepts for every wrong solution of this problem, if known."""
        known = [OFFICIAL_INPUT_BYTES[w.name] for w in self.p.wrongs if w.name in OFFICIAL_INPUT_BYTES]
        return min(known) if known else None

    def max_input(self) -> int:
        """The largest input this problem's tests may have: MAX_TEST_BYTES or the server's limit if smaller."""
        official = self.input_limit()
        return min(SETTINGS.max_test_bytes, official) if official else SETTINGS.max_test_bytes

    def validate(self, tests: list[str]) -> list[str | None]:
        """Per test: None = valid, an error message = invalid, VALIDATOR_FAILED... = unverifiable.
        An input larger than the testing system accepts is invalid even if the model's validator accepts it."""
        limit = self.max_input()
        too_big = [size_error(t, limit) for t in tests]
        if not any(too_big):
            return self._validate_model(tests)
        verdicts = iter(self._validate_model([t for t, e in zip(tests, too_big) if not e]))
        return [e if e else next(verdicts) for e in too_big]

    def _validate_model(self, tests: list[str]) -> list[str | None]:
        if not tests:
            return []
        if self.validator is None:
            return [None] * len(tests)
        try:
            items = scripts.call(self.validator, "validate", {"tests": tests},
                                 budget=max(60.0, 3 * SETTINGS.helper_job_seconds))
        except scripts.ScriptError as exc:
            msg = str(exc)
            if len(tests) > 1 and "timed out" not in msg and "import failed" not in msg:
                mid = len(tests) // 2  # isolate the input that kills the interpreter
                return self._validate_model(tests[:mid]) + self._validate_model(tests[mid:])
            with self._lock:
                self.validator_failures += len(tests)
            return [f"{VALIDATOR_FAILED} {msg}"] * len(tests)
        out: list[str | None] = []
        for it in items:
            if it.error is None:
                out.append(None)
            elif it.infra:
                with self._lock:
                    self.validator_failures += 1
                out.append(f"{VALIDATOR_FAILED} {it.error}")
            else:
                out.append(it.error)
        return out

    def expected(self, inp: str) -> RunResult:
        key = hashlib.sha1(inp.encode()).hexdigest()
        with self._lock:
            hit = self._expected.get(key)
        if hit is not None:
            return hit
        res = self._run(self.correct_cmd, inp, self.correct_limit, self.correct_memory)
        if res.verdict != "WALL":  # an overloaded machine is not a property of the test: retry next time
            with self._lock:
                self._expected[key] = res
        return res

    def same_answers(self, inp: str, expected: str, gots: list[str]) -> list[bool]:
        """Is each output accepted? One checker process for all outputs that differ from the reference."""
        res = [tokens_equal(expected, g, self.float_output) for g in gots]
        todo = [k for k, ok in enumerate(res) if not ok]
        if not todo or self.checker is None:
            return res
        # Case 0 is a sanity check: a checker that rejects the reference's own answer is meaningless here.
        cases = [{"inp": inp, "expected": expected, "got": expected}]
        cases += [{"inp": inp, "expected": expected, "got": gots[k]} for k in todo]
        try:
            with CPU_SLOTS:
                items = scripts.call(self.checker, "check", {"cases": cases},
                                     budget=30.0 + 2 * SETTINGS.helper_job_seconds)
        except scripts.ScriptError:
            return [True] * len(gots)  # an unverifiable output is not a wrong answer
        if items[0].error is not None or items[0].value is not True:
            with self._lock:
                self.checker_inconsistent += 1
            return [True] * len(gots)
        for k, it in zip(todo, items[1:]):
            res[k] = it.error is not None or bool(it.value)  # a crashing checker counts as "accepted"
        return res

    def same_answer(self, inp: str, expected: str, got: str) -> bool:
        return self.same_answers(inp, expected, [got])[0]

    # -------------------------------------------------------------- verdict
    def _run_wrong(self, wrong: Solution, inp: str) -> RunResult:
        limit = self.tle_limit(wrong.name)
        res = self._run(self.wrong_cmds[wrong.name], inp, limit, self.p.memory_mb)
        if res.verdict == "WALL":  # killed by the wall clock below the CPU limit: measure again alone
            with TIMING_LOCK.exclusive():
                res = run_cmd(self.wrong_cmds[wrong.name], inp, cpu_limit=limit, memory_mb=self.p.memory_mb)
        return res

    def _crash_outcome(self, res: RunResult, limit: float) -> Outcome | None:
        """Outcome for a run that did not finish normally; None when its output must be compared."""
        if res.verdict in ("RE", "MLE", "OLE"):
            # MemoryError / bad_alloc: the address-space limit stopped an allocation before RSS reached the limit
            verdict = "MLE" if res.verdict == "RE" and _out_of_memory(res.stderr) else res.verdict
            return Outcome("BROKEN", verdict, f"exit={res.exit_code} rss={res.max_rss_mb:.0f}MB "
                                                  f"{_short(res.stderr, 200)}", res.cpu)
        if res.verdict == "TLE":
            return Outcome("BROKEN", "TLE", f"cpu={res.cpu:.2f}s > {limit:.2f}s", res.cpu)
        if res.verdict == "WALL":
            return Outcome("PASSED", "", "inconclusive: wall-clock limit hit below the CPU limit (overload)",
                           res.cpu)
        return None

    def _compare_outcome(self, res: RunResult, ok: bool, exp: RunResult) -> Outcome:
        if ok:
            return Outcome("PASSED", "", f"output: {_short(res.stdout, 120)}", res.cpu)
        if not self.wa_trusted:
            return Outcome("PASSED", "", "outputs differ (unverifiable: several answers possible, no checker)",
                           res.cpu)
        return Outcome("BROKEN", "WA", f"expected: {_short(exp.stdout)}\ngot: {_short(res.stdout)}", res.cpu,
                       got=res.stdout[:20000])

    def judge_many(self, wrongs: list[Solution], inp: str, exp: RunResult) -> list[Outcome]:
        """Run every wrong solution on `inp` and judge all outputs with a single checker call."""
        runs = [self._run_wrong(w, inp) for w in wrongs]
        outcomes: list[Outcome | None] = [self._crash_outcome(r, self.tle_limit(w.name)) for w, r in zip(wrongs, runs)]
        compare = [k for k, o in enumerate(outcomes) if o is None]
        if compare:
            same = self.same_answers(inp, exp.stdout, [runs[k].stdout for k in compare])
            for k, ok in zip(compare, same):
                outcomes[k] = self._compare_outcome(runs[k], ok, exp)
        for o, r in zip(outcomes, runs):
            o.rss = r.max_rss_mb  # type: ignore[union-attr]
        return outcomes  # type: ignore[return-value]

    def _judge_once(self, wrong: Solution, inp: str, exp: RunResult) -> Outcome:
        return self.judge_many([wrong], inp, exp)[0]

    def evaluate(self, wrong: Solution, inp: str, already_valid: bool = False) -> Outcome:
        if not already_valid:
            err = self.validate([inp])[0]
            if err:
                status = "UNVERIFIABLE" if validator_failed(err) else "INVALID"
                return Outcome(status, detail=_short(err, 600))
        exp = self.expected(inp)
        if not exp.ok:
            return Outcome("CORRECT_FAILED", detail=f"reference got {exp.verdict} (cpu={exp.cpu:.2f}s)")
        return self._judge_once(wrong, inp, exp)

    def confirm(self, wrong: Solution, inp: str, first: Outcome) -> Outcome:
        """Re-run to filter out flaky failures (randomized solutions, CPU noise for TLE)."""
        exp = self.expected(inp)
        traits = self.traits(wrong)
        runs = SETTINGS.confirm_runs + (2 if traits.randomized else 0)
        fails, verdicts = 0, []
        for k in range(runs):
            if traits.time_seeded:
                _next_second()  # outside every lock: a clock-seeded solution needs a different seed each run
            if first.verdict == "TLE":
                with TIMING_LOCK.exclusive():
                    res = run_cmd(self.wrong_cmds[wrong.name], inp, cpu_limit=self.tle_limit(wrong.name),
                                  memory_mb=self.p.memory_mb)
                o = self._crash_outcome(res, self.tle_limit(wrong.name))
                if o is None:
                    o = self._compare_outcome(res, self.same_answer(inp, exp.stdout, res.stdout), exp)
                if k == 0 and o.broken and o.verdict != "TLE":
                    # Alone on the machine it finishes, but fails differently: confirm that verdict instead.
                    return self.confirm(wrong, inp, Outcome("BROKEN", o.verdict, o.detail, o.cpu, got=o.got))
            else:
                o = self._judge_once(wrong, inp, exp)
            fails += o.broken
            verdicts.append(o.verdict or "OK")
            if first.verdict == "TLE" and not o.broken:
                break  # a TLE that passes once when measured alone can never be solid; free the machine
        first.confirmed, first.runs = fails, runs
        if fails < runs:
            first.detail += f"\nnot reproducible: confirmations {verdicts}"
        return first
