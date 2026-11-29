"""Search strategies. Qwen writes helper code (validator, checker, generators, targeted tests);
this module verifies that code and runs it. Nothing here is specific to a particular problem."""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Callable

from . import prompts
from .config import SETTINGS
from .judge import (INPUT_TOO_LARGE, TIMING_LOCK, Judge, Outcome, max_input_bytes, tokens_equal,
                    validator_failed)
from .runner import RunResult, coverage_build, run_cmd, uncovered_lines
from .llm import LLM, LLMError, extract_json, extract_python, json_bool
from .problem import Problem, Solution
from .scripts import ScriptError, call, write_module

STOP = threading.Event()  # set on Ctrl+C: every loop stops at its next check
# Pairs the official `progress` reports as HACKED (by this system or by a teammate): nothing left to do there.
OFFICIAL_HACKED: set[str] = set()
# `--not-hacked`: pairs the team keeps attacking although the server reports them HACKED (e.g. a hack that may
# be annulled); they are attacked and their finds are uploaded like any open pair.
IGNORE_OFFICIAL: set[str] = set()
# Our submitted tests the official judge did NOT accept (pair -> sha1 of the test): such a pair is open again.
OFFICIAL_REJECTED: dict[str, set[str]] = {}


class HelperInfraError(Exception):
    """The validator (not the code being checked) failed: never blame the model's other code for it."""


class SoftError(str):
    """A probe question for the model, not a defect: code that only got this far is kept as a fallback."""


MAX_ADJUDICATIONS = 3  # LLM adjudication calls per wrong solution and run


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def atomic_write(path: Path, data: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)


@dataclass
class Found:
    problem: str
    wrong: str
    verdict: str
    strategy: str
    detail: str
    confirmed: int
    runs: int
    validated: bool
    size: int
    found_at: float
    sha: str = ""             # sha1 of the test file (lets readers detect a file being rewritten)
    platform_risk: str = ""   # why the local verdict may not reproduce on an x86-64 Linux judge
    disputed: str = ""        # the model judged the "wrong" output acceptable: the checker may be too strict
    uncertain: str = ""       # WA although it is unknown whether the answer is unique (no checker)
    ub: bool = False          # only a probe build failed (undefined behaviour): uploaded, but the search goes on

    @classmethod
    def from_dict(cls, data: dict) -> "Found":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    @property
    def reproducible(self) -> bool:
        return self.runs > 0 and self.confirmed == self.runs

    @property
    def clean(self) -> bool:
        return not (self.platform_risk or self.disputed or self.uncertain)

    @property
    def solid(self) -> bool:
        """Safe to submit automatically."""
        return self.validated and self.reproducible and self.clean

    def rank(self) -> tuple:
        # Smaller tests win only between validated candidates; otherwise the earlier record is kept.
        return (self.validated, self.clean, self.confirmed / max(1, self.runs), -self.size if self.validated else 0)

    def better_than(self, other: "Found | None") -> bool:
        return other is None or self.rank() > other.rank()

    def flag(self) -> str:
        """Short marker for tables: '' solid, '>' too large to upload, '?' not reproducible/unvalidated,
        '~' platform, '!' disputed, 'u' uniqueness unknown."""
        if self.size > max_input_bytes(self.wrong):
            return ">"  # never uploaded; the pipeline keeps looking for a smaller test
        if self.solid:
            return ""
        if not self.reproducible or not self.validated:
            return "?"
        return "~" if self.platform_risk else "!" if self.disputed else "u"


def problem_fingerprint(p: Problem) -> str:
    """Identifies the problem behind out/<pid>/: the author's solution (an edited statement, e.g. a new time
    limit, keeps what was found; a different problem under the same id never has the same author's solution)."""
    return hashlib.sha1(p.correct.source.encode()).hexdigest()


def out_belongs(out_dir: Path, p: Problem) -> bool:
    """False when out/<pid>/ was made for a different problem with the same id (say, the online stage's problem 1
    and the final's problem 1): its tests, validator and history must not be used. Unmarked dirs are adopted."""
    try:
        data = json.loads((out_dir / p.id / "problem.json").read_text(encoding="utf-8"))
        return data.get("fingerprint") == problem_fingerprint(p)
    except (OSError, ValueError, AttributeError):
        return True


def claim_out(out_dir: Path, p: Problem, log=print) -> None:
    """Move a foreign out/<pid>/ to out/_other/ and mark out/<pid>/ with this problem's fingerprint."""
    d = out_dir / p.id
    if d.exists() and not out_belongs(out_dir, p):
        stale = out_dir / "_other" / f"{p.id}-{time.strftime('%Y%m%d-%H%M%S')}"
        stale.parent.mkdir(parents=True, exist_ok=True)
        d.rename(stale)
        log(f"[{p.id}] {d} was made for a different problem with this id (another author's solution): "
            f"moved to {stale}, starting from scratch")
    atomic_write(d / "problem.json", json.dumps({"id": p.id, "title": p.title, "fingerprint": problem_fingerprint(p)},
                                                ensure_ascii=False))


def load_found(out_dir: Path, pid: str) -> dict[str, Found]:
    found = {}
    for meta in (out_dir / pid).glob("*.json"):
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "wrong" in data:
                found[meta.stem] = Found.from_dict(data)
        except (OSError, TypeError, ValueError):
            pass
    return found


# A valid test that did not break a wrong solution is kept as a speculative TLE candidate (`submit --slowest`) when
# the wrong solution needs at least SLOW_MIN_SHARE of the time limit on it and the reference at most SLOW_REF_SHARE.
SLOW_MIN_SHARE = 0.5
SLOW_REF_SHARE = 0.5
# Times measured during parallel stress are inflated (other runs, efficiency cores): a candidate that looks slower
# is re-measured alone on the machine (min of SLOW_ALONE_RUNS) and only that time is compared and stored.
SLOW_ALONE_RUNS = 2
SLOW_MAX_MEASURES = 12  # per wrong solution and run


SHOW_CODE_CHARS = 20000  # a rejected answer up to this size is shown back with its error


def _parses(code: str) -> bool:
    try:
        compile(code, "<answer>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def _why(err: str) -> str:
    """A short category of a rejection for the console (no test contents)."""
    # "invalid input" first: the validator's own traceback (AssertionError) is quoted in that message
    for key, label in (("cut off", "answer cut off"), ("testing system accepts at most", "test too large"),
                       ("invalid input", "invalid inputs"), ("timed out", "too slow"), ("time limit", "too slow"),
                       ("Traceback", "python error"), ("Error", "python error"), ("already tried", "old tests"),
                       ("no ```python", "no code block"), ("returned no", "no tests")):
        if key in err:
            return label
    return "failed the checks"


def slow_path(out_dir: Path, pair: str) -> Path:
    """out/<pid>/slow/<pair>.in: the slowest valid test that did not break the pair, named for upload."""
    return out_dir / pair.rsplit("-", 1)[0] / "slow" / f"{pair}.in"


def load_slow(out_dir: Path, pair: str) -> dict | None:
    try:
        data = json.loads(slow_path(out_dir, pair).with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_rejected(out_dir: Path, pid: str) -> dict[str, set[str]]:
    """sha1 of the tests the official judge did not accept (archived by `reject`), per wrong solution."""
    rejected: dict[str, set[str]] = {}
    for meta in (out_dir / pid / "rejected").glob("*.json"):
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
            sha = data.get("sha") or sha1(meta.with_suffix(".txt").read_text(encoding="utf-8"))
            rejected.setdefault(str(data["wrong"]), set()).add(sha)
        except (OSError, TypeError, ValueError, KeyError, AttributeError):
            pass
    return rejected


def archive_pair(out_dir: Path, pair: str, note: str, official: object = None) -> list[str]:
    """Move the stored test of `pair` to out/<pid>/rejected/ (never used again for this pair) and tell the
    targeted rounds about it; `official` (the judge's verdict) is kept in the archived meta. Returns the archived
    file names."""
    pid = pair.rsplit("-", 1)[0]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    moved, head = [], ""
    for ext in (".txt", ".json"):
        src = out_dir / pid / f"{pair}{ext}"
        if src.exists():
            if ext == ".txt":
                head = _head(src.read_text(encoding="utf-8", errors="replace"), 100)
            dst = out_dir / pid / "rejected" / f"{pair}-{stamp}{ext}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
            moved.append(dst.name)
            if ext == ".json" and official is not None:
                try:
                    meta = json.loads(dst.read_text(encoding="utf-8"))
                    meta["official"] = official
                    atomic_write(dst, json.dumps(meta, ensure_ascii=False, indent=1))
                except (OSError, ValueError, TypeError):
                    pass
    if head:
        hist = out_dir / pid / "history" / f"{pair}.json"
        why = ("the official validator says the input is INVALID (it breaks the input constraints)"
               if is_invalid_verdict(official) else note)
        try:
            data = (json.loads(hist.read_text(encoding="utf-8")) if hist.exists()
                    else {"round": 0, "history": [], "tried": []})
            data["history"].append(f"- test `{head}` broke it locally but the official judge did NOT accept it "
                                   f"({why}): find a different test")
            atomic_write(hist, json.dumps(data, ensure_ascii=False, indent=1))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return moved


def is_invalid_verdict(verdict: object) -> bool:
    """The official judge's validator rejected the input (e.g. INVALID_TEST, alone or in a list)."""
    return bool(verdict) and "INVALID" in json.dumps(verdict, ensure_ascii=False).upper()


def official_tests(pdir: Path) -> tuple[list[str], list[str]]:
    """Our tests of this problem with a known official verdict (submission status DONE), current and archived:
    (counted HACKED -> valid inputs, INVALID_TEST -> invalid inputs). Ground truth for the validator."""
    from .submit import load_state, official_verdict
    try:
        state = load_state()
    except Exception:  # noqa: BLE001 - only a hint
        return [], []
    valid: list[str] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for meta_path in sorted(pdir.glob("*.json")) + sorted((pdir / "rejected").glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict) or "wrong" not in meta or not meta.get("sha") or meta["sha"] in seen:
                continue  # problem.json, or the same test again
            verdict = meta.get("official")  # archived by the progress check with the status verdict
            if verdict is None:
                verdict = official_verdict(str(meta["wrong"]), str(meta["sha"]), state)
            if verdict == "HACKED" or is_invalid_verdict(verdict):
                text = meta_path.with_suffix(".txt").read_text(encoding="utf-8", errors="replace")
                seen.add(meta["sha"])
                (valid if verdict == "HACKED" else invalid).append(text)
        except (OSError, ValueError, AttributeError, TypeError):
            continue
    return valid, invalid


def official_invalid_tests(pdir: Path) -> list[str]:
    return official_tests(pdir)[1]


def official_wa_mismatch(pdir: Path) -> bool:
    """A local WA of this problem was not accepted by the official judge: exact comparison is not reliable here."""
    for meta in (pdir / "rejected").glob("*.json"):
        try:
            if json.loads(meta.read_text(encoding="utf-8")).get("verdict") == "WA":
                return True
        except (OSError, ValueError, AttributeError):
            pass
    return False


class Context:
    def __init__(self, problem: Problem, judge: Judge, llm: LLM, work: Path, out: Path,
                 force: bool = False, fresh_assets: bool = False):
        self.p, self.judge, self.llm, self.work, self.out = problem, judge, llm, work, out
        self.found: dict[str, Found] = {}   # best known record per wrong solution (disk + this run)
        self.redo = force                   # re-attack pairs broken in earlier runs
        self.fresh_assets = fresh_assets    # ignore cached validator/checker/generators and saved history
        self.started = time.time()
        self.refound: set[str] = set()
        self.validator_evidence: tuple[str, str] | None = None
        self.validator_repaired = False
        self.validator_disputed = False
        self.validator_tightened = False
        self._baselines: dict[str, tuple[float, float]] = {}  # wrong -> (its cpu, reference cpu) on the smallest sample
        self._mem_base: dict[str, float] = {}  # wrong -> its peak memory (MiB) on the smallest sample
        self._mem_peak: dict[str, tuple[float, float]] = {}  # wrong -> (most MiB above the reference, its highest
        # peak MiB among the tests where it used MLE_SUSPECT_RATIO times the reference's memory)
        # Set by the orchestrator once this run has tried (and possibly failed) to get a validator / checker.
        self.validator_settled = False
        self.checker_settled = False
        self._adjudged: dict[str, bool | None] = {}
        self._asked: dict[str, int] = {}    # adjudication calls per wrong solution
        self.disputes = 0                   # acceptable=true verdicts of the model in this run
        self.wa_doubt = ""                  # why WA verdicts are not certain (set with judge.wa_certain=False)
        self.rejected = load_rejected(out, problem.id)  # tests the official judge did not accept: never again
        self._slow: dict[str, list[float]] = {}  # per wrong: [CPU as first seen, CPU alone] of the kept test
        self._slow_measures: dict[str, int] = {}
        self._slow_lock = threading.Lock()
        self._lock = threading.Lock()
        self._repair_lock = threading.Lock()
        # A sample of valid tests (reservoir) for coverage hints: many small ones and a few large ones
        self._corpus: dict[bool, list[str]] = {False: [], True: []}
        self._corpus_seen: dict[bool, int] = {False: 0, True: 0}
        self._corpus_lock = threading.Lock()
        self._coverage: dict[str, tuple[int, str]] = {}  # wrong -> (corpus size measured, hint)
        self._events = work / "events.jsonl"
        work.mkdir(parents=True, exist_ok=True)

    @property
    def pdir(self) -> Path:
        return self.out / self.p.id

    # ------------------------------------------------------------- bookkeeping
    def event(self, name: str, **data) -> None:
        line = json.dumps({"t": round(time.time(), 2), "problem": self.p.id, "event": name, **data},
                          ensure_ascii=False, default=str)
        with self._lock:
            with self._events.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def log(self, msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] [{self.p.id}] {msg}", flush=True)

    def _done(self, name: str) -> bool:  # caller holds self._lock
        redo = self.redo or name in IGNORE_OFFICIAL  # --not-hacked: look for a new test in this run
        if name in OFFICIAL_HACKED and not redo:
            return True
        f = self.found.get(name)
        if f is not None and f.sha in OFFICIAL_REJECTED.get(name, ()):
            return False  # the official judge did not accept this record's test: search on
        if f is not None and f.size > max_input_bytes(name):
            return False  # cannot be uploaded (UPLOAD_TOO_LARGE): look for a smaller test
        if f is None or not f.reproducible:
            return False
        if redo and f.found_at < self.started and name not in self.refound:
            return False
        if f.ub:
            return False  # a bet on undefined behaviour is uploaded, but a real counter-test is still wanted
        if f.solid or f.platform_risk:
            return True
        # Nothing better can come out of this run only once it has FAILED to get a validator (unvalidated
        # find) or a checker / uniqueness answer (uncertain WA) — never at startup. A disputed WA is searched further.
        if not f.validated:
            return self.validator_settled and self.judge.validator is None
        if f.uncertain:
            return self.checker_settled and not self.judge.wa_certain
        return False

    def done(self, name: str) -> bool:
        with self._lock:
            return self._done(name)

    def remaining(self) -> list[Solution]:
        with self._lock:
            return [w for w in self.p.wrongs if w.name in self.judge.wrong_cmds and not self._done(w.name)]

    def is_rejected(self, wrong: Solution, test: str) -> bool:
        """The official judge did not accept this very test for this pair (`reject` or the progress check)."""
        h = sha1(test)
        return h in self.rejected.get(wrong.name, ()) or h in OFFICIAL_REJECTED.get(wrong.name, ())

    def record(self, wrong: Solution, test: str, outcome: Outcome, strategy: str, trusted: bool = False) -> bool:
        uncertain = ((self.wa_doubt or "it is unknown whether the answer is unique and there is no checker")
                     if outcome.verdict == "WA" and not self.judge.wa_certain else "")
        cand = Found(
            problem=self.p.id, wrong=wrong.name, verdict=outcome.verdict, strategy=strategy,
            detail=outcome.detail[:2000], confirmed=outcome.confirmed, runs=outcome.runs,
            validated=trusted or self.judge.validator is not None, size=len(test), found_at=time.time(),
            sha=sha1(test), platform_risk=outcome.ub or self.judge.platform_risk(wrong, outcome.verdict),
            ub=bool(outcome.ub),
            disputed=outcome.disputed, uncertain=uncertain,
        )
        if self.is_rejected(wrong, test):
            self.event("rejected_test_refound", wrong=wrong.name, strategy=strategy)
            return False
        if cand.size > max_input_bytes(wrong.name):  # e.g. a sample, which skips validation
            self.event("test_too_large", wrong=wrong.name, size=cand.size)
            return False
        with self._lock:
            prev = self.found.get(wrong.name)
            if prev is not None and (prev.sha in OFFICIAL_REJECTED.get(wrong.name, ())
                                     or prev.size > max_input_bytes(wrong.name)):
                prev = None  # a rejected or too large record must not block a new candidate
            # --force: re-broken as reliably as the stored record (size does not matter here)
            if cand.reproducible and (prev is None or cand.rank()[:3] >= prev.rank()[:3]):
                self.refound.add(wrong.name)
            if not cand.better_than(prev):
                return False
            self.found[wrong.name] = cand
            atomic_write(self.pdir / f"{wrong.name}.txt", test)  # test first: readers check its sha
            atomic_write(self.pdir / f"{wrong.name}.json", json.dumps(asdict(cand), ensure_ascii=False, indent=1))
        self.event("found", wrong=wrong.name, strategy=strategy, verdict=cand.verdict,
                   confirmed=f"{cand.confirmed}/{cand.runs}", size=cand.size, validated=cand.validated,
                   platform_risk=cand.platform_risk, disputed=cand.disputed, uncertain=cand.uncertain)
        note = "" if cand.solid else f" [not auto-submitted: {cand.platform_risk or cand.disputed or cand.uncertain or ('unvalidated' if not cand.validated else 'not reproducible')}]"
        self.log(f"BROKE {wrong.name}: {cand.verdict} via {strategy} "
                 f"(confirmed {cand.confirmed}/{cand.runs}, {cand.size} bytes){note}")
        return True

    def try_break(self, wrong: Solution, test: str, strategy: str, already_valid: bool = False,
                  trusted: bool = False) -> Outcome:
        if self.is_rejected(wrong, test):
            return Outcome("PASSED", detail="the official judge did not accept this test for this pair")
        outcome = self.judge.evaluate(wrong, test, already_valid=already_valid)
        if outcome.status in ("PASSED", "BROKEN"):
            self.add_corpus(test)
        if outcome.broken:
            outcome = self.judge.confirm(wrong, test, outcome)
            if outcome.confirmed > 0:
                self.adjudicate(wrong, test, outcome)
                self.record(wrong, test, outcome, strategy, trusted=trusted)
        elif outcome.status == "PASSED":
            self.probe_ub(wrong, test, outcome, strategy, trusted=trusted)
        self.note_slow(wrong, test, outcome, strategy)
        self.note_memory(wrong, test, outcome)
        return outcome

    def note_memory(self, wrong: Solution, test: str, o: Outcome) -> None:
        """Remember how much more memory than the reference `wrong` has used on a valid test: the memory round
        is worth its tokens only for solutions whose memory visibly grows."""
        if o.status != "PASSED" or not o.rss:
            return
        ref = self.judge.expected(test)  # cached: it ran before the wrong solution
        excess = o.rss - ref.max_rss_mb
        heavy = o.rss if o.rss >= MLE_SUSPECT_RATIO * ref.max_rss_mb else 0.0  # a big input alone is no signal
        with self._lock:
            old = self._mem_peak.get(wrong.name, (0.0, 0.0))
            self._mem_peak[wrong.name] = (max(old[0], excess), max(old[1], heavy))

    def memory_suspect(self, wrong: Solution) -> bool:
        with self._lock:
            excess, peak = self._mem_peak.get(wrong.name, (0.0, 0.0))
        return excess >= MLE_SUSPECT_EXCESS_MB or peak >= MLE_SUSPECT_SHARE * self.p.memory_mb

    def add_corpus(self, test: str) -> None:
        """Keep a reservoir sample of valid tests (up to 300 small, 6 large ones) for coverage hints."""
        large = len(test) > 65536
        if large and len(test) > 5_000_000:
            return
        cap = 6 if large else 300
        with self._corpus_lock:
            self._corpus_seen[large] += 1
            pool = self._corpus[large]
            if len(pool) < cap:
                pool.append(test)
            else:
                j = random.randrange(self._corpus_seen[large])
                if j < cap:
                    pool[j] = test

    def coverage_hint(self, wrong: Solution) -> str:
        """A history line for the model: which lines of `wrong` never ran on our valid tests (gcov)."""
        if not SETTINGS.coverage_hints or wrong.lang != "cpp" or STOP.is_set():
            return ""
        with self._corpus_lock:
            tests = self._corpus[False] + self._corpus[True]
        if len(tests) < 10:
            return ""
        done = self._coverage.get(wrong.name)
        if done and len(tests) < done[0] * 1.3:
            return done[1]  # the sample has not grown much: same answer
        try:
            build = coverage_build(wrong)
            res = uncovered_lines(build, tests, self.judge.tle_limit(wrong.name), self.p.memory_mb) if build else None
        except Exception as exc:  # noqa: BLE001 - a hint only
            self.event("coverage_error", wrong=wrong.name, error=repr(exc)[:300])
            res = None
        if res is None:
            self._coverage[wrong.name] = (len(tests), "")
            return ""
        ran, total, never = res
        if never:
            shown = "\n".join(f"  line {n}: {code[:160]}" for n, code in never[:40])
            more = f"\n  ... and {len(never) - 40} more" if len(never) > 40 else ""
            hint = (f"\n- COVERAGE: we ran the wrong solution on {ran} of our valid tests (random, edge and earlier "
                    f"targeted ones). These {len(never)} of its {total} code lines NEVER executed, so no test has reached "
                    "them yet; a bug our tests miss is most likely in or behind them. Work out which input reaches "
                    f"each and write tests that do:\n{shown}{more}")
        else:
            hint = (f"\n- COVERAGE: all {total} code lines of the wrong solution already ran on {ran} of our tests: "
                    "the bug is in a condition or a value (overflow, an off-by-one bound, precision, an order of "
                    "operations, a special combination), not in an unreached branch.")
        self._coverage[wrong.name] = (len(tests), hint)
        self.event("coverage", wrong=wrong.name, tests=ran, lines=total, never=len(never))
        self.log(f"coverage of {wrong.name}: {len(never)} of {total} lines never ran on {ran} tests")
        return hint

    def probe_ub(self, wrong: Solution, test: str, passed: Outcome, strategy: str, trusted: bool = False) -> bool:
        """`wrong` passed `test`: record it as a flagged find if a probe build shows undefined behaviour on it."""
        prev = self.found.get(wrong.name)
        if prev is not None and (not prev.ub or prev.size <= len(test)):
            return False  # a real find exists, or a smaller UB one: no need to probe
        why = self.judge.ub_probe(wrong, test)
        if not why:
            return False
        o = Outcome("BROKEN", verdict="RE", detail=f"undefined behaviour: {why}", cpu=passed.cpu, confirmed=1, runs=1,
                    ub=why)
        return self.record(wrong, test, o, f"{strategy}:ub-probe", trusted=trusted)

    def note_slow(self, wrong: Solution, test: str, o: Outcome, strategy: str) -> None:
        """Keep the slowest valid test that did not break `wrong` (out/<pid>/slow/<pair>.in): a speculative TLE
        attempt for `submit --slowest` when the judge may be slower than this machine or its limit is tightened.
        Candidates are compared by the CPU time measured alone on the machine."""
        passed = o.status == "PASSED" or (o.verdict == "TLE" and o.confirmed == 0)  # unconfirmed TLE: slow too
        if not passed or o.cpu < SLOW_MIN_SHARE * self.p.time_limit or self.judge.validator is None:
            return
        size = len(test.encode())
        if size > max_input_bytes(wrong.name):
            return
        ref = self.judge.expected(test)  # cached: it ran before the wrong solution
        if not ref.ok or ref.cpu > SLOW_REF_SHARE * self.p.time_limit:
            return
        with self._slow_lock:
            seen, alone = self._slow_state(wrong)
            if o.cpu <= seen or self._slow_measures.get(wrong.name, 0) >= SLOW_MAX_MEASURES:
                return
            self._slow_measures[wrong.name] = self._slow_measures.get(wrong.name, 0) + 1
            cpu = self._alone_cpu(wrong, test)
            if o.status == "PASSED":  # similar-looking tests need not be measured again (a TLE time is no gate)
                self._slow[wrong.name][0] = o.cpu
            if cpu <= alone or cpu < SLOW_MIN_SHARE * self.p.time_limit:
                return
            self._slow[wrong.name][1] = cpu
            path = slow_path(self.out, wrong.name)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.tmp")
            tmp.write_bytes(test.encode())
            os.replace(tmp, path)
            meta = {"pair": wrong.name, "cpu": round(cpu, 3), "cpu_alone": round(cpu, 3),
                    "cpu_loaded": round(o.cpu if o.status == "PASSED" else cpu, 3), "ref_cpu": round(ref.cpu, 3),
                    "size": size,
                    "time_limit": self.p.time_limit, "strategy": strategy, "sha": sha1(test),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        self.event("slow_test", wrong=wrong.name, sha=meta["sha"], cpu=round(cpu, 3),
                   cpu_loaded=round(o.cpu, 3), reference_cpu=round(ref.cpu, 3), size=size, strategy=strategy)

    def slow_candidate(self, wrong: Solution) -> None:
        """Check a kept slow test against the current validator, measure it alone if it was only measured under
        load, and judge it for real once it is slower than the TLE threshold (the jury may lower it)."""
        with self._slow_lock:
            _, alone = self._slow_state(wrong)
        path = slow_path(self.out, wrong.name)
        if alone > self.judge.tle_limit(wrong.name) and path.exists() and not self.done(wrong.name):
            self.try_break(wrong, path.read_bytes().decode(), "slow-retest", already_valid=True)

    def _slow_state(self, wrong: Solution) -> list[float]:
        """[CPU as first seen, CPU alone] of the kept candidate; a stored one without an alone measurement is
        measured once now (caller holds self._slow_lock)."""
        if wrong.name not in self._slow:
            seen = alone = 0.0
            meta, path = load_slow(self.out, wrong.name), slow_path(self.out, wrong.name)
            if meta and path.exists():
                err = self.judge.validate([path.read_bytes().decode()])[0]
                if err and not validator_failed(err):  # the current validator rejects it: start over
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    meta_path = path.with_suffix(".json")
                    path.rename(path.with_name(f"{path.name}.invalid-{stamp}"))
                    if meta_path.exists():
                        meta_path.rename(meta_path.with_name(f"{meta_path.name}.invalid-{stamp}"))
                    self.event("slow_test_invalid", wrong=wrong.name, error=str(err)[:300])
                    self.log(f"the kept slowest test of {wrong.name} is INVALID for the current validator "
                             f"({str(err)[:160]}); looking for a new one")
                    meta = None
                elif meta:
                    self.log(f"kept slowest test of {wrong.name}: {meta.get('cpu')}s, valid for the current validator")
            if meta and path.exists():
                seen = float(meta.get("cpu_loaded", meta.get("cpu", 0.0)))
                if "cpu_alone" in meta:
                    alone = float(meta["cpu_alone"])
                else:
                    alone = self._alone_cpu(wrong, path.read_bytes().decode())
                    meta.update(cpu=round(alone, 3), cpu_alone=round(alone, 3), cpu_loaded=round(seen, 3))
                    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
                    self.event("slow_test_remeasured", wrong=wrong.name, sha=meta.get("sha"), size=meta.get("size"),
                               cpu=round(alone, 3), cpu_loaded=round(seen, 3), reference_cpu=meta.get("ref_cpu"))
            self._slow[wrong.name] = [seen, alone]
        return self._slow[wrong.name]

    def _alone_cpu(self, wrong: Solution, test: str) -> float:
        """CPU time of the wrong solution on `test` with nothing else running in this process (min of runs)."""
        best = float("inf")
        for _ in range(SLOW_ALONE_RUNS):
            with TIMING_LOCK.exclusive():
                res = run_cmd(self.judge.wrong_cmds[wrong.name], test, cpu_limit=self.judge.tle_limit(wrong.name),
                              memory_mb=self.p.memory_mb)
            best = min(best, res.cpu)
        return best

    def adjudicate(self, wrong: Solution, test: str, o: Outcome) -> None:
        """Multi-answer problems: before a WA becomes solid, ask the model whether the output is acceptable
        after all (guards against an over-strict checker). Only for small tests the model can verify."""
        if o.verdict != "WA" or self.judge.checker is None or o.confirmed < o.runs or self.done(wrong.name):
            return
        key = sha1(test + "\0" + o.got)
        verdict = self._adjudged.get(key)
        if key not in self._adjudged and len(test) <= 3000 and len(o.got) <= 3000:
            with self._lock:  # bounded: a disputed pair stays open, and every new small WA would cost a call
                ask = self._asked.get(wrong.name, 0) < MAX_ADJUDICATIONS
                if ask:
                    self._asked[wrong.name] = self._asked.get(wrong.name, 0) + 1
            if ask:
                try:
                    text = self.llm.chat(prompts.msgs(prompts.adjudicate(
                        self.p, test, self.judge.expected(test).stdout, o.got)),
                        kind="adjudicate", tag=self.p.id, temperature=0.0, max_tokens=2500)  # 800 cut most off
                    verdict = json_bool(text, "acceptable")
                except LLMError as exc:
                    self.event("llm_error", kind="adjudicate", error=str(exc)[:300])
                self._adjudged[key] = verdict
                if verdict is True:
                    with self._lock:
                        self.disputes += 1
                self.event("adjudicate", wrong=wrong.name, acceptable=verdict)
        if verdict is True:
            o.disputed = "the model considers this output acceptable (the checker may be too strict)"
        elif verdict is None and self.checker_disputed():
            # Too large / over budget / no answer: once the model has called this checker too strict, an
            # un-adjudicated WA must not outrank the dispute and get auto-submitted.
            o.disputed = "not adjudicated, and the model judged another WA of this checker acceptable"

    def checker_disputed(self) -> bool:
        with self._lock:
            return self.disputes > 0 or any(f.verdict == "WA" and f.disputed for f in self.found.values())

    # ------------------------------------------------------------- LLM helpers
    def _asset_cache(self, kind: str, prompt: str) -> Path:
        key = hashlib.sha1(f"{prompts.PROMPTS_VERSION}\0{kind}\0{prompt}".encode()).hexdigest()[:16]
        return self.pdir / "assets" / f"{kind}-{key}.py"

    def ask_code(
        self,
        kind: str,
        prompt: str,
        required: str,
        check: Callable[[Path], str | None],
        fix: Callable[[str], str],
        temperature: float | None = None,
        cache: bool = False,
        cache_check: Callable[[Path], str | None] | None = None,
        max_tokens: int | None = None,
    ) -> Path | None:
        """Ask Qwen for code defining `required`; run `check` on it; feed errors back up to N times.
        With cache=True a verified module is stored in out/<pid>/assets and reused by later runs."""
        cached = self._asset_cache(kind, prompt) if cache else None
        if cached is not None and cached.exists() and not self.fresh_assets:
            try:
                err = (cache_check or check)(cached)
            except (ScriptError, HelperInfraError) as exc:
                err = str(exc)
            if err is None:
                self.event("asset_cached", kind=kind, path=str(cached))
                return cached
            self.event("asset_cache_stale", kind=kind, error=err[:300])
        # A retry re-sends the prompt plus a feedback section with the rejected code (up to SHOW_CODE_CHARS) and the
        # error: the model fixes the reported mistake instead of rewriting everything and making new ones.
        feedback = ""
        fallback: Path | None = None  # passed every mandatory check; only a probe question was left open

        def keep_fallback() -> Path | None:
            if fallback is None:
                return None
            self.event("asset_ok", kind=kind, attempt="fallback: passed the checks, probe left unresolved")
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fallback, cached)
            return fallback

        for attempt in range(SETTINGS.repair_attempts + 1):
            if STOP.is_set():
                return keep_fallback()
            try:
                text = self.llm.chat(prompts.msgs(prompt + feedback), kind=kind, tag=self.p.id,
                                     temperature=temperature, max_tokens=max_tokens)
            except LLMError as exc:
                self.event("llm_error", kind=kind, error=str(exc)[:500])
                self.log(f"LLM error ({kind}): {exc}")
                return keep_fallback()
            code = extract_python(text, required)
            truncated = getattr(text, "truncated", False)
            if truncated and code is not None and not _parses(code):
                code = None  # the block was cut in the middle: "answer cut off" helps more than a SyntaxError
            if code is None and truncated:
                err = "answer cut off at max_tokens"
                # Keep the reasoning before the code (e.g. the hypotheses): the retry should build on it.
                # The conclusions (e.g. the computed input budget) come at the end of the reasoning: keep the tail.
                prose = str(text).split("```", 1)[0].strip()
                prose = prose if len(prose) <= 1500 else "... " + prose[-1500:]
                feedback = ("\n\n## Your previous answer was cut off at the length limit\n"
                            + (f"Its reasoning, build on it:\n{prose}\n\n" if prose else "")
                            + f"Answer again with ONLY the complete ```python block defining `{required}`, no "
                              "explanations, compact code (build large inputs with loops).\n")
            else:
                if code is None:
                    err = f"no ```python block defining `{required}(...)` found in your answer"
                else:
                    path = write_module(self.work / f"{kind}-{attempt}.py", code)
                    try:
                        err = check(path)
                    except HelperInfraError as exc:
                        self.event("validator_failed", kind=kind, error=str(exc)[:1500])
                        self.log(f"{kind}: cannot be checked, the validator fails: {str(exc)[:200]}")
                        return None
                    except ScriptError as exc:
                        err = str(exc)
                    if err is None:
                        self.event("asset_ok", kind=kind, attempt=attempt)
                        if cached is not None:
                            cached.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, cached)
                        return path
                    if isinstance(err, SoftError):
                        fallback = path
                ask = fix(_cap(err, 2500))
                if code and (isinstance(err, SoftError) or len(code) <= SHOW_CODE_CHARS):
                    feedback = f"\n\n## Your previous answer\n```python\n{code}\n```\n\n{ask}\n"
                else:
                    feedback = (f"\n\n## Your previous answer was rejected (it is not shown again)\n{ask}\n"
                                "Write the complete corrected code again.\n")
            self.event("asset_retry", kind=kind, attempt=attempt, error=err[:1500])
            self.log(f"{kind}: attempt {attempt + 1} rejected ({_why(err)}), asking the model again")
        if fallback is not None:
            return keep_fallback()
        self.event("asset_failed", kind=kind)
        self.log(f"{kind}: no usable code after {SETTINGS.repair_attempts + 1} attempts")
        return None

    # ------------------------------------------------------------- validator health
    def note_validator_failure(self, test: str, err: str) -> None:
        if self.validator_evidence is None and "skipped:" not in err and "timed out after" not in err:
            self.validator_evidence = (test, err)

    # ------------------------------------------------------------- targeted history (persists across runs)
    def _history_path(self, name: str) -> Path:
        return self.pdir / "history" / f"{name}.json"

    def load_history(self, name: str) -> dict:
        default = {"round": 0, "history": [], "tried": []}
        path = self._history_path(name)
        if self.fresh_assets or not path.exists():
            return default
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {"round": int(data["round"]), "history": list(data["history"]), "tried": list(data["tried"])}
        except (OSError, ValueError, KeyError, TypeError):
            return default

    def save_history(self, name: str, rnd: int, history: list[str], tried: list[str]) -> None:
        atomic_write(self._history_path(name), json.dumps(
            {"round": rnd, "history": history[-40:], "tried": tried[-2000:]}, ensure_ascii=False, indent=1))


def _cap(err: str, limit: int = 4000) -> str:
    return err if len(err) <= limit else err[:limit] + f"\n... ({len(err) - limit} more characters omitted)"


def _head(test: str, n: int = 160) -> str:
    head = test.strip().replace("\n", " | ")
    return head if len(head) <= n else head[:n] + f"... ({len(test)} bytes)"


# ============================================================================ samples and assets

def _good_samples(ctx: Context) -> list[tuple[str, str]]:
    """Statement samples the reference handles (a sample the reference fails on was probably mis-parsed)."""
    return [(i, o) for i, o in ctx.p.samples if ctx.judge.expected(i).ok]


def samples(ctx: Context) -> None:
    """Statement samples are valid by definition: sanity-check the reference, then try every wrong."""
    for k, (inp, out) in enumerate(ctx.p.samples, 1):
        if STOP.is_set():
            return
        exp = ctx.judge.expected(inp)
        agrees = exp.ok and tokens_equal(out, exp.stdout, ctx.judge.float_output)
        if not agrees:
            ctx.event("sample_mismatch", sample=k, verdict=exp.verdict, note="multi-answer problem or bad parse")
        # Trust the parse only if the reference agrees with it (or a checker exists for multi-answer problems).
        trusted = exp.ok and (agrees or ctx.judge.checker is not None)
        for w in ctx.remaining():
            ctx.try_break(w, inp, "samples", already_valid=trusted, trusted=trusted)


_INT_TOKEN = re.compile(r"(?<![\w.+-])-?\d+(?![\w.])")


def _input_mutants(inp: str) -> list[str]:
    """Generic near-misses of a valid input; a strict validator usually rejects all of them."""
    lines = inp.rstrip("\n").split("\n")
    out = []
    nonempty = [k for k, line in enumerate(lines) if line.split()]
    if nonempty:
        last = nonempty[-1]
        toks = lines[last].split()
        dropped = lines[:last] + ([" ".join(toks[:-1])] if len(toks) > 1 else []) + lines[last + 1:]
        out.append("\n".join(dropped) + "\n")
        out.append("\n".join(lines[:last] + [lines[last].rstrip() + " 1"] + lines[last + 1:]) + "\n")
    out.append(_INT_TOKEN.sub("0", lines[0]) + "\n")
    for v in ("0", "-1", str(10 ** 18)):
        out.append(_INT_TOKEN.sub(v, inp))
    uniq: list[str] = []
    for m in out:
        if m.strip() and m != inp and m not in uniq:
            uniq.append(m)
    return uniq


def _answer_mutants(out: str, limit: int = 12) -> list[str]:
    """Format-preserving wrong answers: one integer changed by +-1, or two neighbouring tokens swapped."""
    spans = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", out)][:200]

    def put(repl: dict[int, str]) -> str:
        parts, pos = [], 0
        for k, (a, b, _) in enumerate(spans):
            if k in repl:
                parts += [out[pos:a], repl[k]]
                pos = b
        parts.append(out[pos:])
        return "".join(parts)

    res = []
    for k in [k for k, (_, _, t) in enumerate(spans) if re.fullmatch(r"-?\d+", t)][:5]:
        for d in (1, -1):
            res.append(put({k: str(int(spans[k][2]) + d)}))
    for k in range(min(len(spans) - 1, 4)):
        if spans[k][2] != spans[k + 1][2]:
            res.append(put({k: spans[k + 1][2], k + 1: spans[k][2]}))
    return [m for m in dict.fromkeys(res) if m.split() != out.split()][:limit]


def _validator_basic(ctx: Context, path: Path) -> str | None:
    inputs = [i for i, _ in _good_samples(ctx)]
    items = call(path, "validate", {"tests": inputs + [""]}, budget=60)
    for k, it in enumerate(items[:-1]):
        if it.error is not None:
            return f"it rejects official sample #{k + 1}:\n{inputs[k][:1000]}\nerror: {it.error}"
    if items[-1].error is None:
        return "it accepts an EMPTY input; it must raise AssertionError on every invalid input"
    return None


def build_validator(ctx: Context) -> bool:
    state = {"probed": False}

    def check(path: Path) -> str | None:
        err = _validator_basic(ctx, path)
        if err or state["probed"]:
            return err
        state["probed"] = True  # the probe is a question, asked once: mutants may be legitimately valid
        muts = [m for i, _ in _good_samples(ctx) for m in _input_mutants(i)][:24]
        if not muts:
            return None
        items = call(path, "validate", {"tests": muts}, budget=60)
        accepted = [m for m, it in zip(muts, items) if it.error is None]
        ctx.event("validator_probe", accepted=len(accepted), total=len(muts))
        return SoftError(prompts.validator_probe(accepted)) if accepted else None

    def fix(err: str) -> str:
        return err if err.startswith(prompts.PROBE_MARK) else prompts.validator_fix(err)

    path = ctx.ask_code("validator", prompts.validator(ctx.p), "validate", check, fix, temperature=0.2,
                        cache=True, cache_check=lambda p: _validator_basic(ctx, p))
    ctx.judge.validator = path
    if path is None:
        ctx.log("WARNING: no validator — tests will be marked unvalidated")
    return path is not None


def maybe_repair_validator(ctx: Context) -> None:
    """Once per problem: the validator crashed or timed out on an input the reference handles; ask for a
    faster/sturdier one, so valid max-size tests stop being thrown away."""
    if ctx.validator_evidence is None or ctx.judge.validator is None or STOP.is_set():
        return
    with ctx._repair_lock:
        if ctx.validator_repaired:
            return
        ctx.validator_repaired = True
    test, err = ctx.validator_evidence
    if not ctx.judge.expected(test).ok:
        return  # the reference fails as well: probably an invalid input, nothing to learn
    old = ctx.judge.validator.read_text(encoding="utf-8")
    prompt = (prompts.validator(ctx.p) + f"\n## Your previous validator\n```python\n{old}\n```\n\n"
              + prompts.validator_speed(err.replace("VALIDATOR_FAILED:", "").strip()[:1500], len(test)))

    def check(path: Path) -> str | None:
        basic = _validator_basic(ctx, path)
        if basic:
            return basic
        it = call(path, "validate", {"tests": [test]}, budget=60)[0]
        return f"it still fails on that input: {it.error}" if it.infra else None

    new = ctx.ask_code("validator-fix", prompt, "validate", check, prompts.validator_fix, temperature=0.2)
    if new is not None:
        ctx.judge.validator = new
        cached = ctx._asset_cache("validator", prompts.validator(ctx.p))  # later runs reuse the repaired one
        cached.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(new, cached)
        ctx.event("validator_replaced", path=str(new))
        ctx.log("validator replaced by a faster/sturdier version")


def _acceptance(validator: Path, tests: list[str]) -> str | None:
    """The first of these inputs the validator accepts (a crash or timeout does not count as accepting), or None."""
    if not tests:
        return None
    for test, it in zip(tests, call(validator, "validate", {"tests": tests}, budget=60)):
        if it.error is None and not it.infra:
            return f"input `{_head(test, 80)}`"
    return None


def _accepts_any(validator: Path, tests: list[str]) -> bool:
    return _acceptance(validator, tests) is not None


def _rejection(validator: Path, tests: list[str]) -> str | None:
    """Why the validator does not accept the first of these inputs it fails (a crash or timeout counts), or None."""
    if not tests:
        return None
    for test, it in zip(tests, call(validator, "validate", {"tests": tests}, budget=60)):
        if it.error is not None or it.infra:
            return f"input `{_head(test, 80)}`: {str(it.error or 'crashed or timed out').strip()[-300:]}"
    return None


def maybe_tighten_validator(ctx: Context) -> None:
    """Once per problem and run: the official verdicts of our tests are ground truth for the validator. An input
    rejected as INVALID_TEST must be rejected (else the search keeps producing such inputs), an input that hacked a
    pair must be accepted (else valid counter-tests are thrown away). If the validator disagrees (e.g. a dispute
    loosened it, or an earlier fix was too strict), ask for one that agrees with both and accepts the samples."""
    if ctx.judge.validator is None or STOP.is_set():
        return
    valid, invalid = official_tests(ctx.pdir)
    if not valid and not invalid:
        return
    with ctx._repair_lock:
        if ctx.validator_tightened:
            return
        ctx.validator_tightened = True
    errs = ctx.judge.validate(invalid + valid)
    accepted = [t for t, err in zip(invalid, errs[:len(invalid)]) if err is None]
    refused = [t for t, err in zip(valid, errs[len(invalid):]) if err is not None]
    if not accepted and not refused:
        return  # the validator agrees with the official judge
    ctx.log(f"validator disagrees with the official judge (accepts {len(accepted)} invalid input(s), rejects "
            f"{len(refused)} counted one(s)): asking for a fix")
    old = ctx.judge.validator.read_text(encoding="utf-8")
    shown_invalid = accepted + [t for t in invalid if t not in accepted]  # the disagreements first (3 are shown)
    shown_valid = refused + [t for t in valid if t not in refused]
    prompt = (prompts.validator(ctx.p) + f"\n## Your previous validator\n```python\n{old}\n```\n\n"
              + prompts.validator_official(shown_invalid, shown_valid))

    def check(path: Path) -> str | None:
        basic = _validator_basic(ctx, path)
        if basic:
            return basic
        why = _acceptance(path, invalid)
        if why:
            return (f"it ACCEPTS an input that the official testing system rejected as INVALID ({why}): compare it "
                    "with the inputs that must be accepted and check the constraint of the statement it breaks")
        why = _rejection(path, valid)
        if why:
            return ("it REJECTS an input that the official testing system accepted as valid (it was used to hack a "
                    f"solution), so a check is wrong or stricter than the statement: {why}")
        return None

    new = ctx.ask_code("validator-official", prompt, "validate", check, prompts.validator_fix, temperature=0.2)
    if new is None:
        ctx.log("validator: no version agreeing with the official verdicts; the old one stays")
        return
    ctx.judge.validator = new
    cached = ctx._asset_cache("validator", prompts.validator(ctx.p))  # later runs reuse the tightened one
    cached.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(new, cached)
    ctx.event("validator_official", invalid=len(invalid), valid=len(valid), fixed_invalid=len(accepted),
              fixed_valid=len(refused), path=str(new))
    ctx.log(f"validator fixed: it now agrees with the official verdicts ({len(invalid)} invalid input(s) rejected, "
            f"{len(valid)} counted one(s) accepted)")


def dispute_validator(ctx: Context, wrong: Solution, rejected: list[tuple[str, str]]) -> list[str]:
    """Once per problem: the validator rejected model tests that the reference handles and that would break
    `wrong`. An over-strict validator (e.g. one that rejects "contradictory data" the statement answers with
    -1) silently throws away correct counter-tests, so ask the model to justify each rejection by the
    statement or drop it. Returns the disputed tests the revised validator accepts."""
    if ctx.judge.validator is None or STOP.is_set():
        return []
    cases = []
    # An input the server cannot even accept is not the validator's mistake; filter before bounding the runs.
    # Only inputs small enough for the model to check in full (see input_confirmed below).
    cands = [(t, e) for t, e in rejected if not e.startswith(INPUT_TOO_LARGE) and not ctx.is_rejected(wrong, t)
             and len(t) <= DISPUTE_MAX_CHARS]
    for test, err in cands[:8]:
        if len(cases) >= 3:
            break
        if ctx.judge.evaluate(wrong, test, already_valid=True).broken:
            cases.append((test, err))
    if not cases:
        return []
    with ctx._repair_lock:
        if ctx.validator_disputed:
            return []
        ctx.validator_disputed = True
    old = ctx.judge.validator.read_text(encoding="utf-8")
    prompt = (prompts.validator(ctx.p) + f"\n## Your previous validator\n```python\n{old}\n```\n\n"
              + prompts.validator_dispute(cases))
    new = ctx.ask_code("validator-dispute", prompt, "validate", lambda p: _validator_basic(ctx, p),
                       prompts.validator_fix, temperature=0.0)
    if new is None:
        return []
    if _accepts_any(new, official_invalid_tests(ctx.pdir)):
        ctx.log(f"validator dispute ({wrong.name}): the revised validator accepts an input the official judge "
                "rejected as invalid, the old one stays")
        return []
    items = call(new, "validate", {"tests": [t for t, _ in cases]}, budget=60)
    accepted = [t for (t, _), it in zip(cases, items) if it.error is None]
    # A loosened validator throws real constraints away (1.5 where the statement says integers): every input it
    # now accepts needs a separate yes from the model, asked without the "too strict" framing.
    confirmed = [t for t in accepted if input_confirmed(ctx, t)]
    ctx.event("validator_dispute", wrong=wrong.name, disputed=len(cases), accepted=len(accepted),
              confirmed=len(confirmed))
    if len(confirmed) < len(accepted):
        ctx.log(f"validator dispute ({wrong.name}): an independent check found accepted input(s) invalid, "
                "the validator stays as it was")
        return []
    if not accepted:
        ctx.log(f"validator dispute ({wrong.name}): the model kept its checks")
        return []
    ctx.judge.validator = new
    cached = ctx._asset_cache("validator", prompts.validator(ctx.p))  # later runs reuse the revised one
    cached.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(new, cached)
    ctx.log(f"validator dispute ({wrong.name}): {len(accepted)} rejected input(s) are valid after all, "
            "validator replaced")
    return accepted


DISPUTE_MAX_CHARS = 3000


def input_confirmed(ctx: Context, test: str) -> bool:
    """The model's yes/no on whether `test` satisfies every input constraint of the statement (no = also on errors)."""
    try:
        text = ctx.llm.chat(prompts.msgs(prompts.input_valid(ctx.p, test)), kind="input-valid", tag=ctx.p.id,
                            temperature=0.0, max_tokens=3000)
    except LLMError as exc:
        ctx.event("llm_error", kind="input-valid", error=str(exc)[:300])
        return False
    ok = json_bool(text, "valid") is True
    ctx.event("input_valid", valid=ok, answer=text[-300:])
    return ok


def revalidate_found(ctx: Context) -> None:
    """Records from runs without a validator: validate them now that one exists."""
    if ctx.judge.validator is None:
        return
    for name, f in list(ctx.found.items()):
        path = ctx.pdir / f"{name}.txt"
        if f.validated or not path.exists():
            continue
        err = ctx.judge.validate([path.read_text(encoding="utf-8")])[0]
        ctx.event("revalidated", wrong=name, valid=err is None, error=(err or "")[:300])
        if err is None:
            with ctx._lock:
                if ctx.found.get(name) is not f:
                    continue
                f2 = dataclasses.replace(f, validated=True)
                ctx.found[name] = f2
                atomic_write(ctx.pdir / f"{name}.json", json.dumps(asdict(f2), ensure_ascii=False, indent=1))


# Only explicit "print any" / tolerance phrases: a bare "if there are several answers" is just as often followed
# by a tie-break ("..., print the smallest"), which makes the answer unique. Unclear cases go to the model.
_MULTI_RE = re.compile(
    r"выведите\s+любо|выведите\s+произвольн|можно\s+вывести\s+любо|разрешается\s+вывести\s+любо"
    r"|print\s+any|output\s+any"
    r"|(абсолютн\w*|относительн\w*)\s+(\w+\s+){0,3}погрешност\w*|погрешност\w*\s+не\s+(более|превыша\w*)"
    r"|(absolute|relative)\s+(\w+\s+){0,3}error", re.I)
_TIE_BREAK_RE = re.compile(r"минимальн|максимальн|наименьш|наибольш|лексикограф|smallest|largest|minim|maxim|"
                           r"lexicograph", re.I)


def _multi_answer_phrase(statement: str) -> str | None:
    for sentence in re.split(r"(?<=[.!?])\s+", statement):
        m = _MULTI_RE.search(sentence)
        if m and not _TIE_BREAK_RE.search(sentence):
            return m.group(0)
    return None


def answer_uniqueness(ctx: Context) -> tuple[bool | None, str]:
    """True / False / None (unknown). Unknown is treated as 'not unique' by the caller (fail safe)."""
    mismatch = [k for k, (inp, out) in enumerate(ctx.p.samples, 1)
                if ctx.judge.expected(inp).ok
                and not tokens_equal(out, ctx.judge.expected(inp).stdout, ctx.judge.float_output)]
    if mismatch:
        return False, f"reference differs from samples {mismatch}"
    if official_wa_mismatch(ctx.pdir):
        return False, "the official judge did not accept a local WA on this problem: outputs need a checker"
    phrase = _multi_answer_phrase(ctx.p.statement)
    if phrase:
        return False, f"statement: {phrase!r}"
    prompt = prompts.uniqueness(ctx.p)
    cache = ctx.pdir / "assets" / f"uniqueness-{sha1(prompts.PROMPTS_VERSION + prompt)[:16]}.json"
    if cache.exists() and not ctx.fresh_assets:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(data.get("unique"), bool):
                return data["unique"], str(data.get("reason", ""))
        except (OSError, ValueError, AttributeError):
            pass
    try:
        text = ctx.llm.chat(prompts.msgs(prompt), kind="uniqueness", tag=ctx.p.id, temperature=0.0, max_tokens=600)
    except LLMError as exc:
        ctx.event("llm_error", kind="uniqueness", error=str(exc)[:300])
        return None, f"LLM error: {exc}"
    unique = json_bool(text, "unique")
    if unique is None:
        return None, f"unparsed reply: {str(text)[:200]!r}"
    obj = extract_json(text) or {}
    reason = str(obj.get("reason", ""))[:300]
    atomic_write(cache, json.dumps({"unique": unique, "reason": reason}, ensure_ascii=False))
    return unique, reason


def build_checker(ctx: Context) -> None:
    j = ctx.judge
    unique, reason = answer_uniqueness(ctx)
    ctx.event("uniqueness", unique=unique, reason=reason[:300])
    if unique is True:
        return
    good = _good_samples(ctx)
    state = {"probed": False}

    def basic(path: Path) -> str | None:
        cases = []
        for inp, out in good:
            ref = j.expected(inp).stdout
            cases += [{"inp": inp, "expected": ref, "got": ref}, {"inp": inp, "expected": ref, "got": out}]
        if not cases:
            # Nothing to verify it against: at least make sure the module imports (a per-case error is fine).
            call(path, "check", {"cases": [{"inp": "1\n", "expected": "1\n", "got": "1\n"}]}, budget=30)
            return None
        items = call(path, "check", {"cases": cases + [dict(cases[0], got="")]}, budget=60)
        for c, it in zip(cases, items):
            if it.error is not None or it.value is not True:
                return (f"it rejects a correct output.\ninput:\n{c['inp'][:1000]}\nreference output:\n"
                        f"{c['expected'][:500]}\nrejected output:\n{c['got'][:500]}\n{it.error or 'returned False'}")
        if items[-1].error is None and items[-1].value:
            return "it accepts an EMPTY output, so it does not verify anything"
        return None

    def check(path: Path) -> str | None:
        err = basic(path)
        if err or state["probed"]:
            return err
        state["probed"] = True
        probes = [{"inp": inp, "expected": ref, "got": m} for inp, _ in good
                  for ref in [j.expected(inp).stdout] for m in _answer_mutants(ref)][:40]
        if not probes:
            return None
        items = call(path, "check", {"cases": probes}, budget=60)
        rejected = sum(1 for it in items if it.error is None and it.value is False)
        ctx.event("checker_probe", rejected=rejected, total=len(probes))
        return None if rejected else SoftError(prompts.checker_probe(probes))

    j.checker = ctx.ask_code("checker", prompts.checker(ctx.p), "check", check, prompts.checker_fix,
                             temperature=0.2, cache=bool(good), cache_check=basic)
    if j.checker is not None and not good:
        j.wa_certain = False  # never checked on a single correct output: its WA verdicts are not auto-submitted
        ctx.wa_doubt = "the checker could not be verified (no usable statement sample)"
        ctx.log("WARNING: checker not verified on any sample — WA finds will not be auto-submitted")
    if j.checker is None:
        if unique is None:
            j.wa_certain = False
            ctx.log("WARNING: answer uniqueness unknown and no checker — WA finds will not be auto-submitted")
        else:
            j.wa_trusted = False
            ctx.log("WARNING: multi-answer problem without checker — only RE/TLE/MLE/OLE verdicts will count")


def long_tokens() -> int:
    """max_tokens for answers that are long by nature (tests, enumerators, biased generators): targeted answers
    carry an analysis plus code, at 4000 tokens they were often cut off before the code, and the retry re-sends
    the whole prompt (input tokens are the scarce hourly resource, output tokens are plentiful)."""
    return max(SETTINGS.llm_max_tokens, SETTINGS.llm_long_max_tokens)


def build_generator(ctx: Context, focus: str, kind: str, prompt: str | None = None,
                    cache: bool = False, max_tokens: int | None = None, need_enum: bool = False) -> Path | None:
    def check(path: Path) -> str | None:
        if need_enum:  # an exhaustive round is pointless without its enumeration
            listed = [it.value for it in call(path, "enum", {"limit": 20000}, budget=60) if isinstance(it.value, str)]
            if not listed:
                return "enumerate_small() is missing or returned no inputs: define it (and keep gen) in one module"
        jobs = [[s, size] for size in ("tiny", "small", "medium") for s in range(6)]
        items = call(path, "gen", {"jobs": jobs}, budget=120)
        items += call(path, "gen", {"jobs": [[101, "large"], [102, "large"]]}, budget=120)
        sizes = [size for _, size in jobs] + ["large", "large"]
        errors = [f"size {z}: {it.error}" for z, it in zip(sizes, items) if it.error]
        made = [(z, it.value) for z, it in zip(sizes, items) if isinstance(it.value, str)]
        verdicts = ctx.judge.validate([t for _, t in made])
        unknown = [(t, v) for (_, t), v in zip(made, verdicts) if validator_failed(v)]
        if unknown:
            ctx.note_validator_failure(*unknown[-1])  # type: ignore[arg-type]
            if len(unknown) == len(made):
                raise HelperInfraError(unknown[-1][1])
        errors += [f"size {z}: invalid input:\n{t[:300]}\nvalidator: {v}"
                   for (z, t), v in zip(made, verdicts) if v and not validator_failed(v)]
        good = sum(v is None for v in verdicts)
        if good >= 0.7 * (len(sizes) - len(unknown)) and not any(e.startswith("size large") for e in errors):
            return None
        return "\n---\n".join(errors[:5]) or "no valid inputs produced"

    return ctx.ask_code(kind, prompt or prompts.generator(ctx.p, focus, ctx.judge.max_input()), "gen", check,
                        lambda e: prompts.generator_fix([e]), temperature=0.5, cache=cache,
                        max_tokens=max_tokens)


# ============================================================================ stress

SIZE_SCHEDULE = ["tiny", "tiny", "small", "tiny", "small", "small", "medium", "small", "medium", "large"]
BATCH = {"tiny": 48, "small": 48, "medium": 12, "large": 3}


def _test_stream(gen: Path, with_enum: bool, deadline: float, enum_limit: int = 3000):
    """Yields (size, tests, error). A failing size is dropped; the stream continues with the others."""
    if with_enum:
        left = deadline - time.monotonic()
        try:
            items = call(gen, "enum", {"limit": enum_limit}, budget=max(5.0, min(30.0, left / 3)))
            enum = [it.value for it in items if isinstance(it.value, str)]
        except ScriptError as exc:
            enum = []
            yield "enum", [], f"enumerate_small failed: {exc}"
        for k in range(0, len(enum), 64):
            yield "enum", enum[k:k + 64], ""
    seeds = itertools.count(random.SystemRandom().randrange(1, 10 ** 9))  # new inputs on every run
    dead: set[str] = set()
    for size in itertools.cycle(SIZE_SCHEDULE):
        if dead >= set(SIZE_SCHEDULE):
            return
        if size in dead:
            continue
        left = deadline - time.monotonic()
        if left <= 0:
            return
        jobs = [[next(seeds), size] for _ in range(BATCH[size])]
        try:
            items = call(gen, "gen", {"jobs": jobs}, budget=max(5.0, min(180.0, left)))
        except ScriptError as exc:
            dead.add(size)
            yield size, [], f"generator failed for size {size}: {exc}"
            continue
        tests = [it.value for it in items if isinstance(it.value, str)]
        errs = [it.error for it in items if it.error]
        if errs and not tests:
            dead.add(size)
        yield size, tests, (f"{len(errs)} of {len(items)} jobs failed: {errs[0]}" if errs else "")


def stress(ctx: Context, gen: Path | None, label: str, seconds: float,
           targets: list[Solution] | None = None, with_enum: bool = True, enum_limit: int = 3000) -> dict:
    """Random/exhaustive inputs from `gen`; compare every remaining wrong solution with the reference."""
    stats = {"tests": 0, "invalid": 0, "unverifiable": 0, "ref_failed": 0, "batches": 0, "dupes": 0,
             "gen_errors": 0, "errors": 0, "seconds": 0.0, "stop": "", "enum": 0}
    if gen is None:
        stats["stop"] = "no generator"
        return stats
    t0 = time.monotonic()
    deadline = t0 + seconds
    seen: set[str] = set()
    pool = ThreadPoolExecutor(max_workers=SETTINGS.workers)
    try:
        for size, batch, gen_err in _test_stream(gen, with_enum, deadline, enum_limit):
            if gen_err:
                stats["gen_errors"] += 1
                ctx.event("gen_error", label=label, size=size, error=gen_err[:600])
            if STOP.is_set():
                stats["stop"] = "interrupted"
                break
            rem = ctx.remaining()
            alive = [w for w in (targets or rem) if w in rem]
            if not alive:
                stats["stop"] = "all targets broken"
                break
            if time.monotonic() > deadline:
                stats["stop"] = "time"
                break
            fresh = []
            for t in batch:
                h = sha1(t)
                if h in seen:
                    stats["dupes"] += 1
                else:
                    seen.add(h)
                    fresh.append(t)
            if not fresh:
                continue
            if size == "enum":
                stats["enum"] += len(fresh)
            try:
                _stress_batch(ctx, pool, fresh, alive, label, size, stats)
            except Exception as exc:  # noqa: BLE001 - one bad batch must not end the stress
                stats["errors"] += 1
                ctx.event("stress_error", label=label, size=size, error=repr(exc)[:600])
        else:
            stats["stop"] = "time" if time.monotonic() > deadline else "generator exhausted"
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    stats["seconds"] = round(time.monotonic() - t0, 1)
    ctx.event("stress_done", label=label, **stats)
    ctx.log(f"stress[{label}] done: {stats}")
    return stats


def _stress_batch(ctx: Context, pool: ThreadPoolExecutor, batch: list[str], alive: list[Solution],
                  label: str, size: str, stats: dict) -> None:
    verdicts = ctx.judge.validate(batch)
    valid = []
    for t, v in zip(batch, verdicts):
        if v is None:
            valid.append(t)
        elif validator_failed(v):
            stats["unverifiable"] += 1
            ctx.note_validator_failure(t, v)
        else:
            stats["invalid"] += 1
    stats["batches"] += 1

    def run(test: str):
        exp = ctx.judge.expected(test)
        if not exp.ok:
            return test, None
        ctx.add_corpus(test)
        res = ctx.judge.judge_many(alive, test, exp)
        for w, o in zip(alive, res):  # in the pool: the probe builds run in parallel too
            if o.status == "PASSED" and not STOP.is_set():
                ctx.probe_ub(w, test, o, f"{label}:{size}")
        return test, res

    failures: dict[str, list[tuple[str, Outcome]]] = {}
    for test, res in pool.map(run, valid):
        stats["tests"] += 1
        if res is None:
            stats["ref_failed"] += 1
            continue
        for w, o in zip(alive, res):
            if o.broken:
                failures.setdefault(w.name, []).append((test, o))
            else:
                ctx.note_slow(w, test, o, f"{label}:{size}")
                ctx.note_memory(w, test, o)
    for w in alive:
        # Cheap verdicts first; at most one TLE confirmation (it needs the machine alone) per batch.
        cands = sorted(failures.get(w.name, []), key=lambda x: (x[1].verdict == "TLE", len(x[0])))
        tried, tle_tried = 0, False
        for test, o in cands:
            if STOP.is_set() or tried >= 3 or w not in ctx.remaining():
                break
            if ctx.is_rejected(w, test):
                continue
            if o.verdict == "TLE":
                if tle_tried:
                    continue
                tle_tried = True
            tried += 1
            o = ctx.judge.confirm(w, test, o)
            if o.confirmed:
                ctx.adjudicate(w, test, o)
                ctx.record(w, test, o, f"{label}:{size}")
            elif o.verdict == "TLE":
                ctx.note_slow(w, test, o, f"{label}:{size}")


# ============================================================================ targeted analysis

def baseline(ctx: Context, wrong: Solution) -> tuple[float, float]:
    """CPU seconds of the wrong solution and of the reference on the smallest statement sample: the fixed start-up
    cost (precomputed tables, interpreter start) that every test pays. Measured once per wrong solution."""
    with ctx._lock:
        hit = ctx._baselines.get(wrong.name)
    if hit is not None:
        return hit
    result = (0.0, 0.0)
    samples = sorted((inp for inp, _ in ctx.p.samples), key=len)
    if samples:
        ref = ctx.judge.expected(samples[0])
        run = ctx.judge._run_wrong(wrong, samples[0])
        if ref.ok and run.verdict == "OK":
            result = (run.cpu, ref.cpu)
            with ctx._lock:
                ctx._mem_base[wrong.name] = run.max_rss_mb
    with ctx._lock:
        ctx._baselines[wrong.name] = result
    return result


def memory_base(ctx: Context, wrong: Solution) -> float:
    """Peak memory (MiB) of the wrong solution on the smallest sample, 0 if unknown; measured by baseline()."""
    baseline(ctx, wrong)
    with ctx._lock:
        return ctx._mem_base.get(wrong.name, 0.0)


def _resources(o: Outcome, ref: RunResult | None, limit: float, base: tuple[float, float] = (0.0, 0.0),
               size: int = 0, input_limit: int | None = None, mem: tuple[int, float] = (0, 0.0)) -> str:
    """Time and memory of the wrong solution next to the reference, with the fixed start-up cost taken out, so
    the model sees which part of the time its input controls and whether scaling that input can pass the
    threshold."""
    if ref is None:
        return f"cpu {o.cpu:.2f}s"
    text = f"cpu {o.cpu:.2f}s vs reference {ref.cpu:.2f}s"
    fixed_w, fixed_r = base
    var_w, var_r = max(0.0, o.cpu - fixed_w), max(0.0, ref.cpu - fixed_r)
    hot = []
    if fixed_w >= 0.2:
        text += (f"; {fixed_w:.2f}s of it is a fixed start-up cost (paid even on the smallest sample), "
                 f"{var_w:.2f}s depends on this input")
        if size >= 1000 and var_w >= 0.03:
            text += f" (~{var_w * 100000 / size:.2f}s per 100 KB of such input)"
    if var_w >= 0.05 and var_w >= 3 * max(var_r, 0.01):
        text += f"; the input-dependent part is x{var_w / max(var_r, 0.01):.0f} the reference's"
        hot.append("much heavier than the reference")
    if input_limit and 1000 <= size < input_limit // 2 and var_w >= 0.03:
        estimate = fixed_w + var_w * input_limit / size
        if estimate > limit:
            hot.append(f"at this rate an input of the maximum size ({input_limit} bytes) would take about "
                       f"{estimate:.1f}s if the other constraints allow it")
    mem_limit, mem_base = mem
    if o.rss and ref.max_rss_mb:
        text += f", memory {o.rss:.0f}MB vs reference {ref.max_rss_mb:.0f}MB"
        var_m = max(0.0, o.rss - mem_base) if mem_base else 0.0
        if var_m >= 5 and size >= 1000:
            text += (f" ({mem_base:.0f}MB of it on the smallest sample, ~{var_m * 100000 / size:.0f}MB per 100 KB "
                     "of such input)")
        if o.rss >= 20 and o.rss >= 3 * ref.max_rss_mb:
            hot.append(f"memory x{o.rss / ref.max_rss_mb:.0f} the reference's")
        if mem_limit and o.rss >= 0.5 * mem_limit:
            hot.append(f"memory at {100 * o.rss / mem_limit:.0f}% of the limit")
        if mem_limit and input_limit and 1000 <= size < input_limit // 2 and var_m >= 5:
            estimate = mem_base + var_m * input_limit / size
            if estimate > mem_limit:
                hot.append(f"if memory grows linearly, an input of the maximum size ({input_limit} bytes) would "
                           f"need about {estimate:.0f}MB")
    if hot:
        limits = f"TLE threshold {limit:g}s" + (f", memory limit {mem_limit} MiB" if mem_limit else "")
        text += f" — {'; '.join(hot)} ({limits}): SCALE THIS IDEA UP"
    return text


def _history_line(i: int, test: str, o: Outcome, has_validator: bool, ref: RunResult | None = None,
                  limit: float = 0.0, base: tuple[float, float] = (0.0, 0.0), input_limit: int | None = None,
                  mem: tuple[int, float] = (0, 0.0)) -> str:
    if o.status == "PASSED":
        res = (f"did NOT break it ({o.detail}; "
               f"{_resources(o, ref, limit, base, len(test.encode()), input_limit, mem)})")
    elif o.status == "INVALID":
        res = f"INVALID input: {o.detail[:300]}"
    elif o.status == "UNVERIFIABLE":
        res = "could not be validated (the validator failed on it)"
    elif o.status == "CORRECT_FAILED":
        res = f"unusable: {o.detail}"
    elif o.runs and o.confirmed == o.runs:
        res = f"broke it with {o.verdict} ({o.confirmed}/{o.runs} re-runs)"
        if not has_validator:
            res += ", but the input could not be validated"
        elif o.disputed:
            res += ", but the output looks acceptable on closer inspection (several answers possible)"
    else:
        res = f"broke it with {o.verdict} only in {o.confirmed}/{o.runs} re-runs (not reproducible)"
    return f"- test {i}: `{_head(test)}` -> {res}"


FOCUS_ORDER = ["general", "edge", "tle", "mle", "gen", "rethink", "general", "gen"]
# "mle" runs only for a wrong solution whose memory visibly grows on some valid test (or via `run --focus mle`)
MLE_SUSPECT_EXCESS_MB = 32
MLE_SUSPECT_SHARE = 0.25  # ... or whose peak reached this share of the memory limit
MLE_SUSPECT_RATIO = 1.5   # ... while being this many times the reference's
EXTRA_FOCUSES = ("exhaustive", "deep")  # for stubborn pairs: `run --focus exhaustive,deep`


def _replay_siblings(ctx: Context, wrong: Solution) -> None:
    """Counter-tests of the other wrong solutions often break this one too (costs CPU only)."""
    for name in sorted(ctx.found):
        if name == wrong.name or STOP.is_set() or wrong not in ctx.remaining():
            continue
        path = ctx.pdir / f"{name}.txt"
        if path.exists():
            ctx.try_break(wrong, path.read_text(encoding="utf-8"), f"sibling-test-of-{name}")


def targeted(ctx: Context, wrong: Solution) -> None:
    """Per wrong solution: Qwen reads both codes, states hypotheses, writes tests; failures feed back.
    Rounds and their history persist in out/<pid>/history, so a re-run continues instead of restarting."""
    _replay_siblings(ctx, wrong)
    saved = ctx.load_history(wrong.name)
    history: list[str] = saved["history"]
    tried: list[str] = saved["tried"]
    tried_set = set(tried) | ctx.rejected.get(wrong.name, set())  # tests the official judge did not accept
    start = saved["round"]
    custom = [f.strip() for f in SETTINGS.focus_order.split(",") if f.strip()]
    for rnd in range(start, start + SETTINGS.analysis_rounds):
        if STOP.is_set() or wrong not in ctx.remaining():
            return
        maybe_repair_validator(ctx)
        maybe_tighten_validator(ctx)
        order = FOCUS_ORDER if ctx.memory_suspect(wrong) else [f for f in FOCUS_ORDER if f != "mle"]
        focus = custom[(rnd - start) % len(custom)] if custom else order[rnd % len(order)]
        hist = "\n".join(history[-15:]) + ctx.coverage_hint(wrong)  # never-executed lines of `wrong`, if any
        temp = min(0.9, 0.3 + 0.1 * rnd)
        wa_ok = ctx.judge.wa_trusted
        if focus == "exhaustive":
            prompt = prompts.targeted_exhaustive(ctx.p, wrong, ctx.judge.tle_limit(wrong.name), hist, wa_ok,
                                                 input_bytes=ctx.judge.max_input())
            gen = build_generator(ctx, "targeted", f"tenum-{wrong.name}-r{rnd}", prompt, max_tokens=long_tokens(),
                                  need_enum=True)
            if gen is None:
                history.append(f"- round {rnd}: could not build a valid exhaustive enumerator")
            else:
                st = stress(ctx, gen, f"targeted-enum-r{rnd}", SETTINGS.stress_seconds * 2, targets=[wrong],
                            with_enum=True, enum_limit=20000)
                if wrong in ctx.remaining():
                    history.append(f"- round {rnd}: {st['enum']} enumerated small inputs plus random ones "
                                   f"({st['tests']} valid tests in all, stopped: {st['stop']}) did not break it")
            ctx.save_history(wrong.name, rnd + 1, history, tried)
            continue
        analysis = ""
        if focus == "deep":  # step 1: a detailed comparison without code (output tokens are the cheap ones)
            try:
                analysis = str(ctx.llm.chat(prompts.msgs(prompts.deep_analysis(
                    ctx.p, wrong, ctx.judge.tle_limit(wrong.name), hist, wa_ok, input_bytes=ctx.judge.max_input())),
                    kind=f"analysis-{wrong.name}-r{rnd}",
                    tag=ctx.p.id, temperature=temp, max_tokens=6000)).strip()[:8000]
            except LLMError as exc:
                ctx.event("llm_error", kind="analysis", error=str(exc)[:300])
        if focus == "gen":
            prompt = prompts.targeted_generator(ctx.p, wrong, ctx.judge.tle_limit(wrong.name), hist, wa_ok,
                                                input_bytes=ctx.judge.max_input())
            gen = build_generator(ctx, "targeted", f"tgen-{wrong.name}-r{rnd}", prompt, max_tokens=long_tokens())
            if gen is None:
                history.append(f"- round {rnd}: could not build a valid biased generator")
            else:
                st = stress(ctx, gen, f"targeted-gen-r{rnd}", SETTINGS.stress_seconds / 2, targets=[wrong],
                            with_enum=False)
                if wrong in ctx.remaining():
                    history.append(f"- round {rnd}: a biased random generator produced {st['tests']} valid tests "
                                   f"in {st['seconds']}s without breaking it (stopped: {st['stop']})")
            ctx.save_history(wrong.name, rnd + 1, history, tried)
            continue

        produced: list[str] = []
        rejected: list[tuple[str, str]] = []
        all_rejected: dict[str, str] = {}  # over every attempt of this round: candidates for a validator dispute

        def check(path: Path) -> str | None:
            items = call(path, "tests", budget=120)
            tests = [it.value for it in items if isinstance(it.value, str) and it.value.strip()]
            if not tests:
                return "tests() returned no inputs"
            fresh = [t for t in dict.fromkeys(tests) if sha1(t) not in tried_set]
            if not fresh:
                return "all these inputs were already tried in previous rounds; write NEW tests for other hypotheses"
            verdicts = ctx.judge.validate(fresh)
            produced[:] = [t for t, v in zip(fresh, verdicts) if v is None]
            rejected[:] = [(t, v) for t, v in zip(fresh, verdicts) if v and not validator_failed(v)]
            for t, v in rejected:
                all_rejected.setdefault(t, v)
            unknown = [(t, v) for t, v in zip(fresh, verdicts) if validator_failed(v)]
            if unknown:
                ctx.note_validator_failure(*unknown[0])  # type: ignore[arg-type]
            if produced:
                return None
            if not rejected:
                raise HelperInfraError(unknown[0][1] if unknown else "no tests")
            msg = "\n---\n".join(f"invalid input:\n{t[:300]}\nvalidator: {v.strip()[-300:]}" for t, v in rejected[:5])
            if len(rejected) > 5:
                msg += f"\n---\n({len(rejected) - 5} more invalid inputs omitted)"
            return msg

        path = ctx.ask_code(f"tests-{wrong.name}-r{rnd}-{focus}",
                            prompts.targeted(ctx.p, wrong,
                                             focus if focus in prompts.FOCUS and (focus != "deep" or analysis)
                                             else "general",
                                             ctx.judge.tle_limit(wrong.name), hist, wa_ok,
                                             input_bytes=ctx.judge.max_input(), analysis=analysis),
                            "tests", check, prompts.tests_fix, temperature=temp,
                            max_tokens=long_tokens())
        for t, v in rejected[:3]:
            history.append(f"- INVALID input `{_head(t, 100)}`: {v.strip()[-160:]}")
        for test in dispute_validator(ctx, wrong, list(all_rejected.items())):
            o = ctx.try_break(wrong, test, f"targeted-{focus}-r{rnd}-disputed")
            history.append(f"- the validator was too strict and was fixed; " +
                           _history_line(len(history) + 1, test, o, True)[2:])
        if path is None:
            history.append(f"- round {rnd} ({focus}): could not produce valid tests")
            ctx.save_history(wrong.name, rnd + 1, history, tried)
            continue
        for test in produced:
            if STOP.is_set():
                break
            h = sha1(test)
            if h not in tried_set:
                tried_set.add(h)
                tried.append(h)
            o = ctx.try_break(wrong, test, f"targeted-{focus}-r{rnd}", already_valid=True)
            ref = ctx.judge.expected(test) if o.status == "PASSED" else None  # cached: no extra run
            ctx.event("targeted_test", wrong=wrong.name, sha=h, round=rnd, size=len(test.encode()),
                      status=o.status, verdict=o.verdict, cpu=o.cpu if o.cpu or o.rss else None,
                      reference_cpu=ref.cpu if ref else None, memory_mb=o.rss or None)
            base = baseline(ctx, wrong) if ref is not None else (0.0, 0.0)
            mem = (ctx.p.memory_mb, memory_base(ctx, wrong)) if ref is not None else (0, 0.0)
            history.append(_history_line(len(history) + 1, test, o, ctx.judge.validator is not None, ref,
                                         ctx.judge.tle_limit(wrong.name), base, ctx.judge.max_input(), mem))
            if wrong not in ctx.remaining():
                break
        # Tests written for this wrong solution often break its siblings too (no extra tokens).
        for test in produced:
            for other in ctx.remaining():
                if other is not wrong and not STOP.is_set():
                    ctx.try_break(other, test, f"targeted-{focus}-r{rnd}(for {wrong.name})", already_valid=True)
        ctx.save_history(wrong.name, rnd + 1, history, tried)
