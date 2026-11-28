"""Final-stage output: exactly one test per wrong solution, valid at any moment of a run.

At the final the jury runs the system and takes ONE counter-test per wrong solution from its output. So every
wrong solution gets a file at once and the file is replaced whenever something better turns up:
the best counter-test found (solid before flagged), else the slowest valid test that did not break it (a bet on
TLE), else the longest sample input (valid by definition). Files are named <pair>.in (e.g. 3-2.in), as uploads.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

from .config import SETTINGS
from .judge import max_input_bytes
from .problem import Problem
from .strategies import Found, atomic_write, load_found, load_slow, out_belongs, slow_path

MANIFEST = "manifest.json"
BUSY = object()  # the found test is being rewritten right now: keep the exported file until the next pass


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def pick(p: Problem, pair: str, found: dict[str, Found], out_dir: Path | None):
    """(test bytes, info) for one wrong solution, BUSY, or None when the problem has no usable sample at all.
    `out_dir` None: nothing stored can be used (out/<pid>/ belongs to a different problem)."""
    limit = max_input_bytes(pair)
    f = found.get(pair)
    if f is not None:
        raw = _read(out_dir / p.id / f"{pair}.txt")
        if raw is not None and len(raw) <= limit:
            if f.sha and hashlib.sha1(raw).hexdigest() != f.sha:
                return BUSY
            return raw, {"source": "found", "verdict": f.verdict, "flag": f.flag(), "solid": f.solid,
                         "strategy": f.strategy}
    meta = load_slow(out_dir, pair) if out_dir is not None else None
    if meta is not None and out_dir is not None:
        raw = _read(slow_path(out_dir, pair))
        if raw is not None and len(raw) <= limit:
            return raw, {"source": "slow", "verdict": "TLE bet", "cpu": meta.get("cpu"),
                         "time_limit": meta.get("time_limit")}
    samples = [s.encode() for s, _ in p.samples if s.strip() and len(s.encode()) <= limit]
    if samples:
        return max(samples, key=len), {"source": "sample", "verdict": "-"}
    return None


def _label(info: dict) -> str:
    if info.get("source") == "found":
        return f"{info.get('verdict')}{info.get('flag') or ''}"
    if info.get("source") == "slow":
        return f"TLE bet {info.get('cpu')}s/{info.get('time_limit')}s"
    return str(info.get("source"))


def export(problems: list[Problem], dest: Path, out_dir: Path | None = None, log=print) -> dict[str, dict]:
    """Write <dest>/<pair>.in for every wrong solution of `problems` plus <dest>/manifest.json; returns the
    manifest entries. A file is rewritten only when its content changes (atomically), and every change is logged."""
    out_dir = out_dir or SETTINGS.out_dir
    dest.mkdir(parents=True, exist_ok=True)
    try:
        before = json.loads((dest / MANIFEST).read_text(encoding="utf-8")).get("tests", {})
    except (OSError, ValueError, AttributeError):
        before = {}
    tests: dict[str, dict] = {}
    for p in problems:
        own = out_belongs(out_dir, p)
        found = load_found(out_dir, p.id) if own else {}
        for w in p.wrongs:
            target = dest / f"{w.name}.in"
            old = before.get(w.name) if isinstance(before.get(w.name), dict) else None
            chosen = pick(p, w.name, found, out_dir if own else None)
            if chosen is BUSY and target.exists() and old is not None:
                tests[w.name] = old
                continue
            if chosen is BUSY:  # nothing exported yet: take the next best source now
                chosen = pick(p, w.name, {}, out_dir if own else None)
            if chosen is None:
                tests[w.name] = {"source": "none"}
                if old is None or old.get("source") != "none":
                    log(f"[export] WARNING: no test for {w.name} (no counter-test, no slow test, no sample)")
                continue
            raw, base = chosen  # type: ignore[misc]
            info = {**base, "size": len(raw), "sha1": hashlib.sha1(raw).hexdigest()}
            if _read(target) != raw:
                atomic_write(target, raw)
            if old is None or old.get("sha1") != info["sha1"]:
                log(f"[export] {target.name}: {_label(info)}" + (f" (was {_label(old)})" if old else ""))
            tests[w.name] = info
    merged = {k: v for k, v in before.items() if k not in tests and (dest / f"{k}.in").exists()}
    merged.update(tests)  # pairs of problems outside this run stay listed while their files are there
    atomic_write(dest / MANIFEST, json.dumps({"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "tests": merged},
                                             ensure_ascii=False, indent=1))
    return tests


def describe(tests: dict[str, dict], dest: Path) -> str:
    """One-paragraph summary of an export for the console."""
    kinds = {k: [pair for pair, info in tests.items() if info.get("source") == k]
             for k in ("found", "slow", "sample", "none")}
    solid = sum(1 for pair in kinds["found"] if tests[pair].get("solid"))
    lines = [f"[export] {dest}: {len(tests) - len(kinds['none'])} tests for {len(tests)} wrong solutions "
             f"(one file <pair>.in each): {len(kinds['found'])} counter-tests ({solid} solid), "
             f"{len(kinds['slow'])} TLE bets, {len(kinds['sample'])} samples, {len(kinds['none'])} missing"]
    shaky = [f"{pair} {_label(tests[pair])}" for pair in sorted(tests)
             if tests[pair].get("source") != "found" or not tests[pair].get("solid")]
    if shaky:
        lines.append("[export] not a solid counter-test: " + ", ".join(shaky))
    return "\n".join(lines)


class AutoExporter(threading.Thread):
    """Background thread: keeps the export directory current during a run (the jury may stop the run any time)."""

    def __init__(self, problems: list[Problem], dest: Path, interval: float):
        super().__init__(daemon=True, name="auto-export")
        self.problems, self.dest, self.interval = problems, dest, interval
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def export_now(self, log=lambda m: print(m, flush=True)) -> dict[str, dict] | None:
        with self._lock:
            try:
                return export(self.problems, self.dest, log=log)
            except Exception as exc:  # noqa: BLE001 - never kill the run because of the export
                print(f"[export] error: {exc!r}", flush=True)
                return None

    def run(self) -> None:
        while not self._stop_event.wait(self.interval):
            self.export_now()

    def finish(self) -> dict[str, dict] | None:
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=self.interval + 5)
        tests = self.export_now()
        if tests is not None:
            print(describe(tests, self.dest), flush=True)
        return tests
