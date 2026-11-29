"""Pipeline for one problem and for the whole problem set."""
from __future__ import annotations

import atexit
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import SETTINGS
from .judge import Judge
from .llm import LLM
from .problem import Problem
from .strategies import (STOP, Context, build_checker, build_generator, build_validator, claim_out, load_found,
                         load_slow, maybe_repair_validator, maybe_tighten_validator, revalidate_found, samples,
                         stress, targeted)

__all__ = ["load_found", "solve_problem", "run_all", "run_final", "summary", "print_summary"]


def _guard(ctx: Context, stage: str, fn, *args):
    """Run one stage; a crash is logged and the pipeline goes on with the next stage."""
    if STOP.is_set():
        return None
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        ctx.event("crash", stage=stage, trace=tb[-3000:])
        ctx.log(f"stage {stage!r} crashed (continuing):\n{tb}")
        return None


def solve_problem(p: Problem, llm: LLM, run_dir: Path, out_dir: Path, force: bool,
                  fresh_assets: bool = False) -> Context | None:
    t0 = time.monotonic()
    try:  # out/<pid>/ of a different problem with the same id (e.g. the online stage's) must not be reused
        claim_out(out_dir, p, log=lambda m: print(m, flush=True))
    except OSError as exc:
        print(f"[{p.id}] cannot prepare {out_dir / p.id}: {exc}", flush=True)
        return None
    try:
        judge = Judge(p)
    except Exception as exc:  # noqa: BLE001 - reference solution does not compile
        print(f"[{p.id}] cannot prepare reference solution: {exc}", flush=True)
        return None
    ctx = Context(p, judge, llm, run_dir / p.id, out_dir, force=force, fresh_assets=fresh_assets)
    ctx.event("problem_start")
    for name, note in judge.compile_notes.items():
        ctx.event("compile_fallback", solution=name, attempt=note)
        ctx.log(f"{name} compiled only with fallback: {note}")
    for name, err in judge.compile_errors.items():
        ctx.event("compile_error", wrong=name, error=err[:1500])
        ctx.log(f"compile error in {name} (skipped)")
    # Records of earlier runs are always loaded: a new candidate replaces one only if it is better.
    ctx.found.update(load_found(out_dir, p.id))
    if not ctx.remaining():
        ctx.log("all wrong solutions already broken, skipping (use --force to redo)")
        return ctx
    ctx.log(f"start: {p.title!r}, TL {p.time_limit:g}s, {len(p.samples)} samples, "
            f"targets {[w.name for w in ctx.remaining()]}")

    _guard(ctx, "validator", build_validator, ctx)
    _guard(ctx, "validator-official", maybe_tighten_validator, ctx)  # before any search: INVALID_TEST verdicts
    ctx.validator_settled = True  # an unvalidated find counts as done only after this attempt (never at startup)
    _guard(ctx, "output-kind", judge.detect_output_kind)
    _guard(ctx, "checker", build_checker, ctx)  # must exist before any WA verdict (multi-answer problems)
    ctx.checker_settled = True
    _guard(ctx, "revalidate", revalidate_found, ctx)
    _guard(ctx, "samples", samples, ctx)
    for w in ctx.remaining():  # a kept slow test must still pass the current validator (and get its time alone)
        _guard(ctx, f"slow {w.name}", ctx.slow_candidate, w)
    if ctx.remaining():
        gen = _guard(ctx, "gen-random", build_generator, ctx, "random", "gen-random", None, True)
        _guard(ctx, "stress", stress, ctx, gen, "stress", SETTINGS.stress_seconds)
    _guard(ctx, "validator-repair", maybe_repair_validator, ctx)
    if judge.validator is None and not llm.disabled and (
            ctx.remaining() or any(not f.validated for f in ctx.found.values())):
        if _guard(ctx, "validator-retry", build_validator, ctx):
            _guard(ctx, "revalidate", revalidate_found, ctx)
    rem = ctx.remaining()
    if rem and not STOP.is_set():
        with ThreadPoolExecutor(max_workers=len(rem)) as pool:
            list(pool.map(lambda w: _guard(ctx, f"targeted {w.name}", targeted, ctx, w), rem))
    if ctx.remaining() and not STOP.is_set():
        gen = _guard(ctx, "gen-edge", build_generator, ctx, "edge", "gen-edge", None, True)
        _guard(ctx, "stress-edge", stress, ctx, gen, "stress-edge", SETTINGS.stress_seconds)
    with ctx._slow_lock:  # check the kept slow tests again with the validator this run ended with
        ctx._slow.clear()
    for w in ctx.remaining():  # a kept slow test measured under load gets its time alone on the machine
        _guard(ctx, f"slow {w.name}", ctx.slow_candidate, w)
    left = [w.name for w in ctx.remaining()]
    for w in ctx.remaining():
        meta = load_slow(SETTINGS.out_dir, w.name)
        if meta:
            ctx.log(f"slowest test that did not break {w.name}: {meta.get('cpu')}s alone on this machine "
                    f"(TL {meta.get('time_limit')}s, {meta.get('size')} bytes) -> submit --slowest --pairs {w.name}")
    ctx.event("problem_done", seconds=round(time.monotonic() - t0, 1), broken=sorted(ctx.found), remaining=left,
              validator_failures=judge.validator_failures, checker_inconsistent=judge.checker_inconsistent)
    ctx.log(f"done in {time.monotonic() - t0:.0f}s, remaining: {left}")
    return ctx


def run_all(problems: list[Problem], run_id: str | None = None, force: bool = False,
            submit: bool = False, fresh_assets: bool = False, deadline: float | None = None,
            use_official: bool = True) -> Path:
    """`deadline` (time.monotonic()): from then on no new model requests and every stage winds down;
    `use_official=False`: attack pairs the server already counts as hacked too (the final needs a test for each)."""
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    run_dir = SETTINGS.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM(log_dir=run_dir / "llm")
    STOP.clear()
    timer = None
    if deadline is not None:
        def time_is_up() -> None:
            print("[run] time budget is over: no new model requests, stages stop at their next check", flush=True)
            STOP.set()
            llm.stop("time budget is over")
        timer = threading.Timer(max(0.0, deadline - time.monotonic()), time_is_up)
        timer.daemon = True
        timer.start()
    from .scripts import sandbox_description
    print(f"[run] model-written code: {sandbox_description()}", flush=True)
    if not SETTINGS.llm_base_url.startswith("mock:"):
        print(llm.usage_line(), flush=True)
        if not force and use_official:  # pairs a teammate (or an earlier run) already got counted cost nothing more
            from .submit import refresh_official
            hacked = refresh_official(log=lambda m: None)
            print("[progress] " + (f"officially hacked, skipped: {', '.join(sorted(hacked)) or 'none'}"
                                   if hacked is not None else "unavailable: nothing is skipped"), flush=True)
        from .submit import refresh_limits
        limits = refresh_limits(log=lambda m: None)
        if limits is None:
            print(f"[limits] unavailable from the server: TLE above TL x {SETTINGS.tle_factor:g}", flush=True)
        else:
            own = {w.name for p in problems for w in p.wrongs}
            shown = sorted(f"{pair} {th:g}s" for pair, (_, th) in limits.items() if pair in own)
            print(f"[limits] TLE thresholds from the server: {', '.join(shown) or 'none for these problems'}",
                  flush=True)
    submitter = None
    if submit:
        from .submit import AutoSubmitter
        submitter = AutoSubmitter(SETTINGS.submit_interval, include_unconfirmed=SETTINGS.submit_flagged)
        submitter.start()
    t0 = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=SETTINGS.problem_workers)
    interrupted = False
    try:
        futures = [pool.submit(solve_problem, p, llm, run_dir, SETTINGS.out_dir, force, fresh_assets)
                   for p in problems]
        for f in futures:
            f.result()
    except KeyboardInterrupt:
        interrupted = True
        print("\n[run] interrupted: no new LLM requests; requests in flight finish, then the run stops "
              "(Ctrl+C again to abort immediately)", flush=True)
        STOP.set()
        llm.stop("interrupted by user")
        pool.shutdown(wait=False, cancel_futures=True)
    finally:
        if timer is not None:
            timer.cancel()
        try:
            if submitter is not None:
                submitter.finish()  # final flush of everything found
        finally:
            stats = {"run_id": run_id, "seconds": round(time.monotonic() - t0, 1), "interrupted": interrupted,
                     **llm.stats(), "model": SETTINGS.llm_model, "summary": summary(problems)}
            try:
                (run_dir / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                                      encoding="utf-8")
            except OSError:
                pass
    if interrupted:
        print_summary(problems)
        try:
            pool.shutdown(wait=True)  # stages notice STOP at their next check
        except KeyboardInterrupt:
            print("[run] aborted", flush=True)
            os._exit(130)
        raise SystemExit(130)
    pool.shutdown(wait=True)
    print_summary(problems)
    print(f"\nrun {run_id}: {stats['seconds']}s, {llm.calls} LLM calls "
          f"({llm.prompt_tokens}+{llm.completion_tokens} tokens), logs in {run_dir}")
    if llm.disabled:
        print(f"WARNING: LLM was disabled during the run: {llm.disabled}")
    return run_dir


def run_final(problems: list[Problem], dest: Path, time_budget: float | None = None, grace: float = 60.0,
              quick_pass: bool = True, interval: float = 30.0, run_id: str | None = None,
              fresh_assets: bool = False) -> None:
    """The final: exactly one test per wrong solution in `dest`, written at once (samples) and kept current while
    the pipeline runs. A quick pass over every problem first (validator, samples, stress; no analysis rounds), so
    no problem waits for the analysis of another, then the full pipeline. After `time_budget` seconds no new model
    requests are sent; `grace` seconds later the tests are written and the process exits even if a model request
    is still in flight."""
    from .export import AutoExporter
    deadline = time.monotonic() + time_budget if time_budget else None
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    exporter = AutoExporter(problems, dest, interval)
    first = exporter.export_now(log=lambda m: None) or {}
    print(f"[final] {sum(1 for t in first.values() if t.get('source') != 'none')} tests for {len(first)} wrong "
          f"solutions in {dest} from the start, kept current every {interval:g}s"
          + (f"; time budget {time_budget:g}s, then {grace:g}s to wind down" if deadline else ""), flush=True)
    exporter.start()
    watchdog = None
    if deadline is not None:
        def hard_stop() -> None:
            print("[final] wind-down time is over: writing the tests and exiting", flush=True)
            exporter.finish()
            try:
                print_summary(problems)
            except Exception:  # noqa: BLE001
                pass
            atexit._run_exitfuncs()  # temporary directories of model-written code
            sys.stdout.flush()  # os._exit skips the buffers (a file is block-buffered)
            sys.stderr.flush()
            os._exit(0)  # a model request may still be in flight: do not wait for it
        watchdog = threading.Timer(max(0.0, deadline + grace - time.monotonic()), hard_stop)
        watchdog.daemon = True
        watchdog.start()
    rounds = SETTINGS.analysis_rounds
    try:
        if quick_pass and rounds > 0:
            print("[final] pass 1/2: validator, samples and stress for every problem", flush=True)
            SETTINGS.analysis_rounds = 0
            try:
                run_all(problems, run_id=f"{run_id}-quick", fresh_assets=fresh_assets, deadline=deadline,
                        use_official=False)
            finally:
                SETTINGS.analysis_rounds = rounds
            fresh_assets = False  # the full pass reuses the validator and generators the quick pass verified
        if deadline is None or time.monotonic() < deadline:
            if quick_pass and rounds > 0:
                print("[final] pass 2/2: the full pipeline for the pairs still open", flush=True)
            run_all(problems, run_id=run_id, fresh_assets=fresh_assets, deadline=deadline, use_official=False)
    finally:
        if watchdog is not None:
            watchdog.cancel()
        exporter.finish()


def run_budgeted(problems: list[Problem], time_budget: float, grace: float = 60.0, submit: bool = True,
                 quick_pass: bool = True, run_id: str | None = None, fresh_assets: bool = False,
                 force: bool = False) -> None:
    """A run that must end within a fixed time (the closed testing: 30 minutes for all problems). A quick pass over
    every problem first (validator, samples, stress: the cheap counter-tests, uploaded at once), then the full
    pipeline. After `time_budget` seconds no new model requests are sent, every stage stops at its next check and
    everything found is uploaded; at `time_budget + grace` the process uploads what it can and exits regardless."""
    deadline = time.monotonic() + time_budget
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    print(f"[budget] {time_budget:g}s for {len(problems)} problem(s), then up to {grace:g}s to upload and exit",
          flush=True)

    def hard_stop() -> None:
        print("[budget] wind-down time is over: uploading what was found and exiting", flush=True)
        if submit:
            from .submit import submit_new
            flush = threading.Thread(target=lambda: submit_new(SETTINGS.submit_flagged), daemon=True)
            flush.start()
            flush.join(timeout=max(5.0, min(45.0, grace / 2)))
        try:
            print_summary(problems)
        except Exception:  # noqa: BLE001
            pass
        atexit._run_exitfuncs()  # temporary directories of model-written code
        sys.stdout.flush()  # os._exit skips the buffers (a file is block-buffered)
        sys.stderr.flush()
        os._exit(0)  # a model request may still be in flight: do not wait for it

    watchdog = threading.Timer(time_budget + grace, hard_stop)
    watchdog.daemon = True
    watchdog.start()
    rounds = SETTINGS.analysis_rounds
    try:
        if quick_pass and rounds > 0:
            print("[budget] pass 1/2: validator, samples and stress for every problem", flush=True)
            SETTINGS.analysis_rounds = 0
            try:
                run_all(problems, run_id=f"{run_id}-quick", force=force, submit=submit, fresh_assets=fresh_assets,
                        deadline=deadline)
            finally:
                SETTINGS.analysis_rounds = rounds
            fresh_assets = False  # the full pass reuses the validator and generators the quick pass verified
        if time.monotonic() < deadline:
            if quick_pass and rounds > 0:
                print("[budget] pass 2/2: the full pipeline for the pairs still open", flush=True)
            run_all(problems, run_id=run_id, force=force, submit=submit, fresh_assets=fresh_assets, deadline=deadline)
    finally:
        watchdog.cancel()


def summary(problems: list[Problem]) -> dict[str, dict[str, str]]:
    from .strategies import OFFICIAL_HACKED
    table: dict[str, dict[str, str]] = {}
    for p in problems:
        found = load_found(SETTINGS.out_dir, p.id)
        table[p.id] = {w.name: (f"{found[w.name].verdict}{found[w.name].flag()}" if w.name in found
                                else "H" if w.name in OFFICIAL_HACKED else "-")
                       for w in p.wrongs}
    return table


def print_summary(problems: list[Problem]) -> None:
    table = summary(problems)
    cells = [v for r in table.values() for v in r.values()]
    solid = sum(1 for v in cells if v not in ("-", "H") and v[-1:].isupper())
    team = sum(1 for v in cells if v == "H")
    width = max((len(r) for r in table.values()), default=5)
    print("\nproblem | " + " | ".join(f"#{k:<4}" for k in range(1, width + 1)))
    for pid, row in table.items():
        print(f"{pid:>7} | " + " | ".join(f"{v:<5}" for v in row.values()))
    print(f"broken: {solid}/{len(cells)} solid" + (f", {team} hacked by the team elsewhere (H)"
                                                                       if team else "")
          + f" — tests in {SETTINGS.out_dir}")
    print("flags: > larger than MAX_TEST_BYTES (not uploaded, search goes on), ? unvalidated/not reproducible, "
          "~ platform-dependent (check on x86-64 Linux), "
          "! model says the output is acceptable, u answer uniqueness unknown, H counted on the server (teammate); "
          + ("flagged finds are auto-submitted too (no penalty for a failed hack)" if SETTINGS.submit_flagged
             else "only solid finds are auto-submitted (SUBMIT_FLAGGED=0)"))
    from .strategies import load_slow
    slow = []
    for pid, row in table.items():
        for pair, cell in row.items():
            meta = load_slow(SETTINGS.out_dir, pair) if (cell == "-" or cell.endswith(">")) else None
            if meta:
                slow.append(f"{pair} {meta.get('cpu')}s (TL {meta.get('time_limit')}s)")
    if slow:
        print("slowest tests that did not break (upload: python3 -m hacker submit --slowest --pairs ...): "
              + ", ".join(slow))
