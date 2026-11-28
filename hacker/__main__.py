"""CLI:  python3 -m hacker [--only 1,5] [--pairs 3-2,7-5] <command> [...]
(--problems/--only/--pairs may be given before or after the command)

  check                      compile everything, sanity-check samples, ping the LLM
  run                        full pipeline (resumes: already broken pairs are skipped)
  summary                    table of found counter-tests
  verify PID WRONG FILE      judge one test file against one wrong solution (debugging)
  submit                     upload new/improved tests via vendor/client.py (as <pid>-<k>.in / ZIP)
  status ID | progress       official verdicts (passthrough to client.py)
  sync                       fetch the official status of every submission into out/submissions.json
  reject PAIR...             the official judge did not accept these pairs: archive their tests, re-attack
  client ARGS...             any other client.py command, e.g. `client problems` (HACK_SERVER: other server)
  pack                       build submission.zip from out/ without uploading
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from .config import ROOT, SETTINGS, key_warnings
from .judge import Judge
from .llm import LLM, LLMError
from .orchestrator import print_summary, run_all
from .problem import load_problems
from .runner import CompileError
from .submit import client, pack, submit_new, sync_status


def _set(value: str | None) -> set[str] | None:
    return {x.strip() for x in value.split(",") if x.strip()} if value else None


def _problems(args):
    problems = load_problems(Path(args.problems), _set(args.only))
    wanted = _set(args.pairs)
    if wanted:
        for p in problems:
            p.wrongs = [w for w in p.wrongs if w.name in wanted]
        problems = [p for p in problems if p.wrongs]
    if not problems:
        sys.exit("no problems selected")
    return problems


def _warn_keys() -> None:
    for w in key_warnings():
        print(f"WARNING: {w}")


def cmd_check(args) -> None:
    ok = True
    _warn_keys()
    for p in _problems(args):
        try:
            judge = Judge(p)
        except CompileError as exc:
            print(f"[{p.id}] reference does NOT compile: {exc}")
            ok = False
            continue
        sample_ok = []
        for inp, out in p.samples:
            res = judge.expected(inp)
            sample_ok.append("ok" if res.ok and res.stdout.split() == out.split() else f"diff/{res.verdict}")
        print(f"[{p.id}] {p.title!r}: TL {p.time_limit:g}s, ML {p.memory_mb}MiB, wrongs "
              f"{[w.name for w in p.wrongs]}, samples(reference) {sample_ok}")
        for name, note in judge.compile_notes.items():
            print(f"    {name} compiles only with fallback: {note}")
        for name, err in judge.compile_errors.items():
            ok = False
            print(f"    compile error {name}: {err.splitlines()[0] if err else ''}")
    print(f"compiler: {SETTINGS.cxx} {SETTINGS.cxx_flags}; workers {SETTINGS.workers}; TLE factor {SETTINGS.tle_factor}")
    from .scripts import sandbox_description
    print(f"model-written code: {sandbox_description()}")
    if not args.no_llm:
        try:
            llm = LLM()
            print(f"LLM {SETTINGS.llm_model} @ {SETTINGS.llm_base_url}: {llm.ping()!r}")
            print(llm.usage_line())
        except LLMError as exc:
            ok = False
            print(f"LLM not reachable: {exc}")
    sys.exit(0 if ok else 1)


def cmd_run(args) -> None:
    _warn_keys()
    if args.stress_seconds is not None:
        SETTINGS.stress_seconds = args.stress_seconds
    if args.rounds is not None:
        SETTINGS.analysis_rounds = args.rounds
    if args.focus:
        from .strategies import EXTRA_FOCUSES, FOCUS_ORDER
        kinds = [f.strip() for f in args.focus.split(",") if f.strip()]
        unknown = [f for f in kinds if f not in set(FOCUS_ORDER) | set(EXTRA_FOCUSES)]
        if unknown:
            sys.exit(f"unknown --focus {unknown}; known: {sorted(set(FOCUS_ORDER) | set(EXTRA_FOCUSES))}")
        SETTINGS.focus_order = ",".join(kinds)
    run_all(_problems(args), run_id=args.run_id, force=args.force, submit=args.submit,
            fresh_assets=args.fresh_assets)


def _print_json(ok_data) -> None:
    ok, data = ok_data
    print(json.dumps(data, ensure_ascii=False, indent=1))
    if not ok:
        sys.exit(1)


def _load_limits() -> None:
    """Per-pair TLE thresholds and input size limits from the server (no-op offline)."""
    if not SETTINGS.llm_base_url.startswith("mock:"):
        from .submit import refresh_limits
        refresh_limits(log=lambda m: None)


def cmd_submit(args) -> None:
    only, pairs = _set(args.only), _set(args.pairs)
    if (args.watch or args.ignore_pending or args.from_ or args.again_after is not None) and not args.slowest:
        sys.exit("--watch, --again-after, --ignore-pending and --from work only with --slowest")
    _load_limits()
    if args.slowest:
        from .submit import refresh_official, submit_slowest
        if args.watch:
            _watch_slowest(args, pairs)
            return
        refresh_official(log=lambda m: None)  # skip pairs already hacked by anyone in the team
        records = submit_slowest(pairs=pairs, only=only, dry_run=args.dry_run, force=args.force)
        if any(not r["ok"] for r in records):
            sys.exit(1)
        return
    records = submit_new(include_unconfirmed=args.include_unconfirmed or SETTINGS.submit_flagged,
                         dry_run=args.dry_run, force=args.force, force_zip=args.zip,
                         only=only, pairs=pairs, retry_failed=True)
    if not records and not args.dry_run:
        print("nothing new to submit")
    if any(not r["ok"] for r in records):
        sys.exit(1)


def _parse_from(spec: str | None) -> dict[str, str]:
    """'13:00' (every pair) or '9-3=13:00,2-5=13:10' -> {pair or '*': 'HH:MM'}."""
    out: dict[str, str] = {}
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        pair, _, hhmm = part.rpartition("=")
        m = re.fullmatch(r"(\d{1,2}):(\d{2})", hhmm.strip())
        if not m:
            sys.exit(f"--from: expected HH:MM or PAIR=HH:MM, got {part!r}")
        out[pair.strip() or "*"] = f"{int(m.group(1)):02d}:{m.group(2)}"
    return out


def _watch_slowest(args, pairs: set[str] | None) -> None:
    """Every --watch seconds: refresh the official progress and upload the slowest test of each pair that is not
    hacked yet (after its --from time; again only once the previous upload is judged and --again-after old)."""
    import time
    from .strategies import OFFICIAL_HACKED
    from .submit import refresh_official, submit_slowest
    if not pairs:
        sys.exit("--watch needs --pairs, e.g. --pairs 9-3,2-5")
    starts = _parse_from(args.from_)
    again = args.again_after if args.again_after is not None else args.watch
    print(f"[watch] every {args.watch:g}s: slowest tests of {', '.join(sorted(pairs))}"
          + (f" from {', '.join(f'{k}={v}' for k, v in starts.items())}" if starts else "")
          + f"; the same pair again every {again:g}s"
          + ("" if args.ignore_pending else " once the previous upload is judged")
          + (f", at most {args.max_uploads} times" if args.max_uploads > 0 else ", no limit on the count")
          + "; never after HACKED. Ctrl+C stops.", flush=True)
    try:
        while True:
            t0 = time.monotonic()
            try:
                refresh_official(log=lambda m: print(m, flush=True))
            except Exception as exc:  # noqa: BLE001 - keep watching through network errors
                print(f"[watch] progress error: {exc!r}", flush=True)
            left = sorted(p for p in pairs if p not in OFFICIAL_HACKED)
            if not left:
                print("[watch] every pair is hacked, done", flush=True)
                return
            now = time.strftime("%H:%M")
            due = {p for p in left if now >= starts.get(p, starts.get("*", "00:00"))}
            if due:
                try:
                    _load_limits()
                    submit_slowest(pairs=due, dry_run=args.dry_run, again_after=again, max_uploads=args.max_uploads,
                                   quiet=True, wait_judged=not args.ignore_pending,
                                   log=lambda m: print(m, flush=True))
                except Exception as exc:  # noqa: BLE001
                    print(f"[watch] upload error: {exc!r}", flush=True)
            time.sleep(max(0.0, args.watch - (time.monotonic() - t0)))  # keep the period
    except KeyboardInterrupt:
        print("\n[watch] stopped", flush=True)


def cmd_pack(args) -> None:
    _load_limits()
    pack(Path(args.dest), args.include_unconfirmed, _set(args.only), _set(args.pairs))


def cmd_summary(args) -> None:
    _load_limits()
    if not SETTINGS.llm_base_url.startswith("mock:"):
        from .submit import refresh_official
        refresh_official(log=lambda m: None)  # mark pairs counted on the server (e.g. hacked by a teammate)
    print_summary(_problems(args))


def cmd_reject(args) -> None:
    from .strategies import archive_pair
    for pair in args.pair_names:
        moved = archive_pair(SETTINGS.out_dir, pair, "rejected by hand")
        print(f"{pair}: {'archived ' + ', '.join(moved) if moved else 'no stored test'}; the next `run` attacks "
              f"it again and never records an archived test again (invalid input? add --fresh-assets)")


def cmd_verify(args) -> None:
    args.only, args.pairs = args.pid, None
    p = _problems(args)[0]
    wrong = next((w for w in p.wrongs if w.name == args.wrong), None)
    if wrong is None:
        sys.exit(f"no wrong solution {args.wrong} in problem {p.id}")
    judge = Judge(p)
    if not SETTINGS.llm_base_url.startswith("mock:"):
        from .submit import refresh_limits
        refresh_limits(log=lambda m: None)  # the official TLE threshold of the pair, if the server reports it
    print(f"TLE threshold for {wrong.name}: {judge.tle_limit(wrong.name):g}s")
    test = Path(args.file).read_text(encoding="utf-8")
    o = judge.evaluate(wrong, test, already_valid=True)
    if o.broken:
        o = judge.confirm(wrong, test, o)
    risk = judge.platform_risk(wrong, o.verdict) if o.broken else ""
    print(f"{o.status} {o.verdict} confirmed {o.confirmed}/{o.runs}{'  platform risk: ' + risk if risk else ''}"
          f"\n{o.detail}")


def main() -> None:
    argv = sys.argv[1:]
    passthrough: list[str] = []
    if "client" in argv:  # everything after `client` goes to client.py verbatim (even options)
        k = argv.index("client")
        argv, passthrough = argv[:k + 1], argv[k + 1:]

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--problems", default=argparse.SUPPRESS, help="directory with problem folders")
    common.add_argument("--only", default=argparse.SUPPRESS, help="comma-separated problem ids, e.g. 1,5,10")
    common.add_argument("--pairs", default=argparse.SUPPRESS, help="comma-separated wrong solutions, e.g. 3-2,7-5")
    common.add_argument("--not-hacked", default=argparse.SUPPRESS,
                        help="comma-separated pairs to attack and upload as if the server had not counted them")

    ap = argparse.ArgumentParser(prog="python3 -m hacker", description=__doc__, parents=[common],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, **kw):
        return sub.add_parser(name, parents=[common], **kw)

    c = add("check")
    c.add_argument("--no-llm", action="store_true")
    c.set_defaults(fn=cmd_check)

    r = add("run")
    r.add_argument("--force", action="store_true", help="re-attack pairs that are already broken")
    r.add_argument("--fresh-assets", action="store_true",
                   help="ignore cached validator/checker/generators and saved targeted history")
    r.add_argument("--run-id")
    r.add_argument("--stress-seconds", type=float)
    r.add_argument("--rounds", type=int, help="targeted analysis rounds per wrong solution")
    r.add_argument("--focus", help="round kinds for this run, cycled: general, edge, tle, gen, rethink, "
                                   "exhaustive (complete enumeration of small inputs), deep (analysis first)")
    r.add_argument("--submit", action="store_true",
                   help="upload found tests automatically during the run (every SUBMIT_INTERVAL s)")
    r.set_defaults(fn=cmd_run)

    sb = add("submit")
    sb.add_argument("--dry-run", action="store_true")
    sb.add_argument("--zip", action="store_true", help="always upload a ZIP, even for a single test")
    sb.add_argument("--slowest", action="store_true",
                    help="upload the slowest valid test that did not break each pair (out/<pid>/slow/): "
                         "a speculative TLE attempt; --force uploads the same test again")
    sb.add_argument("--watch", type=float, metavar="SECONDS",
                    help="with --slowest: keep checking the official progress every SECONDS and upload again "
                         "until the pair is hacked")
    sb.add_argument("--again-after", type=float, metavar="SECONDS",
                    help="with --watch: upload the same pair again after this many seconds (default: the --watch "
                         "period), normally only once the previous upload is judged")
    sb.add_argument("--ignore-pending", action="store_true",
                    help="with --watch: upload again even while the previous upload is still being judged")
    sb.add_argument("--max-uploads", type=int, default=15, help="with --watch: uploads per pair at most (0 = no limit)")
    sb.add_argument("--from", dest="from_", metavar="HH:MM|PAIR=HH:MM,...",
                    help="with --watch: start uploading at this time, e.g. 9-3=13:00,2-5=13:10")
    sb.add_argument("--force", action="store_true", help="re-send tests even if unchanged (new idempotency key)")
    sb.add_argument("--include-unconfirmed", action="store_true",
                    help="also send flagged tests (requires --pairs or --only)")
    sb.set_defaults(fn=cmd_submit)

    st = add("status")
    st.add_argument("submission_id")
    st.set_defaults(fn=lambda a: _print_json(client("status", a.submission_id)))

    pg = add("progress")
    pg.set_defaults(fn=lambda a: _print_json(client("progress")))

    sy = add("sync")
    sy.set_defaults(fn=lambda a: sync_status())

    rj = add("reject")
    rj.add_argument("pair_names", nargs="+", metavar="PAIR")
    rj.set_defaults(fn=cmd_reject)

    cl = add("client")
    cl.set_defaults(fn=lambda a: _print_json(client(*passthrough)))

    s = add("summary")
    s.set_defaults(fn=cmd_summary)

    v = add("verify")
    v.add_argument("pid")
    v.add_argument("wrong")
    v.add_argument("file")
    v.set_defaults(fn=cmd_verify)

    k = add("pack")
    k.add_argument("--dest", default=str(ROOT / "submission.zip"))
    k.add_argument("--include-unconfirmed", action="store_true")
    k.set_defaults(fn=cmd_pack)

    args = ap.parse_args(argv)
    for name, default in (("problems", str(ROOT / "problems")), ("only", None), ("pairs", None),
                          ("not_hacked", None)):
        if not hasattr(args, name):
            setattr(args, name, default)
    if args.not_hacked:
        from .strategies import IGNORE_OFFICIAL
        IGNORE_OFFICIAL.update(_set(args.not_hacked))
        print(f"[progress] treated as not hacked: {', '.join(sorted(IGNORE_OFFICIAL))}", flush=True)
    args.fn(args)


if __name__ == "__main__":
    main()
