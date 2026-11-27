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
            print(f"LLM {SETTINGS.llm_model} @ {SETTINGS.llm_base_url}: {LLM().ping()!r}")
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
    run_all(_problems(args), run_id=args.run_id, force=args.force, submit=args.submit,
            fresh_assets=args.fresh_assets)


def _print_json(ok_data) -> None:
    ok, data = ok_data
    print(json.dumps(data, ensure_ascii=False, indent=1))
    if not ok:
        sys.exit(1)


def cmd_submit(args) -> None:
    only, pairs = _set(args.only), _set(args.pairs)
    if args.include_unconfirmed and not (only or pairs):
        sys.exit("--include-unconfirmed needs --pairs or --only: check those tests by hand first")
    records = submit_new(include_unconfirmed=args.include_unconfirmed, dry_run=args.dry_run, force=args.force,
                         only=only, pairs=pairs, retry_failed=True)
    if not records and not args.dry_run:
        print("nothing new to submit")
    if any(not r["ok"] for r in records):
        sys.exit(1)


def cmd_reject(args) -> None:
    out = SETTINGS.out_dir
    for pair in args.pair_names:
        pid = pair.rsplit("-", 1)[0]
        moved, head = [], ""
        for ext in (".txt", ".json"):
            src = out / pid / f"{pair}{ext}"
            if src.exists():
                if ext == ".txt":
                    head = src.read_text(encoding="utf-8", errors="replace").strip().replace("\n", " | ")[:100]
                dst = out / pid / "rejected" / f"{pair}-{time.strftime('%Y%m%d-%H%M%S')}{ext}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dst)
                moved.append(dst.name)
        if head:  # the targeted rounds read this: the model looks for another bug instead
            hist = out / pid / "history" / f"{pair}.json"
            try:
                data = (json.loads(hist.read_text(encoding="utf-8")) if hist.exists()
                        else {"round": 0, "history": [], "tried": []})
                data["history"].append(f"- test `{head}` broke it locally but the official judge did NOT accept "
                                       f"it (invalid input or verdict not reproduced): find a different test")
                hist.parent.mkdir(parents=True, exist_ok=True)
                hist.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
        print(f"{pair}: {'archived ' + ', '.join(moved) if moved else 'no stored test'}; the next `run` attacks "
              f"it again and never records an archived test again (invalid input? add --fresh-assets)")


def cmd_verify(args) -> None:
    args.only, args.pairs = args.pid, None
    p = _problems(args)[0]
    wrong = next((w for w in p.wrongs if w.name == args.wrong), None)
    if wrong is None:
        sys.exit(f"no wrong solution {args.wrong} in problem {p.id}")
    judge = Judge(p)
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
    r.add_argument("--submit", action="store_true",
                   help="upload found tests automatically during the run (every SUBMIT_INTERVAL s)")
    r.set_defaults(fn=cmd_run)

    sb = add("submit")
    sb.add_argument("--dry-run", action="store_true")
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
    s.set_defaults(fn=lambda a: print_summary(_problems(a)))

    v = add("verify")
    v.add_argument("pid")
    v.add_argument("wrong")
    v.add_argument("file")
    v.set_defaults(fn=cmd_verify)

    k = add("pack")
    k.add_argument("--dest", default=str(ROOT / "submission.zip"))
    k.add_argument("--include-unconfirmed", action="store_true")
    k.set_defaults(fn=lambda a: pack(Path(a.dest), a.include_unconfirmed, _set(a.only), _set(a.pairs)))

    args = ap.parse_args(argv)
    for name, default in (("problems", str(ROOT / "problems")), ("only", None), ("pairs", None)):
        if not hasattr(args, name):
            setattr(args, name, default)
    args.fn(args)


if __name__ == "__main__":
    main()
