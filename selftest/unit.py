"""Unit tests of the infrastructure (no model, no network except a local fake API on 127.0.0.1).

    python3 selftest/unit.py            # exit code 0 = all passed

Each test reproduces a failure mode found in the code review (see docs in README, "Самопроверка").
"""
from __future__ import annotations

import http.server
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hacker.config import SETTINGS, parse_dotenv_line  # noqa: E402
from hacker.judge import tokens_equal  # noqa: E402
from hacker.llm import LLM, LLMError, LLMUnavailable, extract_json, extract_python, json_bool  # noqa: E402
from hacker.problem import Solution  # noqa: E402
from hacker.runner import COMPILE_NOTES, executable, run_cmd  # noqa: E402
from hacker.scripts import ScriptError, call  # noqa: E402
from hacker.strategies import Found, _answer_mutants, _input_mutants  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="hacker-unit-"))
SETTINGS.build_dir = TMP / "build"
SETTINGS.runs_dir = TMP / "runs"  # the LLM client counts earlier runs' usage: never the real logs here
TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


def eq(a, b, msg=""):
    assert a == b, f"{msg} expected {b!r}, got {a!r}"


# ----------------------------------------------------------------------------- comparison and parsing

@test
def deep_hypothesis_handoff():
    from hacker.strategies import _deep_plan

    rows = [{"kind": "output", "claim": "Observe the printed result."},
            {"kind": "time", "claim": "Compare processing cost at several sizes."}]
    # The last complete hypothesis used to disappear after the first 8000 characters.
    response = '{"hypotheses":[' + json.dumps(rows[0]) + ',' + ' ' * 8100 + json.dumps(rows[1]) + ']}'
    eq(_deep_plan(response), rows)


def _deep_prompt_table(messages):
    table = messages[-1]["content"].split("## Hypothesis table\n", 1)[1]
    return json.loads(table.split("\n\n## Task", 1)[0])


def _check_deep_generation_dispatch(interrupt: bool):
    from types import SimpleNamespace
    from unittest.mock import patch

    from hacker.judge import Judge
    from hacker.problem import load_problem
    from hacker.strategies import STOP, Context, targeted

    problem = load_problem(ROOT / "selftest/problems/t2")
    wrong = problem.wrongs[0]
    plan = [{"kind": "output", "claim": "Inspect the selected index."},
            {"kind": "output", "claim": "Inspect the treatment of the final element."}]
    requests = []
    interrupt_on_second = interrupt
    profile = "query profile: visits=12"

    def chat(messages, *, kind, **kwargs):
        nonlocal interrupt_on_second
        if kind.startswith("analysis-"):
            assert not requests, "resume must keep the original plan"
            return json.dumps({"hypotheses": plan})
        table = _deep_prompt_table(messages)
        eq(len(table), 1, "each generation request carries one hypothesis")
        index = table[0]["hypothesis_id"]
        requests.append((index, table[0]["claim"]))
        if index == 2:
            assert profile in messages[-1]["content"]
        if index == 2 and interrupt_on_second:
            interrupt_on_second = False
            STOP.set()
            raise LLMUnavailable("interrupted by user")
        # An extra label in the first answer must not mark the next hypothesis covered.
        labels = [1, 2] if index == 1 else [2]
        rows = [{"input": "2\n2 1\n", "scale": "single", "hypothesis_id": label} for label in labels]
        return "def tests():\n    return " + repr(rows)

    root = TMP / ("hypothesis-resume" if interrupt else "one-hypothesis")
    work = root / "before"
    ctx = Context(problem, Judge(problem), SimpleNamespace(chat=chat), work, root / "out")
    evaluate = ctx.judge.evaluate

    def evaluate_with_profile(*args, **kwargs):
        outcome = evaluate(*args, **kwargs)
        outcome.profile = profile
        return outcome

    STOP.clear()
    try:
        with patch.multiple(SETTINGS, focus_order="deep", analysis_rounds=1, repair_attempts=0):
            with patch.object(ctx.judge, "evaluate", evaluate_with_profile):
                targeted(ctx, wrong)
            if interrupt:
                eq(ctx.load_history(wrong.name)["round"], 0)
                STOP.clear()
                ctx = Context(problem, Judge(problem), SimpleNamespace(chat=chat), root / "after", root / "out")
                targeted(ctx, wrong)
        expected = [(i, row["claim"]) for i, row in enumerate(plan, 1)]
        eq(requests, expected + expected[-1:] if interrupt else expected)
        logs = [work / "events.jsonl"]
        if interrupt:
            logs.append(ctx.work / "events.jsonl")
        events = [json.loads(line) for log in logs for line in log.read_text().splitlines()]
        eq(sum(e["event"] == "deep_input" for e in events), 1, "reuse the result of an identical input")
        eq([e["hypothesis"] for e in events if e["event"] == "deep_test"], [1, 2])
        eq([e["profile"] for e in events if e["event"] == "deep_test"], [profile, profile])
    finally:
        STOP.clear()


@test
def deep_generation_sends_one_hypothesis_per_request():
    _check_deep_generation_dispatch(interrupt=False)


@test
def deep_generation_reuses_results_after_resume():
    _check_deep_generation_dispatch(interrupt=True)


@test
def partial_deep_batch():
    import shutil
    import subprocess

    root = TMP / "partial"
    problem = root / "problems/t2"
    problem.mkdir(parents=True)
    for name in ("statement.md", "t2-correct.py"):
        shutil.copy(ROOT / "selftest/problems/t2" / name, problem / name)
    (problem / "t2-1.py").write_text(
        "n=int(input()); a=list(map(int,input().split()))\n"
        "print(1 if a==[1,9,2] else a.index(max(a))+1)\n")
    mock = root / "mock/t2"
    shutil.copytree(ROOT / "selftest/mock/t2", mock)
    plan = [{"kind": "time", "claim": "Measure scan cost."}]
    (mock / "analysis.md").write_text(json.dumps({"hypotheses": plan}))
    rows = [{"input": "3\n1 9 2\n", "scale": "small", "hypothesis_id": 1},
            {"input": "3\n1 9 2\n", "scale": "intermediate", "hypothesis_id": 1},
            {"input": "0\n", "scale": "large", "hypothesis_id": 1}]
    (mock / "tests.md").write_text("def tests():\n    return " + repr(rows))
    env = dict(os.environ, LLM_BASE_URL="mock:" + str(root / "mock"), OUT_DIR=str(root / "out"),
               RUNS_DIR=str(root / "runs"), BUILD_DIR=str(root / "build"), CONFIRM_RUNS="3")
    subprocess.run([sys.executable, "-m", "hacker", "run", "--problems", str(root / "problems"),
                    "--focus", "deep", "--rounds", "1", "--stress-seconds", "0", "--run-id", "check"],
                   cwd=ROOT, env=env, check=True, capture_output=True, timeout=90)
    meta = json.loads((root / "out/t2/t2-1.json").read_text())
    eq((meta["verdict"], meta["confirmed"], meta["runs"]), ("WA", 3, 3))
    events = [json.loads(line) for line in (root / "runs/check/t2/events.jsonl").read_text().splitlines()]
    eq(sum(e["event"] == "deep_input" for e in events), 1, "one evaluation before normal confirmations")
    eq(sum(e["event"] == "deep_invalid" for e in events), 1)
    eq([e["scale"] for e in events if e["event"] == "deep_test"], ["small"])


def _resume_deep_round(partial: bool, *, interrupted: bool = True):
    from types import SimpleNamespace
    from unittest.mock import patch

    from hacker.judge import Judge
    from hacker.llm import Reply
    from hacker.problem import load_problem
    from hacker.strategies import STOP, Context, targeted

    scenario = "partial" if partial else "empty" if interrupted else "unavailable"
    root = TMP / f"deep-resume-{scenario}"
    problem_dir = root / "resume"
    problem_dir.mkdir(parents=True)
    (problem_dir / "statement.md").write_text("# Identity\nRead and print one positive integer.\n")
    (problem_dir / "resume-correct.py").write_text("print(int(input()))\n")
    (problem_dir / "resume-1.py").write_text("print(input().strip())\n")
    problem = load_problem(problem_dir)
    wrong = problem.wrongs[0]
    claim = "Measure the execution cost at three integer sizes."
    plan = {"hypotheses": [{"kind": "time", "claim": claim}]}
    cases = [{"hypothesis_id": 1, "scale": scale, "size": size, "input": f"{value}\n"}
             for scale, size, value in (("small", "1 digit", 1), ("intermediate", "2 digits", 12),
                                        ("large", "3 digits", 123))]

    def reply(rows):
        return Reply.make(f"```python\ndef tests():\n    return {rows!r}\n```", "stop")

    calls = []

    def pause(messages, *, kind, **kwargs):
        calls.append(kind)
        if kind.startswith("analysis-"):
            return Reply.make(json.dumps(plan), "stop")
        if partial and calls.count(kind) == 1:
            return reply(cases[:1])
        if interrupted:
            STOP.set()
        raise LLMUnavailable("interrupted by user" if interrupted else "model quota exhausted")

    def resume(messages, *, kind, **kwargs):
        calls.append(kind)
        assert kind.startswith("tests-"), "resuming generation must reuse the saved analysis"
        table = _deep_prompt_table(messages)
        eq(table[0]["claim"], claim)
        eq(table[0]["cases"], ["intermediate", "large"] if partial else ["small", "intermediate", "large"])
        return reply(cases)

    def context(work, chat):
        return Context(problem, Judge(problem), SimpleNamespace(chat=chat), root / work, root / "out")

    def events(work):
        return [json.loads(line) for line in (root / work / "events.jsonl").read_text().splitlines()]

    STOP.clear()
    try:
        with patch.multiple(SETTINGS, focus_order="deep", analysis_rounds=1, repair_attempts=2):
            before = context("before", pause)
            targeted(before, wrong)
            eq(sum(e["event"] == "deep_input" for e in events("before")), int(partial))
            eq(before.load_history(wrong.name)["round"], 0, "interrupted generation keeps its round")

            STOP.clear()
            calls.clear()
            after = context("after", resume)
            with patch.object(SETTINGS, "focus_order", "exhaustive,deep"):
                targeted(after, wrong)
            eq(len(calls), 1, "the completed batch requires just one generation request")
            resumed = events("after")
            eq(sum(e["event"] == "deep_input" for e in resumed), 3 - int(partial))
            eq([e["missing"] for e in resumed if e["event"] == "deep_batch"], [[]])
            eq(after.load_history(wrong.name)["round"], 1, "completed generation advances the round")
    finally:
        STOP.clear()


@test
def interrupted_deep_generation_resumes_saved_plan():
    _resume_deep_round(partial=False)


@test
def interrupted_deep_generation_resumes_missing_cases():
    _resume_deep_round(partial=True)


@test
def unavailable_deep_generation_resumes_saved_plan():
    _resume_deep_round(partial=False, interrupted=False)


@test
def invalid_deep_analysis_during_stop_keeps_round():
    from types import SimpleNamespace
    from unittest.mock import patch

    from hacker.judge import Judge
    from hacker.problem import load_problem
    from hacker.strategies import STOP, Context, targeted

    problem = load_problem(ROOT / "selftest/problems/t2")
    wrong = problem.wrongs[0]
    calls = []

    def chat(messages, *, kind, **kwargs):
        calls.append(kind)
        if len(calls) == 2:
            STOP.set()
        return '{}'

    ctx = Context(problem, Judge(problem), SimpleNamespace(chat=chat), TMP / "stop-analysis", TMP / "stop-out")
    STOP.clear()
    try:
        with patch.multiple(SETTINGS, focus_order="deep", analysis_rounds=1):
            targeted(ctx, wrong)
        eq(calls, [f"analysis-{wrong.name}-r0"] * 2)
        eq(ctx.load_history(wrong.name)["round"], 0)
    finally:
        STOP.clear()


def _check_targeted_round_review(review_failure: str | None):
    from types import SimpleNamespace
    from unittest.mock import patch

    from hacker.judge import Judge
    from hacker.problem import load_problem
    from hacker.strategies import STOP, Context, targeted

    problem = load_problem(ROOT / "selftest/problems/t2")
    wrong = problem.wrongs[0]
    correction = "Compare the same input shape at two different sizes."
    kinds = []

    def chat(messages, *, kind, **kwargs):
        kinds.append(kind)
        content = messages[-1]["content"]
        if kind.startswith("review-"):
            assert "did NOT break it" in content
            assert "1 repeated input" in content
            if review_failure == "transport":
                raise LLMError("review temporarily unavailable")
            if review_failure == "malformed":
                return r'{"corrections":["\ud800"]}'
            return json.dumps({"corrections": [correction]})
        if kind.endswith("r0-general"):
            return "def tests():\n    return ['2\\n2 1\\n', '2\\n2 1\\n']"
        assert kind.endswith("r1-edge"), kind
        eq(correction in content, review_failure is None, "pass review advice to the next search prompt")
        return "def tests():\n    return ['2\\n3 1\\n']"

    root = TMP / f"review-{review_failure or 'round'}"
    ctx = Context(problem, Judge(problem), SimpleNamespace(chat=chat), root / "work", root / "out")
    STOP.clear()
    try:
        with patch.multiple(SETTINGS, focus_order="general,edge", analysis_rounds=2):
            targeted(ctx, wrong)
        eq(kinds, [f"tests-{wrong.name}-r0-general", f"review-{wrong.name}-r0", f"tests-{wrong.name}-r1-edge"])
        saved = ctx.load_history(wrong.name)
        eq(saved["round"], 2)
        eq(any(correction in item for item in saved["history"]), review_failure is None)
    finally:
        STOP.clear()


@test
def targeted_round_review_improves_the_next_prompt():
    _check_targeted_round_review(review_failure=None)


@test
def targeted_round_continues_after_review_error():
    _check_targeted_round_review(review_failure="transport")


@test
def targeted_round_continues_after_malformed_review():
    _check_targeted_round_review(review_failure="malformed")


@test
def tokens_comparison():
    assert tokens_equal("0.5", "0.5000001")
    assert not tokens_equal("0.5", "nan") and not tokens_equal("0.5", "-nan") and not tokens_equal("12.25", "NaN")
    assert not tokens_equal("1", "1.0") and not tokens_equal("100000", "1e+05")
    assert tokens_equal("3", "3.000000", allow_float=True)
    assert not tokens_equal("333333333333333333", "3.333333333333333e+17", allow_float=False)
    assert tokens_equal("YES", "yes") and not tokens_equal("abc", "ABC")


@test
def json_parsing():
    eq(extract_json('For the sample\n```\n2\n```\n```json\n{"unique": true}\n```'), {"unique": True})
    eq(json_bool('The statement mentions $a_{i}$. {"unique": false, "reason": "any"}', "unique"), False)
    eq(json_bool('{"unique": "false"}', "unique"), False)
    eq(json_bool('{"unique": false, "reason": "multiple answ', "unique"), False)  # truncated reply
    eq(json_bool("I am not sure about {2}.", "unique"), None)
    eq(json_bool('draft {"acceptable": true}\nfinal answer:\n{"acceptable": false}', "acceptable"), False)


@test
def python_extraction():
    variants = [
        "1. Code:\n   ```python\n   def gen(rng, size):\n       return '1'\n   ```\n",
        "```python\r\ndef gen(rng, size):\r\n    return '1'\r\n```\r\n",
        "```python\ndef gen(rng, size):\n    return '1'\n",
        "``` python\ndef gen(rng, size):\n    return '1'\n```",
        "```python gen.py\ndef gen(rng, size):\n    return '1'\n```",
        "Here is the code:\ndef gen(rng, size):\n    return '1'\n",
        "```python\ndef gen(rng, size):\n    return (\n```\nfixed:\n```python\ndef gen(rng, size):\n    return '1'\n```",
    ]
    for v in variants:
        code = extract_python(v, "gen")
        assert code is not None, v
        compile(code, "x", "exec")


@test
def truncated_python_assets_use_compact_retry():
    from types import SimpleNamespace
    from unittest.mock import patch

    from hacker.llm import Reply
    from hacker.strategies import Context, SoftError

    prompt = "Explain your reasoning before giving the Python function."
    complete = "def helper():\n    return 42\n"
    reasoning = "Keep the constant 42."

    def run(first_reply, explicit_cap, check, finish_reason="length"):
        calls = []

        def chat(messages, *, max_tokens, **kwargs):
            calls.append((messages, max_tokens))
            if len(calls) == 1:
                return Reply.make(first_reply, finish_reason)
            return Reply.make(f"```python\n{complete}```", "stop")

        work = TMP / "truncated-asset"
        ctx = Context(SimpleNamespace(id="unit"), None, SimpleNamespace(chat=chat), work, TMP)
        with patch.multiple(SETTINGS, repair_attempts=1, llm_max_tokens=100, llm_long_max_tokens=300):
            path = ctx.ask_code("helper", prompt, "helper", check, lambda err: f"Fix: {err}",
                                max_tokens=explicit_cap)
        assert path is not None
        eq(path.read_text(encoding="utf-8"), complete)
        return calls

    def check(path):
        code = path.read_text(encoding="utf-8")
        try:
            compile(code, str(path), "exec")
        except SyntaxError:
            raise AssertionError("The incomplete module reached the checker")
        return None if code == complete else "helper must return 42"

    cases = [
        (reasoning, None, 300, reasoning),
        (reasoning + "\n```python\ndef helper():\n    return (", 150, 300, reasoning),
        (reasoning + "\n```python\ndef helper():\n    return 0\n", 500, 500, "helper must return 42"),
    ]
    for reply, explicit_cap, retry_cap, feedback in cases:
        first, second = run(reply, explicit_cap, check)
        eq(first[1], explicit_cap)
        eq(second[1], retry_cap)
        assert "only" in second[0][0]["content"].lower()
        assert "overrides" in second[0][0]["content"].lower()
        eq(second[0][0]["role"], "system")
        assert prompt in second[0][1]["content"] and feedback in second[0][1]["content"]

    for reply in (f"```python\n{complete}", f"Example:\n```text\n42\n```\n```python\n{complete}"):
        eq(len(run(reply, None, check)), 1)

    draft = "def helper():\n    return 0\n"
    _, second = run(draft, None, check, finish_reason="stop")
    eq(second[1], None)
    assert "Fix: helper must return 42" in second[0][1]["content"]

    def probe(path):
        return SoftError("Confirm the earlier result.") if path.read_text(encoding="utf-8") == draft else None

    _, second = run(f"```python\n{draft}", None, probe)
    assert draft in second[0][1]["content"] and "Confirm the earlier result." in second[0][1]["content"]


@test
def dotenv_lines():
    eq(parse_dotenv_line("export HACK_TOKEN=abc"), ("HACK_TOKEN", "abc"))
    eq(parse_dotenv_line("LLM_TIMEOUT=600  # seconds"), ("LLM_TIMEOUT", "600"))
    eq(parse_dotenv_line('X="a # b"  # c'), ("X", "a # b"))
    eq(parse_dotenv_line("# comment"), None)


@test
def mutants_and_ranking():
    muts = _input_mutants("5\n-1 2 3 -10 4\n")
    assert "5\n-1 2 3 -10\n" in muts and "0\n" in muts and "0\n0 0 0 0 0\n" in muts, muts
    am = _answer_mutants("3\n1 2 3\n")
    import re
    assert "4\n1 2 3\n" in am and all(re.sub(r"\S+", "x", m) == "x\nx x x\n" for m in am), am  # layout kept
    base = dict(problem="p", wrong="p-1", verdict="WA", strategy="s", detail="", confirmed=3, runs=3,
                validated=True, size=100, found_at=1.0)
    solid = Found(**base)
    assert solid.solid and Found(**dict(base, size=10)).better_than(solid)
    assert not Found(**dict(base, validated=False, size=1)).better_than(solid)
    assert not Found(**dict(base, platform_risk="x", size=1)).better_than(solid)
    unval_old = Found(**dict(base, validated=False))
    assert not Found(**dict(base, validated=False, size=1)).better_than(unval_old)  # keep the earlier one
    eq(Found.from_dict(dict(base, unknown_field=1)).size, 100)
    from hacker.strategies import load_rejected, sha1
    rej = TMP / "out-rej" / "x" / "rejected"
    rej.mkdir(parents=True)
    (rej / "x-1-1.json").write_text(json.dumps({"wrong": "x-1", "sha": "abc"}))
    (rej / "x-2-1.json").write_text(json.dumps({"wrong": "x-2"}))  # old record without sha: use the .txt
    (rej / "x-2-1.txt").write_text("1\n")
    eq(load_rejected(TMP / "out-rej", "x"), {"x-1": {"abc"}, "x-2": {sha1("1\n")}}, "rejected tests")


# ----------------------------------------------------------------------------- running solutions

def _cpp(name: str, code: str) -> Solution:
    path = TMP / f"{name}.cpp"
    path.write_text(code)
    return Solution(name, path, "cpp")


@test
def runner_verdicts():
    flood = _cpp("flood", "#include <cstdio>\nint main(){static char b[65536];for(;;)fwrite(b,1,65536,stdout);}")
    hog = _cpp("hog", "#include <vector>\nint main(){std::vector<char*> v;for(;;){char*p=new char[1<<20];"
                      "for(int i=0;i<(1<<20);i+=4096)p[i]=1;v.push_back(p);}}")
    rec = _cpp("rec", "#include <cstdio>\nint f(int d){volatile long long a[24];a[0]=d;return d?f(d-1)+(int)(a[0]&1):0;}"
                      "int main(){int n;scanf(\"%d\",&n);printf(\"%d\\n\",f(n));}")
    eq(run_cmd(executable(flood), "", cpu_limit=2.0).verdict, "OLE", "flood")
    eq(run_cmd(executable(hog), "", cpu_limit=2.0, memory_mb=256).verdict, "MLE", "hog")
    eq(run_cmd(executable(rec), "1000000\n", cpu_limit=2.0, memory_mb=512).verdict, "OK", "deep recursion")
    eq(run_cmd([sys.executable, "-c", "while True: pass"], "", cpu_limit=1.0).verdict, "TLE", "busy loop")
    eq(run_cmd(["/bin/sleep", "10"], "", cpu_limit=0.5).verdict, "WALL", "sleep")
    eq(run_cmd([sys.executable, "-c", "import sys; sys.exit(3)"], "", cpu_limit=1.0).verdict, "RE", "exit 3")
    r = run_cmd(["/bin/cat"], "hello\n", cpu_limit=1.0)
    eq((r.verdict, r.stdout), ("OK", "hello\n"), "cat")


@test
def slowest_tests():
    from types import SimpleNamespace
    from hacker import strategies, submit
    from hacker.judge import Outcome
    saved = SETTINGS.out_dir
    SETTINGS.out_dir = out = TMP / "out-slow"
    try:
        ref = SimpleNamespace(ok=True, cpu=0.1)
        alone = {"2\n": 1.5, "3\n": 1.1, "5\n": 1.8, "6\n": 1.3, "7\n": 1.7, "8\n": 1.2}

        def context():
            ctx = strategies.Context.__new__(strategies.Context)
            ctx.p, ctx.out, ctx._lock, ctx._slow = SimpleNamespace(id="s9", time_limit=2.0), out, threading.Lock(), {}
            ctx._slow_lock, ctx._slow_measures = threading.Lock(), {}
            ctx.judge = SimpleNamespace(expected=lambda t: ref, validate=lambda ts: [None] * len(ts),
                                        validator=object())
            ctx.event = lambda *a, **k: None
            ctx._alone_cpu = lambda w, t: alone.get(t, 0.0)  # "measured alone on the machine"
            return ctx

        ctx, w = context(), SimpleNamespace(name="s9-1")
        ctx.note_slow(w, "1\n", Outcome("PASSED", cpu=0.5), "t")  # under half of the time limit: not kept
        assert strategies.load_slow(out, "s9-1") is None
        ctx.note_slow(w, "2\n", Outcome("PASSED", cpu=1.5), "t")
        ctx.note_slow(w, "3\n", Outcome("PASSED", cpu=1.2), "t")                  # faster: the slower one stays
        ctx.note_slow(w, "4\n", Outcome("BROKEN", "WA", cpu=1.9, confirmed=1), "t")  # a real break is no candidate
        ref.cpu = 1.5
        ctx.note_slow(w, "5\n", Outcome("PASSED", cpu=1.9), "t")                  # the reference is slow too
        ref.cpu = 0.1
        context().note_slow(w, "6\n", Outcome("PASSED", cpu=1.4), "t")            # a new run reads the best from disk
        eq((strategies.slow_path(out, "s9-1").read_text(), strategies.load_slow(out, "s9-1")["cpu"]), ("2\n", 1.5),
           "the slowest valid non-breaking test is kept")
        context().note_slow(w, "7\n", Outcome("BROKEN", "TLE", cpu=1.7, confirmed=0), "t")  # unconfirmed TLE: slow
        eq(strategies.slow_path(out, "s9-1").read_text(), "7\n", "an unconfirmed TLE replaces a faster candidate")
        context().note_slow(w, "8\n", Outcome("PASSED", cpu=1.95), "t")  # slower under load, faster alone: no
        eq((strategies.slow_path(out, "s9-1").read_text(), strategies.load_slow(out, "s9-1")["cpu"]), ("7\n", 1.7),
           "candidates are compared by the time measured alone")
        msgs: list[str] = []
        submit.submit_slowest(pairs={"s9-1"}, dry_run=True, log=msgs.append)
        assert any("would upload" in m and "s9-1.in" in m for m in msgs), msgs
    finally:
        SETTINGS.out_dir = saved


@test
def slowest_watch_uploads():
    from hacker import strategies, submit
    saved = SETTINGS.out_dir, submit.client
    SETTINGS.out_dir = out = TMP / "out-watch"
    keys: list[str] = []

    def fake_client(*args, timeout=120):
        if args[0] == "submit":
            keys.append(str(args[3]))
            return True, {"submission_id": f"00000000-0000-4000-8000-{len(keys):012d}"}
        return True, {}

    def age():  # pretend the last upload happened two minutes ago
        st = submit.load_state()
        st["slow"]["w9-1"]["ts"] -= 120
        submit._save_state(st)
        return st["slow"]["w9-1"]

    try:
        submit.client = fake_client
        path = strategies.slow_path(out, "w9-1")
        path.parent.mkdir(parents=True)
        path.write_text("5\n")
        strategies.OFFICIAL_HACKED.discard("w9-1")
        submit.LAST_PROGRESS.clear()

        def run():
            return len(submit.submit_slowest(pairs={"w9-1"}, again_after=60, max_uploads=3, quiet=True,
                                             log=lambda m: None))

        eq(run(), 1, "first upload")
        eq(run(), 0, "not again within again_after")
        submit.LAST_PROGRESS.update(pending_submissions=[age()["submission"]])
        eq(run(), 0, "not while the previous upload is being judged")
        submit.LAST_PROGRESS.clear()
        eq(run(), 1, "again once judged and old enough")
        assert keys[0] != keys[1], "a repeated upload needs a new idempotency key"
        age()
        eq(run(), 1, "third upload")
        age()
        eq(run(), 0, "at most max_uploads")
        submit.LAST_PROGRESS.update(pending_submissions=[age()["submission"]])
        eq(len(submit.submit_slowest(pairs={"w9-1"}, again_after=60, max_uploads=0, quiet=True, wait_judged=False,
                                     log=lambda m: None)), 1, "no limit, even while judged when asked")
        st = submit.load_state()
        st["slow"]["w9-1"].update(count=0, capped=False)
        submit._save_state(st)
        strategies.OFFICIAL_HACKED.add("w9-1")
        eq(run(), 0, "never after HACKED")
    finally:
        SETTINGS.out_dir, submit.client = saved
        strategies.OFFICIAL_HACKED.discard("w9-1")
        submit.LAST_PROGRESS.clear()


@test
def slow_test_set_aside():
    """A kept slow test the current validator rejects leaves the upload namespace with its meta, and only the
    canonical <pair>.in of a pair is ever uploaded (older versions left <pair>.invalid-HHMMSS.in behind)."""
    from types import SimpleNamespace
    from hacker import prompts, strategies, submit
    saved = SETTINGS.out_dir, SETTINGS.py_int_max_str_digits
    SETTINGS.out_dir = out = TMP / "out-aside"
    try:
        path = strategies.slow_path(out, "a9-1")
        path.parent.mkdir(parents=True)
        path.write_text("7\n")
        path.with_suffix(".json").write_text('{"cpu": 1.5, "cpu_alone": 1.5, "time_limit": 2.0}')
        (path.parent / "a9-1.invalid-101010.in").write_text("8\n")  # left by an older version
        ctx = strategies.Context.__new__(strategies.Context)
        ctx.p, ctx.out, ctx._slow, ctx._slow_lock = SimpleNamespace(id="a9", time_limit=2.0), out, {}, threading.Lock()
        ctx.judge = SimpleNamespace(validate=lambda ts: ["n is out of range"] * len(ts), validator=object())
        ctx.event, ctx.log = (lambda *a, **k: None), (lambda m: None)
        eq(ctx._slow_state(SimpleNamespace(name="a9-1")), [0.0, 0.0], "an invalid kept test is forgotten")
        assert not path.exists() and strategies.load_slow(out, "a9-1") is None
        assert not list(path.parent.glob("*.json")), "the meta goes with the test"
        msgs: list[str] = []
        submit.submit_slowest(dry_run=True, log=msgs.append)
        assert not any("would upload" in m for m in msgs), msgs
        SETTINGS.py_int_max_str_digits = "0"
        assert not prompts._int_limit_active()
        SETTINGS.py_int_max_str_digits = "5000"
        assert prompts._int_limit_active(), "any value but 0 keeps a digit limit"
    finally:
        SETTINGS.out_dir, SETTINGS.py_int_max_str_digits = saved


@test
def test_size_limit():
    from hacker.judge import size_error
    assert size_error("5\n" + "1 " * 1000) is None
    err = size_error("9" * (SETTINGS.max_test_bytes + 1))
    assert err and "at most" in err, err


@test
def python_big_ints():
    sol = TMP / "bigint.py"
    sol.write_text("import os, sys\nn = int(input())\nprint(len(str(n * 2)))\n"
                   "print(sys.dont_write_bytecode, os.environ.get('LANG'))\n")
    r = run_cmd(executable(Solution("bigint", sol, "py")), "9" * 6000 + "\n", cpu_limit=2.0)
    eq((r.verdict, r.stdout.splitlines()), ("OK", ["6001", "True C.UTF-8"]), "contest Python flags and environment")


@test
def compile_fallbacks():
    target = _cpp("target", '#pragma GCC target("selftest-unsupported-target")\n#include <bits/stdc++.h>\n'
                            "int main(){long long a,b;std::cin>>a>>b;std::cout<<a+b<<\"\\n\";}")
    c20 = _cpp("c20", "#include <bits/stdc++.h>\nint main(){std::map<int,int> m;m[1]=2;"
                      "std::cout<<m.contains(1)<<std::popcount(7u)<<\"\\n\";}")
    eq(run_cmd(executable(target), "3 4\n", cpu_limit=1.0).stdout, "7\n", "unsupported target pragma")
    eq(run_cmd(executable(c20), "", cpu_limit=1.0).stdout, "13\n", "c++20")
    eq(COMPILE_NOTES.get("target"), "without-target-pragma")
    eq(COMPILE_NOTES.get("c20"), "gnu++20")


# ----------------------------------------------------------------------------- helper driver

@test
def validator_rejection_feedback():
    from hacker.judge import validator_failed
    from hacker.strategies import _why

    mod = TMP / "rejection-messages.py"
    mod.write_text(
        "def validate(inp):\n"
        "    if inp == 'wrong count': raise AssertionError('expected 2 cases, got 1')\n"
        "    if inp == 'bad number': raise ValueError('case length is not an integer')\n"
        "    if inp == 'returned rejection': return 'array is empty'\n"
        "    if inp == 'reserved prefix': return 'VALIDATOR_FAILED: missing case'\n"
        "    if inp == 'bug': return missing_name\n")
    items = call(mod, "validate", {"tests": ["wrong count", "bad number", "returned rejection", "bug", "reserved prefix"]})
    reasons = ["expected 2 cases, got 1", "case length is not an integer", "array is empty"]
    assert all(it.error.endswith(reason) and "\n" not in it.error for it, reason in zip(items, reasons))
    assert all(not it.infra for it in items[:3])
    assert "in validate" in items[3].error and "NameError" in items[3].error
    assert items[4].error.endswith("missing case") and not validator_failed(items[4].error)
    eq(_why("invalid input:\n1\nvalidator: Traceback\nAssertionError: wrong count"), "invalid inputs")
    eq(_why("size tiny: invalid input:\n1\nvalidator: Traceback\nValueError: bad number"), "invalid inputs")


@test
def helper_driver():
    mod = TMP / "helper.py"
    mod.write_text(
        "from __future__ import annotations\nimport random\nfrom dataclasses import dataclass\n"
        "print('module level noise')\n"
        "@dataclass\nclass P:\n    x: int\n"
        "def gen(rng, size):\n"
        "    print('debug')\n"
        "    if size == 'hang':\n        while True: pass\n"
        "    if size == 'bytes': return b'2\\n1 2\\n'\n"
        "    if size == 'nested': return [[2], [1, 2]]\n"
        "    return str(random.randint(1, 10**9))\n"
        "def validate(inp):\n"
        "    if inp.startswith('deep'):\n"
        "        def f(d): return 0 if d == 0 else 1 + f(d - 1)\n"
        "        f(200000); return\n"
        "    if inp.startswith('false'): return False\n"
        "    assert int(inp.split()[0]) >= 1\n"
        "def tests():\n    return '3\\n1 2 3\\n'\n")
    items = call(mod, "gen", {"jobs": [[1, "tiny"], [2, "tiny"], [1, "bytes"], [1, "nested"]]})
    eq([i.value for i in items[2:]], ["2\n1 2\n", "2\n1 2\n"], "bytes/nested")
    assert items[0].value != items[1].value, "global random must be reseeded per job"
    t0 = time.monotonic()
    items = call(mod, "gen", {"jobs": [[1, "hang"], [2, "tiny"]]}, job_seconds=1.0)
    assert items[0].infra and items[1].value and time.monotonic() - t0 < 10, items
    v = call(mod, "validate", {"tests": ["0\n", "3\n", "false\n", "deep\n", "abc"]})
    eq([(i.error is None, i.infra) for i in v], [(False, False), (True, False), (False, False), (True, False),
                                                 (False, False)], "validate")
    eq([i.value for i in call(mod, "tests")], ["3\n1 2 3\n"], "tests() returning a str")
    # A bare `except:` swallows the injected JobTimeout: the job is still over its limit, never a verdict.
    swallow = TMP / "swallow.py"
    swallow.write_text(
        "def check(inp, expected, got):\n"
        "    if got == expected: return True\n"
        "    try:\n        x = 0\n        while True: x += 1\n    except:\n        return False\n"
        "def validate(inp):\n"
        "    try:\n        x = 0\n        while True: x += 1\n    except:\n        raise AssertionError('invalid')\n")
    c = call(swallow, "check", {"cases": [{"inp": "1", "expected": "1", "got": "1"},
                                          {"inp": "1", "expected": "1", "got": "2"}]}, job_seconds=0.5)
    eq([(i.value, i.infra) for i in c], [(True, False), (None, True)], "swallowed timeout in check")
    eq([i.infra for i in call(swallow, "validate", {"tests": ["x"]}, job_seconds=0.5)], [True],
       "swallowed timeout in validate")
    # A job stuck in C code that holds the GIL: only that job is lost, the rest of the batch is kept/re-run.
    stuck = TMP / "stuck.py"
    stuck.write_text("import re\ndef validate(inp):\n    if inp.startswith('re'):\n"
                     "        re.fullmatch(r'(\\d+ ?)+', '1' * 40 + 'x')\n    assert int(inp.split()[0]) >= 1\n")
    t0 = time.monotonic()
    v = call(stuck, "validate", {"tests": ["3\n", "re\n", "0\n", "5\n"], "hard_extra": 1.0}, job_seconds=0.5,
             budget=30)
    eq([(i.error is None, i.infra) for i in v], [(True, False), (False, True), (False, False), (True, False)],
       "GIL-holding job")
    assert time.monotonic() - t0 < 10, time.monotonic() - t0
    bad = TMP / "bad.py"
    bad.write_text("def validate(inp:\n    pass\n")
    try:
        call(bad, "validate", {"tests": ["x"]})
        raise AssertionError("syntax error not reported")
    except ScriptError as exc:
        assert "import failed" in str(exc)


@test
def isolation_of_foreign_code():
    from hacker.scripts import sandbox_prefix
    os.environ["HACK_TOKEN"] = "unit-test-secret"
    try:
        probe = TMP / "probe.py"
        outside = ROOT / "selftest" / ".sandbox-probe"
        probe.write_text(
            "import os, socket\n"
            "def tests():\n"
            "    out = [os.environ.get('HACK_TOKEN', 'no-token')]\n"
            "    try:\n        socket.create_connection(('1.1.1.1', 80), timeout=3).close(); out.append('net')\n"
            "    except OSError:\n        out.append('no-net')\n"
            f"    try:\n        open({str(outside)!r}, 'w').close(); out.append('write')\n"
            "    except OSError:\n        out.append('no-write')\n"
            f"    try:\n        open({str(ROOT / 'README.md')!r}).read(); out.append('read')\n"
            "    except OSError:\n        out.append('no-read')\n"
            "    try:\n        open(os.path.join(os.path.dirname(__file__), '_driver.py'), 'a').close(); out.append('tamper')\n"
            "    except OSError:\n        out.append('no-tamper')\n"
            "    return out\n")
        got = [i.value.strip() for i in call(probe, "tests")]
        eq(got[0], "no-token", "model-written code must not see the team key")
        from hacker.scripts import sandbox_kind
        if sandbox_kind() in ("sandbox-exec", "bwrap"):
            eq(got[1:], ["no-net", "no-write", "no-read", "no-tamper"],
               "sandbox (network, writes, project files, trusted copies)")
        elif sandbox_prefix():
            eq(got[1], "no-net", "network namespace")
        else:
            print("      (no sandbox on this machine: only the environment is checked)")
        # a tampered copy (possible when no sandbox exists) is replaced by the original before the next call
        from hacker.scripts import _driver_path
        drv = _driver_path()
        drv.chmod(0o644)
        drv.write_text("raise SystemExit('tampered')\n")
        eq([i.value.strip() for i in call(probe, "tests")][0], "no-token", "driver restored before the call")
        r = run_cmd(["/usr/bin/env"], "", cpu_limit=1.0)
        assert "unit-test-secret" not in r.stdout, "solutions must not see the team key"
    finally:
        os.environ.pop("HACK_TOKEN", None)
        (ROOT / "selftest" / ".sandbox-probe").unlink(missing_ok=True)


# ----------------------------------------------------------------------------- submission helpers

@test
def submission_packaging():
    from hacker import submit
    SETTINGS.out_dir = TMP / "out"
    meta = dict(problem="u1", verdict="TLE", strategy="s", detail="", confirmed=3, runs=3, validated=True,
                found_at=1.0)
    big = ("1000000000 " * 3000).encode()
    for pair, data, extra in (("u1-1", big, {}), ("u1-2", b"2\n1 2\n", {"confirmed": 1}), ("u2-3", b"5\n", {})):
        d = SETTINGS.out_dir / pair.split("-")[0]
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{pair}.txt").write_bytes(data)
        import hashlib
        (d / f"{pair}.json").write_text(json.dumps(dict(meta, wrong=pair, size=len(data),
                                                        sha=hashlib.sha1(data).hexdigest(), **extra)))
    eq([i["pair"] for i in submit.collect()], ["u1-1", "u2-3"], "solid only")
    eq([i["pair"] for i in submit.collect(True, only={"u1"})], ["u1-1", "u1-2"], "filter by problem")
    eq([i["pair"] for i in submit.collect(True, pairs={"u1-2"})], ["u1-2"], "filter by pair")
    old = SETTINGS.submit_max_bytes, SETTINGS.submit_max_unzipped
    try:
        two = submit.collect()
        up1, _ = submit._build_uploads(two, TMP / "up")
        up2, _ = submit._build_uploads(two, TMP / "up")
        assert len(up1) == 1 and up1[0][0].suffix == ".zip", up1
        eq(up1[0][2], up2[0][2], "deterministic zip")
        SETTINGS.submit_max_unzipped = 20_000  # the 33 KB test alone exceeds the unpacked-size limit
        groups, too_large = submit._groups(two, SETTINGS.submit_max_bytes, log=lambda m: None)
        eq(([g["pair"] for grp in groups for g in grp], [t["pair"] for t in too_large]), (["u2-3"], ["u1-1"]),
           "ZIP unpacked-size limit")
        eq(submit._key(up1[0][0].name, up1[0][2]), submit._key(up2[0][0].name, up2[0][2]), "stable idempotency key")
        assert submit._key("3-1.in", b"1\n") != submit._key("7-2.in", b"1\n"), "key must include the file name"
        import uuid as _uuid
        eq(_uuid.UUID(submit._key("3-1.in", b"1\n")).version, 4, "well-formed UUIDv4 key")
    finally:
        SETTINGS.submit_max_bytes, SETTINGS.submit_max_unzipped = old
    assert submit.is_transient({"error": {"code": "CLIENT_ERROR", "returncode": 1}})
    limited = {"error": {"code": "RATE_LIMITED", "message": "Между посылками команды должно пройти 30 секунд. "
                                                             "Повторите через 21 сек."}}
    assert submit.is_transient(limited) and not submit.about_test(limited)
    eq(submit._retry_delay(limited, 0), 22.0, "wait as long as the server asks")
    assert not submit.is_transient({"error": {"code": "CLIENT_ERROR", "returncode": 2}})
    assert submit.is_transient({"error": {"code": "HTTP_ERROR", "http_status": 504}})
    assert not submit.is_transient({"error": {"code": "HTTP_ERROR", "http_status": 400}})
    # client.py passes a JSON error body through without http_status: such answers must not retire a test
    for resp in ({"error": {"code": "RATE_LIMITED", "message": "Too many submissions, retry later"}},
                 {"error": {"code": "UNAVAILABLE", "message": "Service temporarily unavailable"}},
                 {"error": {"code": "STAGE_NOT_ACTIVE", "message": "Submissions are paused"}},
                 {"detail": "Invalid token"}, {"error": {"code": "NO_CLIENT", "message": "x"}},
                 {"error": {"code": "CLIENT_ERROR", "returncode": 2, "message": "Set HACK_TOKEN"}}):
        assert not submit.about_test(resp), resp
    assert submit.about_test({"error": {"code": "INVALID_FILE_NAME", "message": "unknown problem 99"}})
    assert submit.about_test({"error": {"code": "HTTP_ERROR", "http_status": 400}})


@test
def official_progress_skip():
    from hacker import submit, strategies
    fake = {"pending_submissions": [], "results": {"1-1": "HACKED", "1-2": [], "2-4": "HACKED"}}
    orig = submit.client
    submit.client = lambda *a, **k: (True, fake)
    try:
        eq(submit.refresh_official(log=lambda m: None), {"1-1", "2-4"}, "HACKED pairs")
        assert {"1-1", "2-4"} <= strategies.OFFICIAL_HACKED and "1-2" not in strategies.OFFICIAL_HACKED
        submit.client = lambda *a, **k: (False, {"error": {"code": "CONNECTION_ERROR"}})
        eq(submit.refresh_official(log=lambda m: None), None, "progress unavailable")
        # a submitted test that was checked but did not hack the pair: archived, the pair is open again
        import hashlib
        SETTINGS.out_dir = TMP / "out-official"
        d = SETTINGS.out_dir / "u3"
        d.mkdir(parents=True)
        raw = b"3\n1 2 3\n"
        sha = hashlib.sha1(raw).hexdigest()
        (d / "u3-1.txt").write_bytes(raw)
        (d / "u3-1.json").write_text(json.dumps({"problem": "u3", "wrong": "u3-1", "verdict": "WA", "sha": sha}))
        old_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 900))
        submit._save_state({"pairs": {"u3-1": {"sha": sha, "submission": "sub_x1", "time": old_time}},
                            "submissions": [], "failures": {}, "too_large": {}, "status": {}})
        fake2 = {"pending_submissions": [], "results": {"u3-1": [], "u3-2": "HACKED"}}
        submit.client = lambda *a, **k: (True, fake2)
        eq(submit.refresh_official(log=lambda m: None), {"u3-2"}, "hacked pairs")
        assert not (d / "u3-1.txt").exists() and list((d / "rejected").glob("u3-1-*.txt")), "test archived"
        assert sha in strategies.OFFICIAL_REJECTED.get("u3-1", set()), "pair open again"
        assert submit.load_state()["pairs"]["u3-1"]["official_failed"] is True
        assert strategies.official_wa_mismatch(d), "a rejected WA asks for a checker on this problem"
    finally:
        submit.client = orig
        strategies.OFFICIAL_HACKED.clear()
        strategies.OFFICIAL_REJECTED.clear()


# ----------------------------------------------------------------------------- LLM client vs a fake API

class _FakeAPI:
    def __init__(self):
        self.plan: list = []
        self.requests = 0
        api = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                api.requests += 1
                step = api.plan.pop(0) if api.plan else ("ok", "default")
                if step[0] == "incomplete":
                    self.send_response(200)
                    self.send_header("Content-Length", "5000")
                    self.end_headers()
                    self.wfile.write(b'{"choices": [')
                    self.wfile.flush()
                    self.close_connection = True
                    return
                if step[0] == "ok":
                    body = {"choices": [{"message": {"content": step[1]}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": step[2] if len(step) > 2 else 10,
                                      "completion_tokens": step[3] if len(step) > 3 else 5}}
                    code, headers = 200, {}
                    if len(step) > 4:
                        time.sleep(step[4])
                elif step[0] == "json":
                    code, body, headers = 200, step[1], {}
                else:
                    _, code, body, headers = step
                raw = json.dumps(body).encode()
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        SETTINGS.llm_base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        SETTINGS.llm_api_key = "test-key"
        SETTINGS.llm_timeout = 5

    def run(self, plan, log_dir=None, **kw):
        self.plan, self.requests = list(plan), 0
        llm = LLM(log_dir)
        llm.backoff_scale = 0.001
        try:
            return llm, llm.chat([{"role": "user", "content": "hi"}], kind="t", **kw), None
        except LLMError as exc:
            return llm, None, exc


@test
def llm_client_errors():
    api = _FakeAPI()
    log_dir = TMP / "retry-log"
    llm, reply, err = api.run([("incomplete",), ("ok", "hello")], log_dir=log_dir)
    eq((reply, api.requests), ("hello", 2), "IncompleteRead is retried")
    journal = (log_dir / "dialogue.log").read_text(encoding="utf-8")
    assert journal.index("HTTP attempt=1") < journal.index("IncompleteRead") < journal.index("HTTP attempt=2")
    assert "elapsed=" in journal.split("IncompleteRead")[0]
    llm, reply, err = api.run([("status", 504, {"error": "gateway"}, {})] * 6)
    assert isinstance(err, LLMError) and api.requests == 2, (err, api.requests)  # at most 2 charged failures
    llm, reply, err = api.run([("status", 429, {"detail": "Rate limit exceeded: 10 per 1 minute"}, {"Retry-After": "0"}),
                               ("ok", "after rate limit")])
    eq((reply, llm.disabled), ("after rate limit", None), "rate limit is not fatal")
    t0 = time.monotonic()
    llm, reply, err = api.run([("status", 503, {"detail": "API paused"}, {"Retry-After": "1"}), ("ok", "resumed")])
    eq((reply, llm.disabled), ("resumed", None), "pause is waited out")
    assert time.monotonic() - t0 >= 0.9
    llm, reply, err = api.run([("json", {"choices": None}), ("ok", "fine")])
    eq(reply, "fine", "malformed response is retried")
    llm, reply, err = api.run([("status", 400, {"error": "maximum context length exceeded"}, {})])
    assert isinstance(err, LLMError) and "too long" in str(err) and api.requests == 1
    llm, reply, err = api.run([("status", 401, {"error": "bad key"}, {})])
    assert isinstance(err, LLMUnavailable) and llm.disabled
    try:
        llm.chat([{"role": "user", "content": "x"}], kind="t")
        raise AssertionError("a disabled client must refuse")
    except LLMUnavailable:
        pass


@test
def llm_server_quota_and_stage_limits():
    api = _FakeAPI()
    t0 = time.monotonic()
    llm, reply, err = api.run([("status", 429, {"detail": "Token limit exceeded for this hour"}, {"Retry-After": "1"}),
                               ("ok", "after the hourly limit")])
    eq((reply, llm.disabled, api.requests), ("after the hourly limit", None, 2), "retry after server hourly limit")
    assert time.monotonic() - t0 >= 0.9, "the retry must honor the server's Retry-After delay"
    old_retry = SETTINGS.llm_retry_429
    SETTINGS.llm_retry_429 = 0.3
    try:
        t0 = time.monotonic()
        llm, reply, err = api.run([("status", 429, {"error": {"code": "insufficient_quota"}}, {}),
                                   ("ok", "quota is back")])
        eq((reply, llm.disabled), ("quota is back", None), "429 without Retry-After")
        assert time.monotonic() - t0 < 5, "retried after LLM_RETRY_429, not after a minute"
    finally:
        SETTINGS.llm_retry_429 = old_retry
    old_stage = SETTINGS.llm_output_per_stage
    SETTINGS.llm_output_per_stage = 1000
    try:
        llm, reply, err = api.run([("ok", "never sent")], max_tokens=2000)
        assert isinstance(err, LLMUnavailable) and llm.disabled and "stage" in llm.disabled, err
        assert api.requests == 0
    finally:
        SETTINGS.llm_output_per_stage = old_stage


@test
def llm_token_budget():
    api = _FakeAPI()
    old = SETTINGS.llm_token_budget
    SETTINGS.llm_token_budget = 2500
    try:
        api.plan = [("ok", "x", 1000, 200, 0.3)] * 12
        api.requests = 0
        llm = LLM()
        results = []

        def worker():
            try:
                results.append(llm.chat([{"role": "user", "content": "hi"}], kind="t", max_tokens=1000))
            except LLMError:
                pass
        ths = [threading.Thread(target=worker) for _ in range(8)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        assert llm.total_tokens <= 2500, (llm.total_tokens, len(results))
    finally:
        SETTINGS.llm_token_budget = old


def _offline_stress(batches):
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    from hacker import strategies
    from hacker.scripts import Item

    calls = []
    tested = []
    ctx = Mock()
    ctx.remaining.return_value = [Solution("example", Path("example.py"), "py")]
    ctx.judge.validate.side_effect = lambda batch: [
        "invalid" if test == "invalid" else "VALIDATOR_FAILED: unavailable" if test == "unknown" else None
        for test in batch
    ]
    ctx.judge.expected.side_effect = lambda test: tested.append(test) or SimpleNamespace(ok=True)
    ctx.judge.judge_many.return_value = [SimpleNamespace(broken=False)]

    def generate(_path, mode, payload, **_kwargs):
        eq(mode, "gen")
        size = payload["jobs"][0][1]
        calls.append(size)
        return [item if isinstance(item, Item) else Item(item) for item in next(batches[size], ())]

    clock = SimpleNamespace(monotonic=lambda: len(calls))
    with patch.object(strategies, "call", generate), patch.object(strategies, "time", clock), \
            patch.object(strategies, "SIZE_SCHEDULE", list(batches)):
        stats = strategies.stress(ctx, Path("unused.py"), "offline", 80, with_enum=False)
    return stats, calls, tested, ctx


@test
def stress_retires_duplicate_sizes_independently():
    from itertools import chain, repeat
    from unittest.mock import call as mock_call

    stats, calls, tested, ctx = _offline_stress({
        "tiny": repeat(["tiny"]),
        "small": chain((["small-1"], ["small-2"], ["small-3"]), repeat(["small-3"])),
    })
    eq(stats["stop"], "duplicate saturation")
    eq(calls, ["tiny", "small"] * 9 + ["small"] * 2)
    eq(tested, ["tiny", "small-1", "small-2", "small-3"])
    eq((stats["dupes"], stats["duplicate_only_batches"], stats["saturated_sizes"]), (16, 16, ["tiny", "small"]))
    for size in ("tiny", "small"):
        assert mock_call("stress_size_saturated", label="offline", size=size,
                         consecutive_batches=8) in ctx.event.call_args_list


@test
def stress_duplicate_streak_resets_on_nonqualifying_batches():
    from itertools import chain, repeat

    from hacker.scripts import Item

    for interruption in ([], ["invalid"], ["unknown"], ["first", Item(None, "generator error", infra=True)]):
        stats, _, tested, _ = _offline_stress({
            "tiny": chain((["invalid", "unknown", "first"],), repeat(["first"], 7),
                          (interruption, ["first"], ["second"]), repeat(["second"])),
        })
        eq(tested, ["first", "second"], str(interruption))
        eq((stats["invalid"], stats["unverifiable"]), (1, 1))
        eq(stats["stop"], "duplicate saturation")
        eq(stats["duplicate_only_batches"], 16)


@test
def stress_reports_mixed_generator_exhaustion():
    from itertools import repeat

    from hacker.scripts import Item

    stats, _, _, _ = _offline_stress({
        "tiny": repeat(["tiny"]),
        "small": iter(([Item(None, "generator error", infra=True)],)),
    })
    eq(stats["stop"], "generator exhausted")
    eq((stats["gen_errors"], stats["saturated_sizes"]), (1, ["tiny"]))


def main() -> int:
    failed = 0
    for fn in TESTS:
        t0 = time.monotonic()
        try:
            fn()
            print(f"ok    {fn.__name__} ({time.monotonic() - t0:.1f}s)")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}\n{traceback.format_exc()}")
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} unit tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
