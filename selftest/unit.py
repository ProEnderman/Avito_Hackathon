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
    sol.write_text("n = int(input())\nprint(len(str(n * 2)))\n")
    r = run_cmd(executable(Solution("bigint", sol, "py")), "9" * 6000 + "\n", cpu_limit=2.0)
    eq((r.verdict, r.stdout.strip()), ("OK", "6001"), "6000-digit integers like on the judge (no 4300-digit limit)")


@test
def compile_fallbacks():
    avx = _cpp("avx", '#pragma GCC target("avx2,bmi,popcnt")\n#include <bits/stdc++.h>\n'
                      "int main(){long long a,b;std::cin>>a>>b;std::cout<<a+b<<\"\\n\";}")
    c20 = _cpp("c20", "#include <bits/stdc++.h>\nint main(){std::map<int,int> m;m[1]=2;"
                      "std::cout<<m.contains(1)<<std::popcount(7u)<<\"\\n\";}")
    eq(run_cmd(executable(avx), "3 4\n", cpu_limit=1.0).stdout, "7\n", "avx")
    eq(run_cmd(executable(c20), "", cpu_limit=1.0).stdout, "13\n", "c++20")
    assert "c20" in COMPILE_NOTES, COMPILE_NOTES
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64", "i386", "i686"):  # x86 compiles the pragma as is
        assert "avx" in COMPILE_NOTES, "an x86-only target pragma is dropped on another CPU"


@test
def coverage_hints():
    from hacker.runner import coverage_build, gcov_binary, uncovered_lines
    if gcov_binary() is None:
        print("      (no gcov: skipped)")
        return
    sol = _cpp("covw", "#include <bits/stdc++.h>\nint main(){long long n;std::cin>>n;\nif(n>1000000){\n"
                       "std::cout<<n*2<<\"\\n\";\n}else{\nstd::cout<<n<<\"\\n\";\n}\n}\n")
    build = coverage_build(sol)
    assert build is not None, "coverage build"
    ran, total, never = uncovered_lines(build, ["1\n", "5\n", "70\n"], cpu_limit=2.0, memory_mb=256)
    eq(ran, 3, "tests run")
    assert [n for n, code in never] == [4] and "n*2" in never[0][1], never
    ran, total, never = uncovered_lines(build, ["5\n", "2000000\n"], cpu_limit=2.0, memory_mb=256)
    eq(never, [], "every line ran: counts are reset between measurements")


@test
def problem_inputs():
    import shutil
    import zipfile
    from hacker.problem import load_problems
    src = ROOT / "selftest" / "problems"
    pack = TMP / "inputs" / "pack"
    for pid in ("t1", "t2"):
        shutil.copytree(src / pid, pack / pid)
    shutil.copytree(src / "t1", TMP / "inputs" / "task")  # one problem, folder named unlike its id
    archive = TMP / "inputs" / "problems.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for f in pack.rglob("*"):
            z.write(f, Path("top") / f.relative_to(pack))  # an archive with a top folder
    eq([p.id for p in load_problems(pack)], ["t1", "t2"], "a folder of problems")
    eq([p.id for p in load_problems(archive)], ["t1", "t2"], "a .zip with a top folder")
    eq([(p.id, p.wrongs[0].name) for p in load_problems(TMP / "inputs" / "task")], [("t1", "t1-1")], "one problem")
    eq([p.id for p in load_problems(f"{pack / 't2'},{archive}")], ["t1", "t2"], "several, comma-separated")


@test
def ub_probe_builds():
    import types
    from hacker.judge import Judge
    from hacker.runner import IS_MAC
    oob = _cpp("oob", "#include <bits/stdc++.h>\nint main(){int n;std::cin>>n;std::vector<int> v(n);long long s=0;"
                      "for(int i=0;i<=n;i++)s+=v[i];std::cout<<(s>=0)<<\"\\n\";}")
    deep = _cpp("deep", "#include <bits/stdc++.h>\nint f(int d){volatile char b[512];b[0]=d&1;"
                        "return d?f(d-1)+b[0]:0;}\nint main(){int n;std::cin>>n;std::cout<<(f(n)>=0)<<\"\\n\";}")
    fine = _cpp("fine", "#include <bits/stdc++.h>\nint main(){int n;std::cin>>n;std::cout<<n<<\"\\n\";}")
    assert executable(oob)[0] != executable(oob, "checked")[0], "a probe build never shares the cache entry"
    eq(run_cmd(executable(oob), "5\n", cpu_limit=2.0).verdict, "OK", "the normal build passes")
    judge = object.__new__(Judge)
    judge.p = types.SimpleNamespace(time_limit=1.0, memory_mb=256)
    judge.wrong_cmds = {s.name: executable(s) for s in (oob, deep, fine)}
    judge._probe_cmds, judge._probe_lock = {}, threading.Lock()
    old = SETTINGS.ub_probe
    SETTINGS.ub_probe = True  # the default is on only on macOS
    try:
        assert "out-of-bounds" in judge.ub_probe(oob, "5\n"), "bounds-checked build aborts"
        eq(judge.ub_probe(fine, "5\n"), "", "no undefined behaviour")
        if IS_MAC:  # 30000 frames of ~600 bytes: fine with 256 MiB, too deep for 8 MiB
            eq(run_cmd(executable(deep), "30000\n", cpu_limit=2.0).verdict, "OK", "256 MiB stack")
            assert "8 MiB stack" in judge.ub_probe(deep, "30000\n"), "the 8 MiB stack build crashes"
        SETTINGS.ub_probe = False
        eq(judge.ub_probe(oob, "5\n"), "", "UB_PROBE=0")
    finally:
        SETTINGS.ub_probe = old


# ----------------------------------------------------------------------------- helper driver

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
        (d / "u3-3.txt").write_bytes(b"1\n")
        (d / "u3-3.json").write_text(json.dumps({"problem": "u3", "wrong": "u3-3", "verdict": "WA", "sha": "s3"}))
        submit._save_state({"pairs": {"u3-1": {"sha": sha, "submission": "sub_x1", "time": old_time},
                                      "u3-3": {"sha": "s3", "submission": "sub_x3", "time": old_time},
                                      "u3-5": {"sha": "s5", "submission": "sub_x5", "time": old_time}},
                            "submissions": [], "failures": {}, "too_large": {}, "status": {}})
        fake2 = {"pending_submissions": [], "results": {"u3-1": [], "u3-2": "HACKED", "u3-3": [], "u3-5": []}}
        statuses = {"sub_x1": (True, {"state": "RUNNING", "results": {}}),
                    "sub_x3": (True, {"state": "DONE", "results": {"u3-3": "HACKED"}}),
                    "sub_x5": (False, {"error": {"code": "CONNECTION_ERROR"}})}
        asked = []

        def fake_client(cmd, *args, **kw):
            if cmd == "status":
                asked.append(args[0])
                return statuses[args[0]]
            return True, fake2

        submit.client = fake_client
        eq(submit.refresh_official(log=lambda m: None), {"u3-2"}, "hacked pairs")
        assert (d / "u3-1.txt").exists() and "u3-1" not in strategies.OFFICIAL_REJECTED, "still judged: kept"
        assert (d / "u3-3.txt").exists() and submit.load_state()["pairs"]["u3-3"]["official"] == "HACKED"
        assert "official_failed" not in submit.load_state()["pairs"]["u3-5"], "no status: no decision"
        statuses["sub_x1"] = (True, {"state": "DONE", "results": {"u3-1": ["INVALID_TEST", "INVALID_TEST"]}})
        asked.clear()
        submit.refresh_official(log=lambda m: None)
        assert "sub_x3" not in asked, "a counted submission is not asked about again"
        assert not (d / "u3-1.txt").exists() and list((d / "rejected").glob("u3-1-*.txt")), "test archived"
        assert sha in strategies.OFFICIAL_REJECTED.get("u3-1", set()), "pair open again"
        info = submit.load_state()["pairs"]["u3-1"]
        assert info["official_failed"] is True and info["official"] == ["INVALID_TEST", "INVALID_TEST"], info
        meta = json.loads(next((d / "rejected").glob("u3-1-*.json")).read_text(encoding="utf-8"))
        eq(meta["official"], ["INVALID_TEST", "INVALID_TEST"], "the verdict stays with the archived test")
        eq(strategies.official_invalid_tests(d), [raw.decode()], "INVALID_TEST: ground truth for the validator")
        eq(strategies.official_tests(d)[0], ["1\n"], "a test counted HACKED (status) is a valid input")
        assert strategies.official_wa_mismatch(d), "a rejected WA asks for a checker on this problem"
        # archived by older code (no verdict in the meta): the verdict comes from `sync`, never from the value the
        # older code copied from `progress` (there a test later counted HACKED showed INVALID_TEST)
        for name, text, sha in (("u3-4-old", "7\n", "s4"), ("u3-6-old", "9\n", "s6")):
            (d / "rejected" / f"{name}.txt").write_text(text, encoding="utf-8")
            (d / "rejected" / f"{name}.json").write_text(json.dumps({"wrong": name[:4], "verdict": "WA", "sha": sha}))
        state = submit.load_state()
        state["pairs"]["u3-4"] = {"sha": "s4", "submission": "sub_y", "official_failed": True, "official": []}
        state["pairs"]["u3-6"] = {"sha": "s6", "submission": "sub_z", "official_failed": True,
                                  "official": ["INVALID_TEST"]}
        state["status"]["sub_y"] = {"response": {"state": "DONE", "results": {"u3-4": ["INVALID_TEST"]}}}
        state["status"]["sub_z"] = {"response": {"state": "DONE", "results": {"u3-6": "HACKED"}}}
        submit._save_state(state)
        valid, invalid = strategies.official_tests(d)
        eq((sorted(valid), sorted(invalid)), (["1\n", "9\n"], sorted([raw.decode(), "7\n"])), "verdicts from sync")
    finally:
        submit.client = orig
        strategies.OFFICIAL_HACKED.clear()
        strategies.OFFICIAL_REJECTED.clear()


@test
def official_invalid_validator():
    from hacker import prompts, strategies
    lax, strict = TMP / "lax_validator.py", TMP / "strict_validator.py"
    lax.write_text("def validate(inp):\n    assert int(inp.split()[0]) >= 1\n")
    strict.write_text("def validate(inp):\n    assert 1 <= int(inp.split()[0]) <= 5\n")
    eq(strategies._accepts_any(lax, ["3\n", "7\n"]), True, "a lax validator accepts an officially invalid input")
    eq(strategies._accepts_any(strict, ["7\n", "9\n"]), False, "the tightened one rejects them all")
    eq(strategies._accepts_any(strict, []), False, "nothing to check")
    eq([strategies.is_invalid_verdict(v) for v in (["INVALID_TEST", "INVALID_TEST"], "INVALID_TEST", "HACKED",
                                                   [], None)], [True, True, False, False, False], "verdicts")
    eq(strategies._rejection(strict, ["3\n"]), None, "accepts every counted input")
    assert "7" in (strategies._rejection(strict, ["3\n", "7\n"]) or ""), "names the input it rejects"
    text = prompts.validator_official(["5 " * 20000, "7\n"], ["3\n"])
    assert "INVALID_TEST" in text and "7\n" in text and "ACCEPTED" in text and len(text) < 4500, len(text)
    assert "ACCEPTED" not in prompts.validator_official(["7\n"], []), "only the sections that apply"


# ----------------------------------------------------------------------------- LLM client vs a fake API

class _FakeAPI:
    def __init__(self):
        self.plan: list = []
        self.bodies: list = []  # request JSON bodies, in order
        self.requests = 0
        api = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                api.bodies.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"))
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
        self.plan, self.requests, self.bodies = list(plan), 0, []
        llm = LLM(log_dir)
        llm.backoff_scale = 0.001
        try:
            return llm, llm.chat([{"role": "user", "content": "hi"}], kind="t", **kw), None
        except LLMError as exc:
            return llm, None, exc


@test
def llm_dialogue_log():
    api = _FakeAPI()
    log_dir = TMP / "dialogue"
    log_dir.mkdir()
    legacy = log_dir / "00007-t2-t.json"
    legacy.write_text('{"usage": {}}', encoding="utf-8")
    journal_path = log_dir / "dialogue.log"
    journal_path.write_text(
        "\n[2026-01-01 00:00:00] REQUEST #00008 task=t2 t model=mock max_tokens=2048\n[user]\ninterrupted\n",
        encoding="utf-8",
    )

    _, reply, _ = api.run([("incomplete",), ("ok", "hello")], log_dir=log_dir, tag="t2", max_tokens=2048)
    eq((reply, api.requests), ("hello", 2))
    journal = journal_path.read_text(encoding="utf-8")
    stages = ["REQUEST #00009 task=t2 t", "HTTP attempt=1 #00009", "HTTP failure #00009",
              "IncompleteRead", "HTTP attempt=2 #00009", "RESPONSE #00009"]
    offsets = [journal.find(stage) for stage in stages]
    assert min(offsets) >= 0 and offsets == sorted(offsets), journal
    assert "[user]\nhi" in journal and "finish=stop tokens_in=10 tokens_out=5" in journal
    record = json.loads((log_dir / "00009-t2-t.json").read_text(encoding="utf-8"))
    eq((record["call_id"], record["max_tokens"], record["response"]), (9, 2048, "hello"))
    eq(legacy.read_text(encoding="utf-8"), '{"usage": {}}', "an earlier run's JSON is preserved")

    _, _, err = api.run([("status", 401, {"error": "bad key"}, {})], log_dir=log_dir, tag="t2")
    assert isinstance(err, LLMUnavailable)
    journal = journal_path.read_text(encoding="utf-8")
    assert "ERROR #00010 task=t2 t" in journal and "Authorization:" not in journal
    error = json.loads((log_dir / "00010-t2-t.json").read_text(encoding="utf-8"))
    assert error["response"].startswith("<<ERROR>> ")


@test
def llm_client_errors():
    api = _FakeAPI()
    llm, reply, err = api.run([("incomplete",), ("ok", "hello")])
    eq((reply, api.requests), ("hello", 2), "IncompleteRead is retried")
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
    llm, reply, err = api.run([("status", 400, {"error": "maximum context length exceeded"}, {})], max_tokens=1500)
    assert isinstance(err, LLMError) and "too long" in str(err) and api.requests == 1  # half would be < 1024
    llm, reply, err = api.run([("status", 401, {"error": "bad key"}, {})])
    assert isinstance(err, LLMUnavailable) and llm.disabled
    try:
        llm.chat([{"role": "user", "content": "x"}], kind="t")
        raise AssertionError("a disabled client must refuse")
    except LLMUnavailable:
        pass


@test
def llm_context_shrink():
    api = _FakeAPI()
    vllm = ("This model's maximum context length is 32768 tokens. However, you requested 40000 tokens "
            "(23616 in the messages, 16384 in the completion). Please reduce the length of the messages or completion.")
    llm, reply, err = api.run([("status", 400, {"error": {"message": vllm}}, {}), ("ok", "fits")], max_tokens=16384)
    eq((reply, api.requests, llm.disabled), ("fits", 2, None), "retried with a smaller max_tokens")
    eq([b["max_tokens"] for b in api.bodies], [16384, 32768 - 23616 - 64], "the completion budget that fits")
    llm, reply, err = api.run([("status", 400, {"error": "maximum context length exceeded"}, {}),
                               ("status", 400, {"error": "maximum context length exceeded"}, {}), ("ok", "half")],
                              max_tokens=8000)
    eq((reply, [b["max_tokens"] for b in api.bodies]), ("half", [8000, 4000, 2000]), "no numbers: halve")
    prompt_alone = "This model's maximum context length is 32768 tokens. However, your request has 32500 input tokens."
    llm, reply, err = api.run([("status", 400, {"error": prompt_alone}, {})], max_tokens=8000)
    assert isinstance(err, LLMError) and "too long" in str(err) and api.requests == 1, (err, api.requests)
    llm, reply, err = api.run([("status", 400, {"error": "invalid temperature"}, {})], max_tokens=8000)
    assert isinstance(err, LLMError) and api.requests == 1, "other 400s are not retried"


@test
def llm_hourly_limits():
    api = _FakeAPI()
    old = SETTINGS.llm_input_per_hour, SETTINGS.llm_limit_margin
    SETTINGS.llm_input_per_hour, SETTINGS.llm_limit_margin = 3000, 0.9
    try:
        api.plan, api.requests = [("ok", "x", 1000, 10)] * 4, 0
        llm = LLM()
        llm.window_seconds = 2.0  # instead of an hour
        t0 = time.monotonic()
        for _ in range(4):  # 3 x 1000 input tokens fit under 2700 only if the oldest has left the window
            llm.chat([{"role": "user", "content": "hi"}], kind="t", max_tokens=10)
        assert time.monotonic() - t0 >= 1.0, "the 4th call must wait for the hourly window"
        eq((api.requests, llm.disabled), (4, None), "paced, not failed")
    finally:
        SETTINGS.llm_input_per_hour, SETTINGS.llm_limit_margin = old
    llm, reply, err = api.run([("status", 429, {"detail": "Token limit exceeded for this hour"}, {"Retry-After": "1"}),
                               ("ok", "after the hourly limit")])
    eq((reply, llm.disabled), ("after the hourly limit", None), "429 hourly limit: wait and retry")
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


@test
def final_export():
    """The final takes exactly one test per wrong solution: the found counter-test (if it fits the size limit),
    else the slowest valid test, else the longest sample; a record being rewritten keeps the exported file."""
    import hashlib
    from types import SimpleNamespace
    from hacker import export as ex, strategies
    saved = SETTINGS.max_test_bytes
    out, dest = TMP / "out-final", TMP / "final"

    def found(pair: str, text: str, **kw) -> None:
        d = out / "f1"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{pair}.txt").write_text(text)
        rec = dict(problem="f1", wrong=pair, verdict="WA", strategy="stress", detail="", confirmed=3, runs=3,
                   validated=True, size=len(text), found_at=1.0, sha=hashlib.sha1(text.encode()).hexdigest())
        rec.update(kw)
        (d / f"{pair}.json").write_text(json.dumps(rec))

    try:
        SETTINGS.max_test_bytes = 100
        p = SimpleNamespace(id="f1", samples=[("1\n", "1\n"), ("3\n1 2 3\n", "6\n")],
                            wrongs=[SimpleNamespace(name=f"f1-{k}") for k in range(1, 6)])
        found("f1-1", "2\n5 5\n")                     # solid WA
        found("f1-2", "9\n" * 60)                     # 120 bytes, above the limit: cannot be the answer
        found("f1-4", "4\n", confirmed=1)             # flagged '?' still beats a sample
        slow = strategies.slow_path(out, "f1-3")
        slow.parent.mkdir(parents=True, exist_ok=True)
        slow.write_text("7\n")
        slow.with_suffix(".json").write_text('{"cpu": 1.2, "time_limit": 2.0}')
        logs: list[str] = []
        tests = ex.export([p], dest, out_dir=out, log=logs.append)
        eq(sorted(x.name for x in dest.glob("*.in")), [f"f1-{k}.in" for k in range(1, 6)], "one file per wrong")
        eq((tests["f1-1"]["source"], tests["f1-1"]["solid"], (dest / "f1-1.in").read_text()), ("found", True, "2\n5 5\n"))
        eq((tests["f1-2"]["source"], (dest / "f1-2.in").read_text()), ("sample", "3\n1 2 3\n"), "the longest sample")
        eq((tests["f1-3"]["source"], (dest / "f1-3.in").read_text()), ("slow", "7\n"))
        eq((tests["f1-4"]["source"], tests["f1-4"]["flag"]), ("found", "?"))
        eq(tests["f1-5"]["source"], "sample")
        # a new find for f1-5 whose record does not match its file yet (being written): the export stays
        (out / "f1" / "f1-5.txt").write_text("5\n")
        (out / "f1" / "f1-5.json").write_text(json.dumps(dict(
            problem="f1", wrong="f1-5", verdict="RE", strategy="x", detail="", confirmed=3, runs=3, validated=True,
            size=2, found_at=1.0, sha="0" * 40)))
        ex.export([p], dest, out_dir=out, log=logs.append)
        eq((dest / "f1-5.in").read_text(), "3\n1 2 3\n", "a record being rewritten does not replace the export")
        found("f1-5", "5\n", verdict="RE")
        tests = ex.export([p], dest, out_dir=out, log=logs.append)
        eq(((dest / "f1-5.in").read_text(), tests["f1-5"]["verdict"]), ("5\n", "RE"))
        assert any("f1-5.in: RE (was sample)" in m for m in logs), logs
        eq(sorted(json.loads((dest / "manifest.json").read_text())["tests"]), [f"f1-{k}" for k in range(1, 6)])
        assert "1 TLE bets" in ex.describe(tests, dest), ex.describe(tests, dest)
    finally:
        SETTINGS.max_test_bytes = saved


@test
def foreign_out_dir():
    """out/<pid>/ made for a different problem with the same id (the online stage's problem 1 and the final's
    problem 1) is never used: export ignores it, the pipeline moves it to out/_other/. Unmarked dirs are adopted."""
    import hashlib
    from types import SimpleNamespace
    from hacker import export as ex, strategies
    out, dest = TMP / "out-foreign", TMP / "final-foreign"

    def problem(author: str):
        return SimpleNamespace(id="g1", title="g", statement="", correct=SimpleNamespace(source=author),
                               samples=[("1\n", "1\n")], wrongs=[SimpleNamespace(name="g1-1")])

    old, new = problem("print(1)  # online stage"), problem("print(2)  # final")
    d = out / "g1"
    d.mkdir(parents=True)
    (d / "g1-1.txt").write_text("5 5\n")
    (d / "g1-1.json").write_text(json.dumps(dict(
        problem="g1", wrong="g1-1", verdict="WA", strategy="x", detail="", confirmed=3, runs=3, validated=True,
        size=4, found_at=1.0, sha=hashlib.sha1(b"5 5\n").hexdigest())))
    assert strategies.out_belongs(out, new), "an unmarked dir (made before fingerprints) is adopted"
    strategies.claim_out(out, old, log=lambda m: None)
    eq(ex.export([old], dest, out_dir=out, log=lambda m: None)["g1-1"]["source"], "found")
    assert not strategies.out_belongs(out, new)
    eq(ex.export([new], dest, out_dir=out, log=lambda m: None)["g1-1"]["source"], "sample", "a foreign find")
    eq((dest / "g1-1.in").read_text(), "1\n")
    msgs: list[str] = []
    strategies.claim_out(out, new, log=msgs.append)
    assert msgs and "different problem" in msgs[0], msgs
    eq(sorted(x.name for x in (out / "g1").iterdir()), ["problem.json"], "the new problem starts from scratch")
    eq(len(list((out / "_other").glob("g1-*/g1-1.txt"))), 1, "the old data is kept aside")
    eq([m.name for m in out.glob("*/*.json") if "wrong" in json.loads(m.read_text())], [],
       "nothing aside is ever collected for upload")
    assert strategies.out_belongs(out, new)


@test
def dashboard_run_logs():
    """Resume a run with pre-journal call records, and show each pair's own submission verdict."""
    from datetime import datetime
    from hacker.dashboard import Dashboard

    run = TMP / "dashboard-run"
    llm = run / "llm"
    llm.mkdir(parents=True)
    out = TMP / "dashboard-out"
    out.mkdir()
    (llm / "00001-t1-tests-t1-1.json").write_text(json.dumps({
        "tag": "t1", "kind": "tests-t1-1", "response": "old reply",
        "usage": {"completion_tokens": 8},
    }), encoding="utf-8")
    at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    (llm / "dialogue.log").write_text(f"[{at}] REQUEST #00002 task=t1 tests-t1-2\nan input\n\n", encoding="utf-8")
    (out / "submissions.json").write_text(json.dumps({
        "pairs": {"t1-1": {"submission": "s", "official": "HACKED", "official_source": "status"}},
        "submissions": [{"id": "s", "ok": True, "pairs": ["t1-1", "t1-2"]}],
        "status": {"s": {"response": {"state": "DONE", "results": {"t1-1": "HACKED", "t1-2": ["INVALID_TEST"]}}}},
    }), encoding="utf-8")
    dashboard = Dashboard(run, out, ["t1-1", "t1-2"], 2)
    first, second = dashboard.state("t1-1"), dashboard.state("t1-2")
    eq(first["status"], "hacked")
    eq(first["submissions"][0]["status"], "HACKED")
    eq([(c["id"], c["status"]) for c in first["calls"]], [(1, "done")])
    eq(second["submissions"][0]["verdict"], "INVALID_TEST")
    eq([(c["id"], c["status"]) for c in second["calls"]], [(2, "queued")])
    eq(dashboard.call(1)["reply"], "old reply")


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
