"""Prompt templates for Qwen Coder. Every template is generic: nothing here is problem-specific."""
from __future__ import annotations

import difflib

from .config import SETTINGS
from .problem import Problem, Solution

PROMPTS_VERSION = "5"  # part of the asset cache key: bump when prompts change meaningfully

SYSTEM = (
    "You are an expert competitive programmer and a professional tester who hacks solutions on "
    "Codeforces. You write correct, runnable Python 3 code using only the standard library. "
    "Follow the requested function signatures exactly. Helper code must not read stdin or print; "
    "it returns values. Never use a bare `except:` (catch `Exception` at most). "
    "Answer with exactly one ```python code block unless asked otherwise."
)

LANG_NAME = {"cpp": "C++", "py": "Python 3"}


def _statement(p: Problem) -> str:
    return f"## Problem statement (may be in Russian)\n\n{p.statement.strip()}\n"


def _code(title: str, sol: Solution) -> str:
    return f"## {title} ({LANG_NAME.get(sol.lang, sol.lang)})\n\n```{sol.lang}\n{sol.source.rstrip()}\n```\n"


def _limits(p: Problem, tle_limit: float, input_bytes: int | None = None) -> str:
    cap = min(b for b in (input_bytes, SETTINGS.max_test_bytes) if b)  # the server's limit and MAX_TEST_BYTES
    size = (f" The whole input file must not exceed {cap} bytes (larger files are rejected): count the bytes of "
            "every large input you build (each line also costs its newline).")
    return (f"Limits: time {p.time_limit:g} s CPU per test, memory {p.memory_mb} MiB. "
            f"A test counts as TLE when the solution needs more than {tle_limit:g} s.{size}\n")


def _int_limit_active() -> bool:
    """Python solutions run with the interpreter's default 4300-digit int<->str limit (config.py_int_max_str_digits
    empty); "0" means no limit, like the contest judge, so a missing sys.set_int_max_str_digits is no bug there."""
    return SETTINGS.py_int_max_str_digits.strip() != "0"


def msgs(user: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


SIZES = """   `size` is one of:
   - "tiny":   the smallest structures (n = 1..4) and tiny values, so corner cases appear often;
   - "small":  n up to ~10, small values (to provoke duplicates, ties and collisions);
   - "medium": n up to ~1000, values over the whole allowed range;
   - "large":  close to the maximum constraints; sometimes as a worst-case shape (all values equal or sorted,
               a long chain or path, the maximum number of the smallest items) when the constraints allow it,
               always within the limit on the total input size.
   If the input contains several test cases, vary their number too: "large" should sometimes be the
   maximum number of tiny cases and sometimes one case of maximum size (respect limits on the sum of n)."""

INPUT_FORMAT = """Use one input-building function that follows the field and line order in the statement.
If the format includes case counts or lengths, compute those fields from the data actually emitted.
Check any aggregate constraints across cases before returning the input."""


# --------------------------------------------------------------------------- validator

def validator(p: Problem) -> str:
    return f"""{_statement(p)}
## Task
Write a Python 3 function `validate(inp: str) -> None` that checks that `inp` is a VALID input for
this problem: the exact input format and EVERY constraint and guarantee of the statement (value ranges,
counts, lengths, allowed characters, distinctness, ordering, connectivity, "the answer exists"
guarantees, total input size, ...). Raise `AssertionError` with a short message on any violation.

Rules:
- Parse by lines and whitespace-separated tokens; tolerate trailing spaces and a missing final newline,
  but require the correct number of tokens on each line and no extra tokens at the end.
- It must be fast on maximum-size inputs (linear or n log n; use sets, not `x in list`) and must not
  use deep recursion.
- Check guarantees, not just ranges. If a guarantee is hard to verify exactly, verify it with a correct
  algorithm anyway (e.g. BFS for connectivity).
- Enforce only the input requirements stated in the problem.
"""


def validator_fix(error: str) -> str:
    return f"""Your validator is wrong: {error}
The official sample inputs from the statement are valid by definition. Fix the validator and answer
with the full corrected code in one ```python block."""


PROBE_MARK = "Your validator ACCEPTS these inputs"


def validator_probe(accepted: list[str]) -> str:
    shown = "\n---\n".join(t[:300] for t in accepted[:6])
    return f"""{PROBE_MARK} (they are small modifications of the official samples):
{shown}

If any of them violates a constraint or guarantee of the statement, fix the validator so that it raises
AssertionError on it. If all of them are really valid inputs, answer with the same code unchanged.
Answer with the full code in one ```python block."""


def validator_dispute(cases: list[tuple[str, str]]) -> str:
    shown = "\n---\n".join(
        f"input of {len(t.encode())} bytes, {t.count(chr(10))} lines; its beginning:\n{t[:300]}\n"
        f"your validator: {err.strip()[-300:]}" for t, err in cases[:5])
    return f"""Your validator REJECTS these inputs, but the reference solution handles each of them without error:
{shown}

An input is invalid only if it breaks a constraint or guarantee that the statement states for the INPUT
(format, ranges, counts, the total input size, explicit guarantees). Limits on the total size of the input
(bytes, lines, the sum of n) are real constraints: keep them.
For each input, find the exact sentence of the statement that it violates. If there is such a sentence, keep
that check and answer with the same code unchanged. Otherwise remove the check so that the input is accepted.
Answer with the full code in one ```python block."""


def validator_speed(error: str, size: int) -> str:
    return f"""Your validator failed on an input of {size} bytes that may well be valid:
{error}

A validator must handle maximum-size inputs quickly: linear or n log n time, sets/dicts instead of
`x in list`, no recursion (use explicit stacks). Rewrite it and answer with the full code in one
```python block."""


# --------------------------------------------------------------------------- output uniqueness / checker

def uniqueness(p: Problem) -> str:
    return f"""{_statement(p)}
## Question
For a valid input, is the accepted output UNIQUE (exactly one correct output up to whitespace)?
If the statement allows several answers ("print any of them", "any optimal sequence", any valid
construction) or the answer is a real number compared with tolerance, it is NOT unique.
Answer only with JSON: {{"unique": true or false, "reason": "<one sentence>"}}"""


def checker(p: Problem) -> str:
    return f"""{_statement(p)}
{_code("Reference (correct) solution", p.correct)}
## Task
The output of this problem is not unique. Write a Python 3 function
`check(inp: str, expected: str, got: str) -> bool` that returns True iff `got` is an ACCEPTED output
for input `inp`. `expected` is the reference solution's output on the same input (use it e.g. for the
optimal value). Verify `got` completely: format, every constraint of the required answer, optimality.
Real numbers: use the tolerance stated in the problem (1e-6 if none is stated).
Return False when `got` is malformed or wrong. Do NOT wrap the parsing of `inp` or `expected` in
try/except: let your own errors raise (a crash counts as "accepted", never as a wrong answer).
Never use a bare `except:`. It must run in about O(n log n) on maximum-size outputs, without recursion.
"""


def checker_fix(error: str) -> str:
    if error.startswith(CHECKER_PROBE_MARK):
        return error
    return f"""Your checker is wrong: {error}
The reference solution is correct, so its outputs must be accepted. Fix the checker and answer with the
full corrected code in one ```python block."""


CHECKER_PROBE_MARK = "Your checker ACCEPTS all of these modified outputs"


def checker_probe(cases: list[dict]) -> str:
    shown = "\n---\n".join(f"input:\n{c['inp'][:200]}\nreference output:\n{c['expected'][:200]}\n"
                           f"modified output:\n{c['got'][:200]}" for c in cases[:4])
    return f"""{CHECKER_PROBE_MARK} (each is the reference output with one number changed by 1 or two
neighbouring tokens swapped):
{shown}

A checker that accepts every one of them probably does not verify the answer. If some of them are wrong
answers, fix the checker so that it rejects them. If all of them are really correct answers, answer with
the same code unchanged. Answer with the full code in one ```python block."""


def adjudicate(p: Problem, inp: str, expected: str, got: str) -> str:
    return f"""{_statement(p)}
## Question
Input:
```
{inp.rstrip()}
```
Output of the reference (correct) solution:
```
{expected.rstrip()}
```
Output of another solution:
```
{got.rstrip()}
```
Is the other solution's output ALSO an accepted answer for this input according to the statement
(several correct answers may exist)? Check it carefully against the statement, briefly showing your
reasoning, then end with JSON: {{"acceptable": true or false, "reason": "<one sentence>"}}"""


# --------------------------------------------------------------------------- random generator

GEN_FOCUS = {
    "random": "Make the distribution diverse.",
    "edge": ("Bias heavily towards boundary and degenerate cases: minimal and maximal values, equal "
             "elements, n=1, extremes of every range, special cases mentioned in the statement; for "
             "multi-test inputs also a large case followed by small ones."),
}


def generator(p: Problem, focus: str = "random", input_bytes: int | None = None) -> str:
    cap = min(b for b in (input_bytes, SETTINGS.max_test_bytes) if b)
    return f"""{_statement(p)}
{_code("Reference (correct) solution, for understanding the input format", p.correct)}
## Task
Write a Python 3 module with two functions:

1. `gen(rng: random.Random, size: str) -> str` — returns ONE random VALID input as a string.
{SIZES}
   Every input, "large" included, must be at most {cap} bytes in total (count each newline): larger files are
   rejected, so build "large" inputs to fit.
   Use only `rng` for randomness. {GEN_FOCUS.get(focus, focus)}
   Derive the input domain from the statement and cover its allowed range.

2. `enumerate_small() -> list[str]` — an EXHAUSTIVE list (at most 2000 items) of all valid inputs with
   the smallest parameters (brute-force enumeration of tiny cases).

`gen` is called thousands of times: every call must be fast (well under 0.1 s), so compute expensive data
once at module level, not inside `gen`.

Every produced input MUST satisfy every constraint and guarantee of the statement, otherwise it is useless.
{INPUT_FORMAT}
`import random` at the top.
"""


def generator_fix(errors: list[str]) -> str:
    joined = "\n---\n".join(errors[:5])
    return f"""Your generator produced invalid inputs or crashed. Errors (from the validator or Python):
{joined}

Fix the module (keep both functions) and answer with the full corrected code in one ```python block."""


# --------------------------------------------------------------------------- targeted analysis

DIVERGENCE = """For an output or crash hypothesis, trace the first concrete divergence from the statement
under a valid input condition. Identify the branch reached or invariant violated. Discard claims based on
algebraically equivalent computations."""

RESOURCE_COST = """For a resource hypothesis, estimate both programs' work per case, total work under
aggregate limits, and peak live memory. Include resident fixed or reused buffers in the peak and account for
cumulative allocations separately."""

FOCUS = {
    "general": "Compare the implementations and derive valid inputs on which their observable results differ.",
    "tle": ("Derive a resource-use hypothesis from the two implementations. Choose valid sizes within the "
            "byte budget and refine your estimates using measured timings."),
    "edge": "Derive the boundaries of the input domain from the statement and check the implementations there.",
    "rethink": (
        "All previous hypotheses failed. If an attempt in the history was much heavier than the reference "
        "(time or memory), first push that same idea to the maximum the constraints allow. Otherwise re-read "
        "the wrong solution from scratch, simulate it by hand on small inputs, and find a DIFFERENT "
        "behavioural difference from the reference solution (a wrong answer, a crash or wasted work)."
    ),
    "deep": "Generate inputs for the single hypothesis in the table above.",
}


def _py_hint() -> str:
    if _int_limit_active():
        return ""
    return "The judge runs Python with the decimal integer conversion length limit disabled.\n"


def _diff(p: Problem, wrong: Solution) -> str:
    """When the wrong solution is a near-copy of the reference, the diff pinpoints the candidate bugs."""
    if _similarity(p, wrong) < 0.5:
        return ""
    a, b = p.correct.source, wrong.source
    d = "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), "correct", "wrong", n=3, lineterm=""))
    if not d:
        return ""
    if len(d) > 6000:
        d = d[:6000] + "\n... (diff truncated)"
    return (f"## Where the WRONG solution differs from the reference (unified diff)\n```diff\n{d}\n```\n"
            "Use a hunk only if you can identify a valid input condition that makes the difference observable.\n")


def _similarity(p: Problem, wrong: Solution) -> float:
    if wrong.lang != p.correct.lang:
        return 0.0
    return difflib.SequenceMatcher(None, p.correct.source, wrong.source, autojunk=False).ratio()


def _reference(p: Problem, wrong: Solution) -> str:
    """Input tokens are scarce: for a near-copy the diff below already determines the reference."""
    if _similarity(p, wrong) >= 0.9:
        return ("## Reference (correct) solution\nIt is the WRONG solution below with the diff shown after it "
                "reverted.\n")
    return _code("Reference (correct) solution", p.correct)


def _verdict_note(wa_ok: bool) -> str:
    if wa_ok:
        return ""
    return ("Note: outputs cannot be compared on this problem (several answers are possible and no checker "
            "is available), so only a RUNTIME ERROR, TIME LIMIT or MEMORY LIMIT counts.\n")


ANSWER = f"""First, list at most 5 hypotheses, one short line each. {DIVERGENCE}
{RESOURCE_COST}
Then write a Python 3 function `tests() -> list[str]` returning 5 to 15 concrete VALID inputs,
each one aimed at one of your hypotheses (a short comment above it). Build large inputs with loops, never
write long literal data. Every input must satisfy all constraints of the statement exactly. Do not repeat
inputs listed in the previous attempts. Keep the whole answer short.
"""

# A TLE analysis written as prose easily hits the answer length limit before the code: keep it in comments.
TLE_ANSWER = f"""Answer with ONLY one ```python code block. Put the bottleneck and cost estimates in short
comments. {RESOURCE_COST}
Define `tests() -> list[str]` returning 5 to 15 distinct VALID inputs, the strongest first. Give the
best idea also at about a quarter and a half of the maximum size so the growth of the running time can be
measured. Build large inputs with loops or joins, never long literals. tests() must finish within a few
seconds. Every input must satisfy all constraints exactly. Do not repeat inputs listed in the previous attempts.
"""

DEEP_ANSWER = """Return only one Python block defining tests() -> list[dict]. Each item has
"hypothesis_id" (the integer ID of the single hypothesis), "scale" (one of its listed cases),
"size" (the actual problem dimensions as a short string) and "input" (a complete valid input string).
For time and memory, keep the input shape and bottleneck comparable across scales by varying the size
parameter that drives the cost. Construct inputs in code, at most one per listed scale within the stated
constraints. After feedback supply only missing or corrected items. The harness measures both programs."""


def targeted(p: Problem, wrong: Solution, focus: str, tle_limit: float, history: str, wa_ok: bool = True,
             input_bytes: int | None = None, analysis: str = "") -> str:
    hist = f"\n## Previous attempts on this wrong solution\n{history}\n" if history else ""
    deep = f"\n## Hypothesis table\n{analysis}\n" if analysis else ""
    return f"""{_statement(p)}
{_limits(p, tle_limit, input_bytes)}
{_reference(p, wrong)}
{_code("WRONG solution — it fails on at least one valid test", wrong)}
{_diff(p, wrong)}{hist}{deep}
## Task
{FOCUS[focus]}
{INPUT_FORMAT}
{_py_hint() if wrong.lang == "py" else ""}{_verdict_note(wa_ok)}
{DEEP_ANSWER if focus == "deep" else TLE_ANSWER if focus == "tle" else ANSWER}"""


def round_review(p: Problem, wrong: Solution, previous_focus: str, next_focus: str, observations: str) -> str:
    return f"""{_statement(p)}
The problem limits are {p.time_limit:g} s and {p.memory_mb} MiB.
{_code("Reference (correct) solution", p.correct)}
{_code("Target solution", wrong)}
## Round observations
{observations}

## Review
Review the unsuccessful `{previous_focus}` round and suggest corrections for the next focus, `{next_focus}`.
Distinguish invalid, duplicate, or untested attempts from valid tests that actually ran and passed.
A passed test only speaks to the conditions it exercised. Trace each relevant hypothesis against the code,
valid input conditions, and recorded outcomes. Drop or revise claims the evidence does not support.
{DIVERGENCE}
{RESOURCE_COST}
Use measured costs when available. State what to change and why in each correction.
Return ONLY a JSON object with a "corrections" array of zero to two actionable strings, each at most
280 characters. Return {{"corrections": []}} if no correction is supported. No test data, code, or validator edits.
"""


def targeted_generator(p: Problem, wrong: Solution, tle_limit: float, history: str, wa_ok: bool = True,
                       input_bytes: int | None = None) -> str:
    hist = f"\n## Previous attempts on this wrong solution\n{history}\n" if history else ""
    return f"""{_statement(p)}
{_limits(p, tle_limit, input_bytes)}
{_reference(p, wrong)}
{_code("WRONG solution — it fails on at least one valid test", wrong)}
{_diff(p, wrong)}{hist}
## Task
Hand-made tests did not break the wrong solution yet. Write a Python 3 function
`gen(rng: random.Random, size: str) -> str` that produces random VALID inputs biased towards the
situations where the WRONG solution behaves differently from the reference one.
{SIZES}
{INPUT_FORMAT}
If your hypothesis is about running time or memory, make most "large" inputs maximum-size worst cases of
that shape (within the input size limit) rather than uniformly random ones.
{_py_hint() if wrong.lang == "py" else ""}{_verdict_note(wa_ok)}We will run it thousands of times and compare both solutions, so every call must be fast (well under
0.1 s): compute expensive data once at module level, not inside `gen`. Use only `rng` for randomness.
`import random` at the top.
"""


def deep_analysis(p: Problem, wrong: Solution, tle_limit: float, history: str, wa_ok: bool = True,
                  input_bytes: int | None = None) -> str:
    hist = f"\n## Previous attempts on this wrong solution\n{history}\n" if history else ""
    return f"""{_statement(p)}
{_limits(p, tle_limit, input_bytes)}
{_reference(p, wrong)}
{_code("WRONG solution — it fails on at least one valid test", wrong)}
{_diff(p, wrong)}{hist}
## Task
Compare both programs with the statement. Check their answers and their resource use independently.
Return only a JSON object with a "hypotheses" array of 1 to 4 entries, most plausible first.
Each entry has a "kind" (output for an incorrect answer, crash for an execution error,
time for CPU consumption, or memory for peak memory) and a "claim" of at most 400 characters.
State the observable difference and its trigger. {DIVERGENCE}
{RESOURCE_COST}
Name the parameter driving each resource estimate. Account for earlier measurements.
No preamble, code or worked examples.
{_py_hint() if wrong.lang == "py" else ""}{_verdict_note(wa_ok)}
"""


def targeted_exhaustive(p: Problem, wrong: Solution, tle_limit: float, history: str, wa_ok: bool = True,
                        input_bytes: int | None = None) -> str:
    hist = f"\n## Previous attempts on this wrong solution\n{history}\n" if history else ""
    return f"""{_statement(p)}
{_limits(p, tle_limit, input_bytes)}
{_reference(p, wrong)}
{_code("WRONG solution — it fails on at least one valid test", wrong)}
{_diff(p, wrong)}{hist}
## Task
Hand-made and random tests did not break the wrong solution yet. Search systematically instead.
Write a Python 3 module with two functions:

1. `enumerate_small() -> list[str]` — EXHAUSTIVELY lists up to 20000 VALID inputs: ALL inputs of the smallest
   sizes, with values from small ranges that still contain every special case (e.g. all arrays of length <= k
   over a few distinct values, all small graphs or strings). Choose the dimensions so that the region where the
   wrong solution may differ from the reference is covered completely. Return them in increasing size.
2. `gen(rng: random.Random, size: str) -> str` — random VALID inputs of the same kind (a fallback).
{SIZES}
{INPUT_FORMAT}
{_py_hint() if wrong.lang == "py" else ""}{_verdict_note(wa_ok)}Every input must satisfy all constraints of the statement. Use only `rng` for randomness. `import random` at the top.
Reply with exactly ONE ```python block that defines both functions, and write nothing after it: build the inputs
with loops (itertools.product etc.), never list them literally.
"""


def tests_fix(error: str) -> str:
    return f"""Your code failed or produced invalid inputs:
{error}

Fix it and answer with the full corrected code in one ```python block."""
