"""Prompt templates for Qwen Coder. Every template is generic: nothing here is problem-specific."""
from __future__ import annotations

import difflib

from .config import SETTINGS
from .problem import Problem, Solution

PROMPTS_VERSION = "4"  # part of the asset cache key: bump when prompts change meaningfully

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
            f"A test counts as TLE when the solution needs more than {tle_limit:g} s and as MLE when its peak "
            f"memory exceeds {p.memory_mb} MiB.{size}\n")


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
- Do NOT reject inputs for which the statement prescribes a special output (contradictory or
  inconsistent data, "impossible", -1, NO): such inputs are VALID and must be accepted. Check only the
  constraints stated for the input itself (format, ranges, counts, explicit guarantees).
"""


def _shown_input(t: str, head: int = 700, tail: int = 300) -> str:
    size, lines = len(t.encode()), t.count("\n")
    if len(t) <= head + tail + 100:
        return f"input of {size} bytes, {lines} lines:\n{t}"
    return f"input of {size} bytes, {lines} lines; its beginning:\n{t[:head]}\n...\nits end:\n{t[-tail:]}"


def _shown_inputs(tests: list[str]) -> str:
    more = f"\n({len(tests) - 3} more such inputs not shown)" if len(tests) > 3 else ""
    return "\n---\n".join(_shown_input(t) for t in tests[:3]) + more


def validator_official(invalid: list[str], valid: list[str]) -> str:
    """Both sides of the official ground truth: fixing one side alone tends to break the other."""
    parts = []
    if invalid:
        parts.append("The official testing system REJECTED these inputs with the verdict INVALID_TEST: each of them "
                     "breaks the input format or a constraint or guarantee of the statement, so the validator MUST "
                     f"REJECT them:\n{_shown_inputs(invalid)}")
    if valid:
        parts.append("The official testing system ACCEPTED these inputs as valid (they were used to hack solutions), "
                     f"so the validator MUST ACCEPT them:\n{_shown_inputs(valid)}")
    return "\n\n".join(parts) + """

Your previous validator disagrees with the official testing system on some of these inputs. Compare the inputs it
must reject with the ones it must accept and find the exact sentence of the statement that separates them (format,
ranges, counts, sums, distinct or sorted values, structure such as a tree or a connected graph, explicit
guarantees). Keep every check that follows from the statement; drop or correct any check that is stricter than
the statement. The sample inputs of the statement are valid. Answer with the full code in one ```python block."""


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
    return f"""Your validator REJECTS these inputs. Check whether each rejection is justified by the statement:
{shown}

An input is invalid if it breaks any constraint or guarantee that the statement states for the INPUT: format,
TYPES (if the statement says integers, a token like 1.5 or 1e3 is invalid: never turn an int check into a
float one), ranges, counts, distinctness, sortedness, connectivity or other structural guarantees, the total
input size (bytes, lines, the sum of n). That a solution does not crash on an input proves nothing: solutions
silently accept invalid data. Only inputs for which the statement prescribes a special output (contradictory
or inconsistent data, "impossible", -1, NO) are VALID although they look wrong.
For each input, find the exact sentence of the statement that it violates. If there is such a sentence, keep
that check and answer with the same code unchanged. Otherwise remove the check so that the input is accepted.
Answer with the full code in one ```python block."""


def input_valid(p: Problem, inp: str) -> str:
    """An independent second opinion before the validator is loosened (no "your validator is too strict" framing)."""
    return f"""{_statement(p)}
## Question
Input:
```
{inp.rstrip()}
```
Is this input VALID for the problem above? List every constraint and guarantee the statement gives for the
input (format, types such as integers, ranges, counts, distinctness, structural guarantees) and check each one
against this input, one short line per constraint (do not solve the problem). Data for which the statement
prescribes a special output (contradictory or inconsistent data, "impossible", -1, 0, NO) is VALID input: the
statement expects it. Then end with JSON: {{"valid": true or false, "violated": "<the violated
constraint quoted from the statement, or empty>"}}"""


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
   If the statement guarantees that a solution exists (a valid tournament, a connected graph, consistent
   data), build a random valid SOLUTION first and derive the input from it, so every input is valid.
   In "tiny" and "small" also produce the special cases of the statement (answers -1 or 0, impossible or
   contradictory data) and many equal values.

2. `enumerate_small() -> list[str]` — an EXHAUSTIVE list (at most 2000 items) of all valid inputs with
   the smallest parameters (brute-force enumeration of tiny cases).

`gen` is called thousands of times: every call must be fast (well under 0.1 s), so compute expensive data
(tables of special values, primes, Fibonacci numbers, ...) once at module level, not inside `gen`.

Every produced input MUST satisfy every constraint and guarantee of the statement, otherwise it is useless.
`import random` at the top.
"""


def generator_fix(errors: list[str]) -> str:
    joined = "\n---\n".join(errors[:5])
    return f"""Your generator produced invalid inputs or crashed. Errors (from the validator or Python):
{joined}

Fix the module (keep both functions) and answer with the full corrected code in one ```python block."""


# --------------------------------------------------------------------------- targeted analysis

FOCUS = {
    "general": (
        "Find an input on which the WRONG solution prints a WRONG ANSWER or crashes (RUNTIME ERROR).\n"
        "Step 1. List every check, guard and special output of the REFERENCE (impossible or contradictory "
        "data, answers -1/0, n=1, empty answer, limits it raises such as sys.setrecursionlimit or "
        "sys.set_int_max_str_digits) and say whether the WRONG solution has it. A missing one is a bug: build "
        "an input that needs it.\n"
        "Step 2. Inspect the WRONG solution for the classic bugs:\n"
        "- a special-case branch or early exit (if x == y: print ...) that skips checks done elsewhere; "
        "try/except that prints a constant; hard-coded magic numbers;\n"
        "- a constant bound smaller than the statement allows (loop ranges, array sizes, precomputed tables, "
        "caps like range(10000) or z = 300): test just beyond it;\n"
        "- copy-paste asymmetry: a variable used where its twin was meant (start/end, hours/minutes, x/y, "
        "i/j): test where the twins differ;\n"
        "- DP: wrong initial state, 'set once' instead of max/min, wrong loop bounds, negative indices (Python "
        "wraps them silently);\n"
        "- greedy or floating-point shortcuts where the reference is exact: tiny inputs with ties and close "
        "ratios;\n"
        "- integer overflow (int32 products, int64 sums), truncating division, Python int() over 4300 digits, "
        "recursion depth.\n"
        "Simulate the wrong solution by hand on each input to make sure its output differs from the reference."
    ),
    "tle": (
        "OBJECTIVE: valid inputs on which the WRONG solution runs out of TIME (or MEMORY: an exploding structure "
        "counts too) while the REFERENCE stays well within the limits. The wrong solution may well print correct "
        "answers: look for WASTED WORK, not for a logic bug.\n"
        "Step 1. Find the exact bottleneck. For every loop, recursion, queue/stack/heap and container operation "
        "of the WRONG solution write a work formula (iterations, states, calls, comparisons, allocations, the "
        "cost of each expensive operation), plug in the maximum allowed values and compare with the REFERENCE. "
        "Count fixed start-up work (precomputing tables up to the maximum): it is paid on every test and the "
        "per-query work comes on top of it. The budget (C++ ~3e8 simple operations per second, Python ~1e7, one "
        "input() or print() call ~50 of them) is for estimates only. Drop a hypothesis whose real cost turns out "
        "small (e.g. a hash table whose buckets really hold 0-1 elements).\n"
        "Step 2. Compare constant factors, not only complexity: when the TLE threshold is close to the time "
        "limit, the same complexity with a 2-3x larger constant is enough (per-line I/O versus one bulk read, "
        "recursion versus loops, lists of lists, big-integer arithmetic, an extra pass, a hash set where the "
        "reference uses an array).\n"
        "Step 3. Make the input reach the expensive branch and keep it active: avoid early exits, pruning, "
        "short-circuit conditions, cache hits, deduplication and amortization that would make the WRONG solution "
        "fast; read the code before choosing equal or distinct values, hits or misses, sorted or shuffled order.\n"
        "Step 4. Classic sources of blow-up:\n"
        "- an element can be pushed/visited more than once (no visited mark when pushing, no memoization): the "
        "work equals the NUMBER OF PATHS or states, which can be exponential;\n"
        "- per-query or per-vertex work that rescans everything (all edges, all elements), linear membership "
        "tests, repeated sorting or rebuilding of a structure; clearing O(MAXN) arrays for every test case;\n"
        "- nested loops whose inner bound depends on the data (equal elements, long common prefixes, sorted "
        "input, late matches or no matches);\n"
        "- string / big-integer operations whose cost grows with length: concatenation or slicing in a loop, "
        "comparing long strings, repeated conversion, building numbers digit by digit with powers;\n"
        "- deep recursion (path-like graphs, degenerate trees, long chains of calls): stack overflow or slow "
        "calls;\n"
        "- hash containers (unordered_map/set) with colliding keys; hand-written quicksort on sorted data;\n"
        "- slow I/O: cin without sync_with_stdio(false), endl in a loop, input() per line in Python;\n"
        "- memory: arrays or tables sized n*n or by the value range, a queue/stack/dict that keeps growing, "
        "copies of containers in a loop; every Python object costs 30-100 bytes.\n"
        "Step 5. Build the inputs from worst-case shapes, scaled to the MAXIMUM the constraints allow:\n"
        "- graphs: long path, star, dense/complete graph, CHAIN OF DIAMONDS (layers of 2-3 vertices, each "
        "fully connected to the next layer: 2^k shortest paths), grid, two cliques joined by a bridge, deep "
        "tree;\n"
        "- arrays: all equal, sorted ascending/descending, alternating, all values at the maximum;\n"
        "- strings and numbers: one letter repeated, long common prefix with distinct tails, periodic "
        "strings, numbers of maximum length;\n"
        "- several test cases: the maximum number of smallest cases, and one maximum case.\n"
        "Step 6. Optimize under ALL constraints at once: count the exact byte size (newlines included) and stay "
        "a little below the input size limit; respect sums over test cases, counts, ranges and guarantees. Do "
        "not just maximize n: split the budget between n, queries, value length and the number of cases by the "
        "cost PER BYTE (a few huge items whose cost grows with length versus the maximum number of tiny items "
        "with per-line and per-query overhead) and take the allocation with the most expensive work.\n"
        "Step 7. Use the measured previous attempts: if a valid case made the WRONG solution much slower than "
        "the REFERENCE without breaking it, keep its data shape and scale the responsible parameter; if it is "
        "already at the maximum, change the distribution or the order instead of repeating it; if the reference "
        "also became slow or either solution crashed, reduce that demand and look for a better differential "
        "bottleneck.\n"
        "Aim clearly above the TLE threshold given in the limits (at least 1.5x it) with the REFERENCE "
        "comfortably below its time limit. The harness measures both solutions: never invent timings."
    ),
    "mle": (
        "OBJECTIVE: valid inputs on which the WRONG solution exceeds the MEMORY limit while the REFERENCE stays "
        "well within it. The wrong solution may well print correct answers: look for WASTED MEMORY, not for a "
        "logic bug.\n"
        "Step 1. Memory inventory. For every structure of the WRONG solution (lists, arrays, dicts, sets, DP "
        "tables, queues, stacks, strings, caches, the recursion stack) write its size as a formula of the input "
        "parameters and multiply by the cost of one element:\n"
        "- Python: int 28 bytes (small ints -5..256 are shared), a list slot 8 bytes plus the object it points "
        "to, tuple 40+8k, dict ~100 bytes per key, set ~60 bytes per element, str 49 bytes + length, every inner "
        "list of a list of lists 56+ bytes, a recursion frame ~500 bytes;\n"
        "- C++: int 4, long long 8, a pointer 8, vector 24 bytes of header, a map/set node ~48 bytes, an "
        "unordered_map node ~40 bytes plus buckets, a recursion frame 50-200 bytes.\n"
        "Plug in the maximum allowed values and compare with the REFERENCE. Drop the structures that are just "
        "as large in the reference.\n"
        "Step 2. Classic sources of blow-up:\n"
        "- an array or table sized n*n or by the VALUE RANGE ([0]*(max_value+1), vector<int>(maxA)) where the "
        "reference uses n or a dict;\n"
        "- DP over all states without dropping old layers; storing all paths, subsets, pairs or intermediate "
        "results;\n"
        "- copies inside recursion or loops (path + [v], slicing, list(s), string concatenation that keeps every "
        "version);\n"
        "- unbounded memoization (lru_cache(None), a dict cache) over many DISTINCT keys;\n"
        "- BFS/DFS that pushes a vertex many times (no visited mark when pushing): the queue grows with the "
        "number of paths;\n"
        "- an adjacency matrix instead of lists; building the whole output as many small strings; reading the "
        "whole input into lists of str and then into lists of int at the same time;\n"
        "- recursion depth n (each frame keeps its locals alive).\n"
        "Step 3. Make the input reach the expensive structure and keep it growing: avoid early exits; make cache "
        "keys distinct so the cache does not collapse; if the size depends on a value, use the maximum value; "
        "if it depends on the number of distinct elements, make them all distinct.\n"
        "Step 4. Count the bytes at the maximum, in a comment (e.g. a 5000x5000 table of Python lists: 25e6 "
        "slots * 8 bytes = 200 MB plus the int objects). Aim at 1.5x the memory limit or more, since the judge's "
        "base usage differs. Respect ALL constraints at once, including the input size limit, and make sure the "
        "memory is allocated early enough: a solution that runs out of time first is no memory hack.\n"
        "Step 5. Use the measured previous attempts: each line shows the peak memory of both solutions, the "
        "memory per 100 KB of input and an estimate at the maximum input size. If memory grows with the input, "
        "scale the same idea to the maximum; if it does not grow, look for another structure. A crash with "
        "MLE or MemoryError means the idea works: strengthen it."
    ),
    "edge": (
        "Focus on BOUNDARIES: minimal and maximal sizes, values at the limits of every range, integer "
        "overflow (int32 2^31-1, int64 2^63-1), zero/one/equal elements, empty answers, special cases "
        "described in the statement, precision issues, off-by-one in loops and comparisons. If the input "
        "has several test cases: a large case followed by small ones (state not reset), many identical "
        "cases, the maximum number of minimal cases.\n"
        "Also: inputs where nothing fits or the answer is 0 or empty; inputs for which the statement "
        "prescribes a special output (-1, 0, impossible, contradictory data). Geometry: the point exactly on a "
        "vertex or an edge, horizontal and vertical edges, concave polygons, a ray through a vertex, collinear "
        "points, degenerate shapes (n = 1, 2), the point outside on each side."
    ),
    "rethink": (
        "All previous hypotheses failed. If an attempt in the history was much heavier than the reference "
        "(time or memory), first push that same idea to the maximum the constraints allow. Otherwise re-read "
        "the wrong solution from scratch, simulate it by hand on small inputs, and find a DIFFERENT "
        "behavioural difference from the reference solution (a wrong answer, a crash or wasted work)."
    ),
    "deep": (
        "Turn the detailed comparison above into tests: write at least one input for every condition you listed, "
        "most likely first, each as small as possible."
    ),
}


def _focus(focus: str) -> str:
    text = FOCUS[focus]
    if focus == "general" and not _int_limit_active():
        # The judge converts int <-> str without a digit limit: never send the model after that "bug".
        text = text.replace(" or sys.set_int_max_str_digits", "").replace(", Python int() over 4300 digits", "")
    return text


def _py_hint() -> str:
    hint = ("The wrong solution is Python: the default recursion limit is about 1000 (deeper recursion is a "
            "runtime error); every input()/print() call and every interpreted loop step is far slower than in "
            "C++, so about 1e6 short lines or 1e7 loop steps already take seconds.")
    if not _int_limit_active():
        hint += (" The judge has NO limit on the length of int <-> str conversions: int() of a 5000-digit string "
                 "works there, so do not count on it.")
    return hint + "\n"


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
            "Each hunk is a candidate bug: for each hunk, state the input property under which the two "
            "versions behave differently, and aim a test at it.\n")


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


ANSWER = """First, list at most 5 concrete suspicious places in the WRONG solution, one short line each, no long
explanations. Then write a Python 3 function `tests() -> list[str]` returning 5 to 15 concrete VALID inputs,
each one aimed at one of your hypotheses (a short comment above it). Build large inputs with loops, never
write long literal data. Every input must satisfy all constraints of the statement exactly. Do not repeat
inputs listed in the previous attempts. Keep the whole answer short.
"""

# A TLE analysis written as prose easily hits the answer length limit before the code: keep it in comments.
TLE_ANSWER = """Answer with ONLY one ```python code block and no prose outside it: write your analysis as short
comments. Define `tests() -> list[str]` returning 5 to 15 distinct VALID inputs, the strongest first; give the
best idea also at about a quarter and a half of the maximum size so the growth of the running time can be
measured. Above each input put a one-line comment: the bottleneck and the estimated work (not a made-up
runtime). Build large inputs with loops or joins, never long literals; tests() must finish within a few
seconds. Every input must satisfy all constraints exactly. Do not repeat inputs listed in the previous attempts.
"""

# The memory round: the analysis also goes into comments, the measured growth needs the same idea at several sizes.
MLE_ANSWER = """Answer with ONLY one ```python code block and no prose outside it: write your analysis as short
comments. Define `tests() -> list[str]` returning 5 to 15 distinct VALID inputs, the strongest first; give the
best idea also at about a quarter and a half of the maximum size so the growth of the memory can be measured.
Above each input put a one-line comment: the structure that grows and its estimated size in bytes (not a made-up
measurement). Build large inputs with loops or joins, never long literals; tests() must finish within a few
seconds. Every input must satisfy all constraints exactly. Do not repeat inputs listed in the previous attempts.
"""


def targeted(p: Problem, wrong: Solution, focus: str, tle_limit: float, history: str, wa_ok: bool = True,
             input_bytes: int | None = None, analysis: str = "") -> str:
    hist = f"\n## Previous attempts on this wrong solution\n{history}\n" if history else ""
    deep = f"\n## Your detailed comparison of the two solutions\n{analysis}\n" if analysis else ""
    return f"""{_statement(p)}
{_limits(p, tle_limit, input_bytes)}
{_reference(p, wrong)}
{_code("WRONG solution — it fails on at least one valid test", wrong)}
{_diff(p, wrong)}{hist}{deep}
## Task
{_focus(focus)}
{_py_hint() if wrong.lang == "py" else ""}{_verdict_note(wa_ok)}
{TLE_ANSWER if focus == "tle" else MLE_ANSWER if focus == "mle" else ANSWER}"""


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
Many tests did not break the WRONG solution yet, so the bug is subtle. Do NOT write code now.
Compare the WRONG solution with the reference solution and with the statement, statement by statement.
For every place where their behaviour can differ, write: (1) the exact input condition that triggers it,
(2) what the wrong solution does differently there (wrong answer, crash, slowness), (3) a concrete small input
that satisfies the condition. Consider integer overflow and types, off-by-one and loop bounds, special values
(0, 1, maximum, negative, equal elements, duplicates), empty or single-element cases, ordering and ties,
precision, uninitialised or stale state between test cases, recursion depth, worst-case running time.
{_py_hint() if wrong.lang == "py" else ""}{_verdict_note(wa_ok)}List at least 5 candidates, most likely first. Skip the ideas the previous attempts already refuted.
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
{_py_hint() if wrong.lang == "py" else ""}{_verdict_note(wa_ok)}Every input must satisfy all constraints of the statement. Use only `rng` for randomness. `import random` at the top.
Reply with exactly ONE ```python block that defines both functions, and write nothing after it: build the inputs
with loops (itertools.product etc.), never list them literally.
"""


def tests_fix(error: str) -> str:
    return f"""Your code failed or produced invalid inputs:
{error}

Fix it and answer with the full corrected code in one ```python block."""
