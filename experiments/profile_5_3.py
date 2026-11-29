"""Collect trie traversal counts for archive candidate 5-3 during targeted rounds."""
from __future__ import annotations

import re
import threading
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

from hacker import prompts
from hacker.judge import CPU_SLOTS, TIMING_LOCK, Outcome
from hacker.problem import Problem, Solution
from hacker.runner import executable, run_cmd
from hacker.strategies import Context, sha1


PROFILE_LINE = re.compile(
    r"PROFILE_5_3 roots=(\d+) visits=(\d+) zero_mask_double_branches=(\d+) early_prunes=(\d+)"
)
_installed = False

PROFILE_GUIDANCE = """
## Trie traversal measurements for 5-3

Prioritize testing whether the work in `query` can cause a time limit failure. When a previous observation includes
a trie profile, `roots` counts top-level queries, `visits` counts all calls including calls that immediately prune,
`zero_mask_double_branches` counts zero-mask nodes that traversed both children, and `early_prunes` counts calls
that stopped at the upper-bound check. The original executable supplies the CPU times and verdicts.

Use the latest measurements to decide which input families to redesign or scale. Compare total visits and visits
per root (when roots is positive) at small, intermediate, and large sizes where available. Account for changes in
branching and pruning, and check the original CPU times. Keep every test within the exact statement constraints
and the input-byte cap when specified. Discard any idea that requires an invalid input.
"""


def instrument(source: str) -> str:
    """Return an instrumented copy of the archive C++ source, checking each insertion point."""
    patches = (
        (
            "struct trie{\n",
            "static unsigned long long profile_roots, profile_visits, profile_double, profile_prunes;\n"
            "\nstruct trie{\n",
        ),
        (
            "}inline void query(int l,int r,int bit,int x,int msk,int cur,int &maxn) {\n",
            "}inline void query(int l,int r,int bit,int x,int msk,int cur,int &maxn) {\n"
            "\t\t++profile_visits;\n"
            "\t\tif(bit==17) ++profile_roots;\n",
        ),
        (
            "if(cur+temp<=maxn) return;",
            "if(cur+temp<=maxn) {++profile_prunes;return;}",
        ),
        (
            "\t\tif(!((msk>>bit)&1)) {\n"
            "\t\t\tfor(int b:{0,1}) {\n"
            "\t\t\t\tint cnt=tree[tree[r].ch[b]].cnt-tree[tree[l].ch[b]].cnt;\n"
            "\t\t\t\tif(cnt) query(tree[l].ch[b],tree[r].ch[b],bit-1,x,msk,cur,maxn);\n"
            "\t\t\t}\n",
            "\t\tif(!((msk>>bit)&1)) {\n"
            "\t\t\tint branches=0;\n"
            "\t\t\tfor(int b:{0,1}) {\n"
            "\t\t\t\tint cnt=tree[tree[r].ch[b]].cnt-tree[tree[l].ch[b]].cnt;\n"
            "\t\t\t\tif(cnt) {\n"
            "\t\t\t\t\t++branches;\n"
            "\t\t\t\t\tquery(tree[l].ch[b],tree[r].ch[b],bit-1,x,msk,cur,maxn);\n"
            "\t\t\t\t}\n"
            "\t\t\t}\n"
            "\t\t\tprofile_double += branches==2;\n",
        ),
        (
            "\t\t}cout<<ans<<'\\n';\n\t}\n\treturn 0;\n",
            "\t\t}cout<<ans<<'\\n';\n\t}\n"
            '    cerr << "PROFILE_5_3 roots=" << profile_roots << " visits=" << profile_visits\n'
            '         << " zero_mask_double_branches=" << profile_double\n'
            '         << " early_prunes=" << profile_prunes << \'\\n\';\n'
            "\treturn 0;\n",
        ),
    )
    if "PROFILE_5_3" in source:
        raise ValueError("5-3 source is already instrumented")
    for anchor, replacement in patches:
        if source.count(anchor) != 1:
            raise ValueError(f"5-3 source does not match profiling anchor {anchor.strip().splitlines()[0]!r}")
        source = source.replace(anchor, replacement, 1)
    return source


def install() -> None:
    """Attach optional diagnostics to validated, passed targeted outcomes for archive 5-3."""
    global _installed
    if _installed:
        return

    original = Context.try_break
    lock = threading.Lock()
    command: list[str] | None = None
    compile_attempted = False
    cache: dict[str, str | None] = {}

    @wraps(original)
    def try_break(self: Context, wrong: Solution, test: str, strategy: str,
                  already_valid: bool = False, trusted: bool = False) -> Outcome:
        nonlocal command, compile_attempted
        outcome = original(self, wrong, test, strategy, already_valid, trusted)
        if (wrong.name != "5-3" or wrong.lang != "cpp" or not strategy.startswith("targeted-")
                or outcome.status != "PASSED" or self.judge.validator is None
                or outcome.detail.startswith(("the official judge did not accept", "inconclusive:"))):
            return outcome

        with lock:
            if not compile_attempted:
                compile_attempted = True
                try:
                    with TemporaryDirectory(prefix="profile-5-3-") as directory:
                        source = Path(directory) / "5-3-profile.cpp"
                        source.write_text(instrument(wrong.source), encoding="utf-8")
                        with TIMING_LOCK.shared(), CPU_SLOTS:
                            command = executable(Solution(source.stem, source, "cpp"))
                except (OSError, RuntimeError, ValueError) as exc:
                    self.log(f"5-3 profile unavailable: {exc}")
            if command is None:
                return outcome

            digest = sha1(test)
            if digest not in cache:
                cache[digest] = None
                try:
                    with TIMING_LOCK.shared(), CPU_SLOTS:
                        result = run_cmd(command, test, cpu_limit=2 * self.judge.tle_limit(wrong.name),
                                         memory_mb=self.p.memory_mb)
                    matches = [line for line in result.stderr.splitlines() if PROFILE_LINE.fullmatch(line)]
                    if result.ok and len(matches) == 1:
                        cache[digest] = matches[0].replace("PROFILE_5_3", "5-3 trie profile:", 1)
                    else:
                        reason = "missing or duplicate counter line" if result.ok else result.verdict
                        self.event("trie_profile_skipped", wrong=wrong.name, sha=digest, reason=reason)
                except (OSError, RuntimeError, ValueError) as exc:
                    self.event("trie_profile_skipped", wrong=wrong.name, sha=digest, reason=str(exc))
            if cache[digest] is not None:
                outcome.profile = cache[digest]
        return outcome

    def with_guidance(prompt):
        @wraps(prompt)
        def wrapper(p: Problem, wrong: Solution, *args, **kwargs) -> str:
            result = prompt(p, wrong, *args, **kwargs)
            if wrong.name == "5-3" and wrong.lang == "cpp":
                return result + "\n" + PROFILE_GUIDANCE
            return result
        return wrapper

    Context.try_break = try_break
    prompts.deep_analysis = with_guidance(prompts.deep_analysis)
    prompts.targeted = with_guidance(prompts.targeted)
    prompts.round_review = with_guidance(prompts.round_review)
    _installed = True
