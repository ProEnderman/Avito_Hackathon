from pathlib import Path
from datetime import datetime
import os
import sys

root = Path(__file__).resolve().parents[1]
run = root / "runs" / datetime.now().strftime("neutral-single-8-5-%Y%m%d-%H%M%S-%f")
sys.path.insert(0, str(root))
os.chdir(root)
out = run / "out"
out.mkdir(parents=True, exist_ok=False)
os.environ.update(OUT_DIR=str(out), LLM_CONCURRENCY="1", LLM_PAUSE_WAIT="600", LLM_MAX_TOKENS="12000", LLM_LONG_MAX_TOKENS="16384")

from hacker import prompts as p
from hacker.__main__ import main
from hacker.problem import load_problems

p.SIZES = """Use tiny, small, medium and large for increasing sizes within the problem constraints."""
p.GEN_FOCUS["edge"] = "Use the bounds specified in the problem."
p._diff = lambda problem, wrong: ""
p._reference = lambda problem, wrong: p._code("Reference solution", problem.correct)
original_enum = p.targeted_exhaustive
def neutral_enum(*args, **kwargs):
    prompt = original_enum(*args, **kwargs)
    a = prompt.index(" (e.g. all arrays")
    b = prompt.index("). Choose the dimensions", a)
    return prompt[:a] + prompt[b+1:]
p.targeted_exhaustive = neutral_enum

pairs = {"8-5"}
checked = set()
for problem in load_problems(root/"problems", {"8"}):
    for wrong in problem.wrongs:
        if wrong.name not in pairs:
            continue
        templates = [p.SYSTEM,p.generator(problem),p.generator(problem,"edge"),p.validator(problem),
                     p.deep_analysis(problem,wrong,4,""),p.targeted_exhaustive(problem,wrong,4,""),
                     p.targeted(problem,wrong,"deep",4,"")]
        for template in templates:
            fixed = template
            for source in (problem.statement,problem.correct.source,wrong.source):
                fixed = fixed.replace(source.strip(),"")
            for phrase in ("diamond","ромб","range(10000)","z = 300","shortest paths","fibonacci","residue","long chain"):
                assert phrase not in fixed.lower(), (wrong.name,phrase)
        checked.add(wrong.name)
assert checked == pairs == {'8-5'}
from hacker.config import SETTINGS
assert SETTINGS.llm_concurrency == 1
print('LLM concurrency:', SETTINGS.llm_concurrency, 'pause wait:', SETTINGS.llm_pause_wait, flush=True)
print("Checked neutral instructions for",sorted(checked),flush=True)
sys.argv = ["hacker","run","--pairs","8-5","--focus","deep,exhaustive","--fresh-assets","--force","--run-id",run.name]
main()
