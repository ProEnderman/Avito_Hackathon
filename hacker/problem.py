"""Loading a problem directory: statement, limits, samples, correct and wrong solutions.

Expected layout (one directory per problem):
    problems/<id>/statement.md
    problems/<id>/<id>-correct.{cpp,py}
    problems/<id>/<id>-<k>.{cpp,py}        # wrong solutions
    problems/<id>/limits.json              # optional override: {"time_limit": 2, "memory_mb": 256}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

LANG_BY_EXT = {".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".py": "py"}


@dataclass
class Solution:
    name: str          # e.g. "3-2" or "3-correct"
    path: Path
    lang: str          # "cpp" | "py"

    @property
    def source(self) -> str:
        return self.path.read_text(encoding="utf-8", errors="replace")


@dataclass
class Problem:
    id: str
    dir: Path
    title: str
    statement: str
    time_limit: float
    memory_mb: int
    samples: list[tuple[str, str]]
    correct: Solution
    wrongs: list[Solution] = field(default_factory=list)


_LIMITS_RE = re.compile(r"([\d]+(?:[.,]\d+)?)\s*секунд", re.IGNORECASE)
_MEM_RE = re.compile(r"(\d+)\s*(?:МиБ|MiB|МБ|MB)", re.IGNORECASE)
_SAMPLE_RE = re.compile(
    r"\*\*Ввод\*\*\s*```[^\n]*\n(.*?)```\s*\*\*Вывод\*\*\s*```[^\n]*\n(.*?)```",
    re.DOTALL,
)


def _parse_limits(text: str) -> tuple[float, int]:
    head = "\n".join(text.splitlines()[:15])
    tl = _LIMITS_RE.search(head)
    ml = _MEM_RE.search(head)
    time_limit = float(tl.group(1).replace(",", ".")) if tl else 2.0
    memory_mb = int(ml.group(1)) if ml else 256
    return time_limit, memory_mb


def _parse_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _sort_key(sol: Solution) -> tuple[int, str]:
    tail = sol.name.rsplit("-", 1)[-1]
    return (int(tail), "") if tail.isdigit() else (10**9, tail)


def load_problem(directory: Path) -> Problem:
    directory = Path(directory)
    pid = directory.name
    statement = (directory / "statement.md").read_text(encoding="utf-8")
    time_limit, memory_mb = _parse_limits(statement)
    override = directory / "limits.json"
    if override.exists():
        data = json.loads(override.read_text(encoding="utf-8"))
        time_limit = float(data.get("time_limit", time_limit))
        memory_mb = int(data.get("memory_mb", memory_mb))

    correct: Solution | None = None
    wrongs: list[Solution] = []
    for path in sorted(directory.iterdir()):
        lang = LANG_BY_EXT.get(path.suffix)
        if lang is None:
            continue
        sol = Solution(name=path.stem, path=path, lang=lang)
        if path.stem.endswith("correct"):
            correct = sol
        else:
            wrongs.append(sol)
    if correct is None:
        raise FileNotFoundError(f"{directory}: no *-correct solution")

    samples = [(i, o) for i, o in _SAMPLE_RE.findall(statement)]
    return Problem(
        id=pid,
        dir=directory,
        title=_parse_title(statement, pid),
        statement=statement,
        time_limit=time_limit,
        memory_mb=memory_mb,
        samples=samples,
        correct=correct,
        wrongs=sorted(wrongs, key=_sort_key),
    )


def load_problems(root: Path, only: set[str] | None = None) -> list[Problem]:
    dirs = [d for d in Path(root).iterdir() if d.is_dir() and (d / "statement.md").exists()]
    dirs.sort(key=lambda d: (0, int(d.name)) if d.name.isdigit() else (1, d.name))
    return [load_problem(d) for d in dirs if only is None or d.name in only]
