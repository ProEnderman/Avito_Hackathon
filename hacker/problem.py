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
import tempfile
import zipfile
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
    if correct.name.endswith("-correct") and len(correct.name) > len("-correct"):
        pid = correct.name[:-len("-correct")]  # the id the pair names use, whatever the folder is called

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


def _unzip(archive: Path) -> Path:
    """Unpack a problem archive into a fresh temporary folder (no member may land outside it)."""
    dest = Path(tempfile.mkdtemp(prefix=f"problems-{archive.stem}-"))
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"{archive}: unsafe path in the archive: {member.filename}")
        z.extractall(dest)
    return dest


def find_problem_dirs(path: Path) -> list[Path]:
    """Problem folders (each with statement.md) given a folder of problems, one problem folder, or a .zip archive
    of either; nested folders (e.g. an archive with a top folder) are searched up to three levels deep."""
    path = Path(path).expanduser()
    if path.is_file() and zipfile.is_zipfile(path):
        path = _unzip(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{path}: neither a folder nor a .zip archive of problems")
    if (path / "statement.md").exists():
        return [path]
    for pattern in ("*/statement.md", "*/*/statement.md", "*/*/*/statement.md"):
        found = sorted({s.parent for s in path.glob(pattern) if "__MACOSX" not in s.parts})
        if found:
            return found
    return []


def load_problems(root: Path | str, only: set[str] | None = None) -> list[Problem]:
    """`root`: a folder of problems, one problem folder or a .zip archive; several, comma-separated."""
    problems: dict[str, Problem] = {}
    for part in str(root).split(","):
        if not part.strip():
            continue
        for d in find_problem_dirs(Path(part.strip())):
            p = load_problem(d)
            if (only is None or p.id in only) and p.id not in problems:
                problems[p.id] = p
    return sorted(problems.values(), key=lambda p: (0, int(p.id)) if p.id.isdigit() else (1, p.id))
