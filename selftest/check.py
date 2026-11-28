"""Compare the selftest outcome with the expected table (exit code 1 on mismatch).

    python3 selftest/check.py                       # the found tests in selftest/.out
    python3 selftest/check.py --export DIR [--out OUT] [--partial]  # one test per wrong solution in DIR
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# None = the "wrong" solution is actually correct (or unbreakable): it must stay unbroken.
EXPECTED = {
    "t1": {"t1-1": "WA", "t1-2": "WA", "t1-3": "TLE", "t1-4": "RE"},   # enum, overflow, O(n^2), n == 1
    "t2": {"t2-1": "WA", "t2-2": None},                                # multi-answer; t2-2 is correct
    "t3": {"t3-1": "WA", "t3-2": None},   # uniqueness reply unparseable + printing checker: no false WA
    "t4": {"t4-1": "WA", "t4-2": "OLE", "t4-3": None},                # no validator: samples still count
    "t5": {"t5-1": "TLE"},                # quadratic validator is repaired, then the max test is usable
}


def check_found(out: Path) -> list[str]:
    bad = []
    for pid, row in EXPECTED.items():
        for pair, want in row.items():
            meta = out / pid / f"{pair}.json"
            got = None
            if meta.exists():
                d = json.loads(meta.read_text())
                solid = d.get("validated") and d.get("confirmed") == d.get("runs") and not (
                    d.get("platform_risk") or d.get("disputed") or d.get("uncertain"))
                got = d["verdict"] if solid else f"{d['verdict']}(not solid)"
            status = "ok" if got == want else "MISMATCH"
            if got != want:
                bad.append(pair)
            print(f"{status:8} {pair}: expected {want}, got {got}")
    return bad


def check_export(dest: Path, out: Path, partial: bool = False) -> list[str]:
    """Exactly one <pair>.in per wrong solution; a broken pair exports its found counter-test (`partial`: a run
    stopped early may not have broken it yet, but an exported find must still be the stored one)."""
    bad = []
    try:
        manifest = json.loads((dest / "manifest.json").read_text())["tests"]
    except (OSError, ValueError, KeyError):
        print(f"MISSING  {dest}/manifest.json")
        return ["manifest"]
    pairs = {pair for row in EXPECTED.values() for pair in row}
    extra = sorted(p.stem for p in dest.glob("*.in") if p.stem not in pairs)
    if extra:
        bad += extra
        print(f"MISMATCH unexpected files in {dest}: {extra}")
    for pid, row in EXPECTED.items():
        for pair, want in row.items():
            test, info = dest / f"{pair}.in", manifest.get(pair, {})
            found = out / pid / f"{pair}.txt"
            if not test.exists() or not test.read_bytes().strip():
                ok, why = False, "no test file"
            elif want is not None and (info.get("source") == "found" or not partial):
                ok = info.get("source") == "found" and found.exists() and found.read_bytes() == test.read_bytes()
                why = f"{info.get('source')} {info.get('verdict')}"
            elif want is not None:
                ok, why = info.get("source") in ("slow", "sample"), f"{info.get('source')} (not broken yet)"
            else:
                ok, why = info.get("source") in ("slow", "sample"), str(info.get("source"))
            if not ok:
                bad.append(pair)
            print(f"{'ok' if ok else 'MISMATCH':8} export {pair}.in: {why}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / ".out"))
    ap.add_argument("--export", metavar="DIR", help="check an export directory instead of the found tests")
    ap.add_argument("--partial", action="store_true", help="with --export: the run was stopped early")
    args = ap.parse_args()
    out = Path(args.out)
    bad = check_export(Path(args.export), out, args.partial) if args.export else check_found(out)
    print("selftest:" if not args.export else "export:", "PASSED" if not bad else f"FAILED {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
