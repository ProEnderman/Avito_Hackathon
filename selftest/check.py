"""Compare the selftest outcome with the expected table (exit code 1 on mismatch)."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / ".out"
# None = the "wrong" solution is actually correct (or unbreakable): it must stay unbroken.
EXPECTED = {
    "t1": {"t1-1": "WA", "t1-2": "WA", "t1-3": "TLE", "t1-4": "RE"},   # enum, overflow, O(n^2), n == 1
    "t2": {"t2-1": "WA", "t2-2": None},                                # multi-answer; t2-2 is correct
    "t3": {"t3-1": "WA", "t3-2": None},   # uniqueness reply unparseable + printing checker: no false WA
    "t4": {"t4-1": "WA", "t4-2": "OLE", "t4-3": None},                # no validator: samples still count
    "t5": {"t5-1": "TLE"},                # quadratic validator is repaired, then the max test is usable
}


def main() -> int:
    bad = []
    for pid, row in EXPECTED.items():
        for pair, want in row.items():
            meta = OUT / pid / f"{pair}.json"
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
    print("selftest:", "PASSED" if not bad else f"FAILED {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
