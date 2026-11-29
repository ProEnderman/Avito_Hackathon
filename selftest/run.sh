#!/usr/bin/env bash
# Self-test of the system on our own toy problems (not contest problems), no model needed:
#   1) unit tests of the infrastructure (runner, helper driver, parsers, submit, LLM client vs a fake API);
#   2) the whole pipeline with canned model answers (LLM_BASE_URL=mock:...), then a check of the outcome;
#   3) the final's output: exactly one test per wrong solution (`export`, and `final` stopped by its time budget);
#   4) the closed-testing mode: `run --time-budget` on a .zip of the problems ends by budget + grace.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 selftest/unit.py
export LLM_BASE_URL="mock:selftest/mock"
export OUT_DIR="selftest/.out" RUNS_DIR="selftest/.runs" BUILD_DIR="selftest/.build"
export STRESS_SECONDS="${STRESS_SECONDS:-6}" ANALYSIS_ROUNDS="${ANALYSIS_ROUNDS:-4}" CONFIRM_RUNS=2
export HELPER_JOB_SECONDS=3 PROBLEM_WORKERS=5
rm -rf selftest/.out selftest/.runs selftest/.out-final selftest/.runs-final selftest/.out-budget \
  selftest/.runs-budget
python3 -m hacker --problems selftest/problems run --run-id selftest
python3 selftest/check.py
python3 -m hacker --problems selftest/problems export --dest selftest/.out/final
python3 selftest/check.py --export selftest/.out/final
OUT_DIR="selftest/.out-final" RUNS_DIR="selftest/.runs-final" \
  python3 -m hacker --problems selftest/problems final --dest selftest/.out-final/final --time-budget 8 --grace 5 \
  --export-interval 2
python3 selftest/check.py --export selftest/.out-final/final --out selftest/.out-final --partial
mkdir -p selftest/.out-budget
python3 -c "import shutil; shutil.make_archive('selftest/.out-budget/problems', 'zip', 'selftest', 'problems')"
start=$(date +%s)
OUT_DIR="selftest/.out-budget" RUNS_DIR="selftest/.runs-budget" \
  python3 -m hacker --problems selftest/.out-budget/problems.zip run --time-budget 12 --grace 6
elapsed=$(( $(date +%s) - start ))
if [ "$elapsed" -gt 30 ]; then echo "budget: FAILED (${elapsed}s for a 12s budget + 6s grace)"; exit 1; fi
echo "budget: PASSED (${elapsed}s for a 12s budget + 6s grace)"
