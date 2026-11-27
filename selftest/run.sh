#!/usr/bin/env bash
# Self-test of the system on our own toy problems (not contest problems), no model needed:
#   1) unit tests of the infrastructure (runner, helper driver, parsers, submit, LLM client vs a fake API);
#   2) the whole pipeline with canned model answers (LLM_BASE_URL=mock:...), then a check of the outcome.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 selftest/unit.py
export LLM_BASE_URL="mock:selftest/mock"
export OUT_DIR="selftest/.out" RUNS_DIR="selftest/.runs" BUILD_DIR="selftest/.build"
export STRESS_SECONDS="${STRESS_SECONDS:-6}" ANALYSIS_ROUNDS="${ANALYSIS_ROUNDS:-4}" CONFIRM_RUNS=2
export HELPER_JOB_SECONDS=3 PROBLEM_WORKERS=5
rm -rf selftest/.out selftest/.runs
python3 -m hacker --problems selftest/problems run --run-id selftest
python3 selftest/check.py
