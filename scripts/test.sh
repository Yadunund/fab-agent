#!/usr/bin/env bash
# The test suites, each in its own environment: the second runs even when the first fails, and the exit code is non-zero when either fails.
cd "$(dirname "$0")/.."
status=0
pixi run test-cad || status=1
pixi run test-views || status=1
pixi run test-scan || status=1
exit $status
