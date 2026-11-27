#!/usr/bin/env bash
# Runs the scripted smoke test of the agent loop. Needs Python 3.9+ and PyYAML.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
run="${1:-run-$(date +%Y%m%d-%H%M%S)}"
cd "$here/../src"
python3 -m pager --config "$here/agent-loop-smoke.yaml" --run-dir "$here/../results/agent-loop-smoke/$run"
