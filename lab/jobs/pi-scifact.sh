#!/usr/bin/env bash
# Prepare the data, score the baselines, run the three agents in parallel, score
# each submission, audit each run, and copy the small files into lab/results.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
res="$here/../results/pi-scifact"
cd "$here/../src"
python3 "$here/pi-scifact-prepare.py"
for b in bm25 frozen; do
  [[ -f "$res/baselines/$b/metrics.json" ]] || python3 -m pager_pi.score "$b" "$res/baselines/$b"
done
runs=(deepseek-v4.1-flash-01:deepseek/deepseek-v4.1-flash glm-5.3-flash-01:z-ai/glm-5.3-flash minimax-m3.1-flash-01:minimax/minimax-m3.1-flash)
for r in "${runs[@]}"; do
  python3 -m pager_pi.launch --name "${r%%:*}" --model "${r#*:}" > "$res/${r%%:*}.launch.out" 2>&1 &
done
wait
for r in "${runs[@]}"; do
  n=${r%%:*}
  python3 -m pager_pi.collect "$n"
done
