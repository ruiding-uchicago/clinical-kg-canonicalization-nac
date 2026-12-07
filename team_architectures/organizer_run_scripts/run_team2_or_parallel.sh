#!/usr/bin/env bash
# Parallel OR drainage for team2 v5_1 — same OpenRouter key, disjoint res-id subsets.
# Existing OR run keeps going; resume logic prevents conflicts.

set -uo pipefail

ROOT="/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM"
VENV="/tmp/hackathon_eval_venv"

cd "$ROOT"
source "$VENV/bin/activate"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p ./team2_or_logs

run_lane() {
  local label="$1"; shift
  echo "[$(date +%H:%M:%S)] [$label] starting on res-ids: $*"
  python -m Clinical_KG_OS_LLM.kg_extraction_v5_1 --output ./team2_v51_kg --res-ids "$@" \
    > "./team2_or_logs/$label.log" 2>&1
  echo "[$(date +%H:%M:%S)] [$label] DONE (exit=$?)"
}

# Two extra OR lanes, taking late + corrupted RES IDs so the existing
# OR process (currently around RES0203) can focus on the early/mid range.
run_lane "or_lane_X" RES0205 RES0212 RES0213 RES0214 &
PID_X=$!
run_lane "or_lane_Y" RES0215 RES0216 RES0217 &
PID_Y=$!

echo "[$(date +%H:%M:%S)] Lanes launched: X=$PID_X  Y=$PID_Y"
wait $PID_X $PID_Y

echo
echo "==== OR parallel lanes done ===="
ls -1 "./team2_v51_kg" | grep "_v5_1.json$" | sort
