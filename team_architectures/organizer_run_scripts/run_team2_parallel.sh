#!/usr/bin/env bash
# Drain team2's v5_1 extraction queue using 3 Z.AI Coding lanes in parallel.
# Existing OpenRouter run can keep going — write conflicts are prevented by
# v5_1's per-transcript .exists() resume check.

set -uo pipefail

ROOT="/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM"
WRAPPER="/home/ruiding/Hackathon2026/participant_submissions/run_team2_zai_subset.py"
VENV="/tmp/hackathon_eval_venv"
OUTPUT="./team2_v51_kg"

cd "$ROOT"
source "$VENV/bin/activate"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# ── Three Z.AI Coding keys ───────────────────────────────────────────────
KEY_A="3a300b3c6e0e4fdbbcf33b268ad4c3fc.gnmgPNrw9auEH5at"   # may be overloaded — try anyway
KEY_B="e49ded9333844870b3dd61022fd4e876.9Z2kgd73u3Y0uyP4"
KEY_C="9111589c585542b7b75b321d1cb9173e.GdnQPj9RsOIbWn2e"

# ── Subset assignment (LATER res-ids; OR run will SKIP these when it gets there) ─
SUB_A=(RES0205 RES0206 RES0207 RES0208)
SUB_B=(RES0209 RES0210 RES0211 RES0212)
SUB_C=(RES0213 RES0214 RES0215 RES0216 RES0217)

mkdir -p ./team2_zai_logs

run_lane() {
  local label="$1" key="$2"; shift 2
  echo "[$(date +%H:%M:%S)] [$label] starting on res-ids: $*"
  ZAI_KEY="$key" python3 "$WRAPPER" --output "$OUTPUT" --res-ids "$@" \
    > "./team2_zai_logs/$label.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] [$label] DONE (exit=$rc)"
}

run_lane "lane_A" "$KEY_A" "${SUB_A[@]}" &
PID_A=$!
run_lane "lane_B" "$KEY_B" "${SUB_B[@]}" &
PID_B=$!
run_lane "lane_C" "$KEY_C" "${SUB_C[@]}" &
PID_C=$!

echo "[$(date +%H:%M:%S)] Lanes launched: A=$PID_A  B=$PID_B  C=$PID_C"
echo "Tail logs:  tail -f $ROOT/team2_zai_logs/lane_*.log"
echo

wait $PID_A $PID_B $PID_C

echo
echo "==== Z.AI lanes done ===="
ls -1 "$OUTPUT" 2>/dev/null | grep "_v5_1.json" | sort
echo
echo "Total transcript files:"
ls -1 "$OUTPUT" 2>/dev/null | grep -c "_v5_1.json" || echo 0
echo
echo "(The original OpenRouter run continues independently and will SKIP any RES already done by Z.AI lanes.)"
