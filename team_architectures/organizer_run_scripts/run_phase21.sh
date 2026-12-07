#!/usr/bin/env bash
# Phase 2.1 — graphrag_qa generation across teams, parallelized over OpenRouter + Z.AI Coding.
# Usage: bash run_phase21.sh
# Edit the TEAM_OR / TEAM_ZAI arrays below to adjust which teams go through which endpoint.

set -uo pipefail

INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
VENV="/tmp/hackathon_eval_venv"
OUT_BASE="$INTERNAL/eval_runs"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"

# ── Teams to route via OpenRouter (faster ~3s/call) ────────────────────────
# format: name|kg_path
TEAM_OR=(
  "team3|/home/ruiding/Hackathon2026/participant_submissions/team3_extracted/LLM_team3/Data-Geeks-main/Clinical_KG_OS_LLM/data/submission/unified_graph_Data_Geeks.json"
  "team4|/home/ruiding/Hackathon2026/participant_submissions/team4_extracted/LLM_team4/Complete repo (including all our files)/unified_graph.json"
  "team6|/home/ruiding/Hackathon2026/participant_submissions/team6_extracted/LLM_team6/Clinical_KG_OS_LLM/EIR_260426/eir_results/v10_for_organizer/260427_082723/unified_graph_v10_260427_082723_canonicalized.json"
)

# ── Teams to route via Z.AI Coding (~6s/call, free under your subscription) ─
TEAM_ZAI=(
  "team5_v3|/home/ruiding/Hackathon2026/participant_submissions/team5/my_kg_team5_v3_merged/unified_graph_team5.json"
)

# (Add team1 + team2_v51 here once their extraction completes; just append "name|path" lines.)

mkdir -p "$OUT_BASE"

source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

run_or() {
  local label="$1" kg="$2"
  echo "[$(date +%H:%M:%S)] [OR] starting $label"
  python -m Clinical_KG_OS_LLM.graphrag_qa_pipeline \
    --kg "$kg" \
    --bundle "$BUNDLE" \
    --output "$OUT_BASE/$label/qa_results" \
    > "$OUT_BASE/$label/qa.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] [OR] DONE $label (exit=$rc)"
}

run_zai() {
  local label="$1" kg="$2"
  echo "[$(date +%H:%M:%S)] [ZAI] starting $label"
  python run_qa_via_zai.py \
    --kg "$kg" \
    --bundle "$BUNDLE" \
    --output "$OUT_BASE/$label/qa_results" \
    > "$OUT_BASE/$label/qa.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] [ZAI] DONE $label (exit=$rc)"
}

# Sequential within each lane, lanes parallel
(
  for entry in "${TEAM_OR[@]}"; do
    label="${entry%%|*}"; kg="${entry#*|}"
    mkdir -p "$OUT_BASE/$label"
    run_or "$label" "$kg"
  done
) &
PID_OR=$!

(
  for entry in "${TEAM_ZAI[@]}"; do
    label="${entry%%|*}"; kg="${entry#*|}"
    mkdir -p "$OUT_BASE/$label"
    run_zai "$label" "$kg"
  done
) &
PID_ZAI=$!

echo "[$(date +%H:%M:%S)] OpenRouter lane PID=$PID_OR  Z.AI lane PID=$PID_ZAI"
echo "Tail logs:  tail -f $OUT_BASE/<team>/qa.log"
echo

wait $PID_OR
wait $PID_ZAI

echo
echo "==== Phase 2.1 DONE ===="
for entry in "${TEAM_OR[@]}" "${TEAM_ZAI[@]}"; do
  label="${entry%%|*}"
  summary="$OUT_BASE/$label/qa_results/summary.json"
  if [ -f "$summary" ]; then
    pat=$(python3 -c "import json;d=json.load(open('$summary'));print(d.get('total_transcripts','?'),'patients,',d.get('total_questions','?'),'questions,',round(d.get('total_time_s',0),1),'s')")
    echo "  $label: $pat"
  else
    echo "  $label: ✗ no summary (check $OUT_BASE/$label/qa.log)"
  fi
done
