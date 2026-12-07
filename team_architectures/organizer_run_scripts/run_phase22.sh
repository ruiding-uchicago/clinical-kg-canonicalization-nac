#!/usr/bin/env bash
# Phase 2.2 — LLM-as-Judge for the 6 teams. Trials=1 per organizer decision.
# Run from anywhere; uses absolute paths.

set -uo pipefail

INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
VENV="/tmp/hackathon_eval_venv"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"
TRIALS=1

source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

# Teams to judge (each must have $INTERNAL/eval_runs/<team>/qa_results/RES*/RES*_answers.json)
TEAMS=("$@")
if [ ${#TEAMS[@]} -eq 0 ]; then
  TEAMS=(team1 team3 team4 team5_v3 team6 team2_v5_1)
fi

run_judge() {
  local team="$1"
  local results_dir="$INTERNAL/eval_runs/$team/qa_results"
  local output_dir="$INTERNAL/eval_runs/$team/judge_scores"
  if [ ! -d "$results_dir" ]; then
    echo "[$(date +%H:%M:%S)] [$team] SKIP — no QA results dir at $results_dir"
    return
  fi
  echo "[$(date +%H:%M:%S)] [$team] judge starting"
  python -m Clinical_KG_OS_LLM.llm_judge_batch_parallel \
    --results-dir "$results_dir" \
    --bundle-dir "$BUNDLE" \
    --output-dir "$output_dir" \
    --trials "$TRIALS" \
    > "$INTERNAL/eval_runs/$team/judge.log" 2>&1
  echo "[$(date +%H:%M:%S)] [$team] judge DONE (exit=$?)"
}

# Launch in parallel — 4 different premium APIs per team, plenty of capacity.
PIDS=()
for t in "${TEAMS[@]}"; do
  run_judge "$t" &
  PIDS+=($!)
  echo "  $t -> PID $!"
done

echo
echo "[$(date +%H:%M:%S)] Waiting for ${#PIDS[@]} judge processes..."
wait

echo
echo "==== Phase 2.2 DONE ===="
for t in "${TEAMS[@]}"; do
  d="$INTERNAL/eval_runs/$t/judge_scores"
  if [ -d "$d" ]; then
    n=$(ls "$d"/RES*/*.json 2>/dev/null | wc -l)
    echo "  $t: $n judge_score files"
  fi
done
