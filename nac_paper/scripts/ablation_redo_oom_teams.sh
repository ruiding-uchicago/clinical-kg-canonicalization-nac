#!/usr/bin/env bash
# Sequentially re-run ablation graphrag_qa for teams that OOM'd.
# After current GPU jobs (threshold sweep judge phase) free up, run team2-team6 one at a time.

set -uo pipefail

VENV="/tmp/hackathon_eval_venv"
INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
OUT_BASE="/home/ruiding/Hackathon2026/nac_paper/results/nac_ablation"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"

source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

# Wait for threshold sweep + initial ablation team1 to clear GPU
echo "[$(date +%H:%M:%S)] waiting for current GPU jobs to clear..."
until [ "$(ps -ef | grep graphrag_qa | grep -v grep | grep python | wc -l)" -eq 0 ]; do
  sleep 15
done
echo "[$(date +%H:%M:%S)] GPU clear"
sleep 5  # buffer

# Sequential graphrag_qa for the OOM'd teams
for t in team2 team3 team4 team5 team6; do
  outdir="$OUT_BASE/$t"
  echo "[$(date +%H:%M:%S)] [$t] graphrag_qa (sequential)"
  python -m Clinical_KG_OS_LLM.graphrag_qa_pipeline \
    --kg "$outdir/kg.json" \
    --bundle "$BUNDLE" \
    --output "$outdir/qa_results" \
    > "$outdir/qa.log" 2>&1
  echo "[$(date +%H:%M:%S)] [$t] graphrag_qa done"
done

# Judges in parallel (CPU/API only, not GPU)
echo
echo "[$(date +%H:%M:%S)] launching judges in parallel for team2-6"
PIDS=()
for t in team2 team3 team4 team5 team6; do
  outdir="$OUT_BASE/$t"
  nohup python -m Clinical_KG_OS_LLM.llm_judge_batch_parallel \
    --results-dir "$outdir/qa_results" \
    --bundle-dir "$BUNDLE" \
    --output-dir "$outdir/judge_scores" \
    --trials 1 \
    > "$outdir/judge.log" 2>&1 &
  PIDS+=($!)
done
echo "Launched ${#PIDS[@]} judges: ${PIDS[*]}"
wait
echo "[$(date +%H:%M:%S)] All judges done"

echo
for t in team1 team2 team3 team4 team5 team6; do
  e=$(ls "$OUT_BASE/$t/judge_scores"/*_ensemble_*.json 2>/dev/null | wc -l)
  echo "  $t: $e ensemble"
done
