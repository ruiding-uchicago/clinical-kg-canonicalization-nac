#!/usr/bin/env bash
# Run graphrag_qa + llm_judge on each of the 6 NAC-canonicalized KGs.
# Output structure mirrors eval_runs/<team>: qa_results/ + judge_scores/
# under /home/ruiding/Hackathon2026/nac_paper/results/nac_eval/<team>/

set -uo pipefail

VENV="/tmp/hackathon_eval_venv"
INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
NAC_KGS="/home/ruiding/Hackathon2026/nac_paper/results/nac_kgs"
OUT_BASE="/home/ruiding/Hackathon2026/nac_paper/results/nac_eval"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"

mkdir -p "$OUT_BASE"
source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

# Run graphrag_qa for all 6 teams in parallel
echo "═══════════ Phase 1: graphrag_qa on 6 NAC KGs (parallel) ═══════════"
PIDS=()
for t in team1 team2 team3 team4 team5 team6; do
  mkdir -p "$OUT_BASE/$t"
  echo "[$(date +%H:%M:%S)] [$t] starting QA"
  nohup python -m Clinical_KG_OS_LLM.graphrag_qa_pipeline \
    --kg "$NAC_KGS/${t}_nac.json" \
    --bundle "$BUNDLE" \
    --output "$OUT_BASE/$t/qa_results" \
    > "$OUT_BASE/$t/qa.log" 2>&1 &
  PIDS+=($!)
done
echo "Launched ${#PIDS[@]} graphrag_qa processes: ${PIDS[*]}"
wait
echo "[$(date +%H:%M:%S)] All graphrag_qa done"

# Run llm_judge for all 6 in parallel
echo
echo "═══════════ Phase 2: llm_judge_batch_parallel on 6 NAC QA results (parallel) ═══════════"
PIDS=()
for t in team1 team2 team3 team4 team5 team6; do
  echo "[$(date +%H:%M:%S)] [$t] starting judge"
  nohup python -m Clinical_KG_OS_LLM.llm_judge_batch_parallel \
    --results-dir "$OUT_BASE/$t/qa_results" \
    --bundle-dir "$BUNDLE" \
    --output-dir "$OUT_BASE/$t/judge_scores" \
    --trials 1 \
    > "$OUT_BASE/$t/judge.log" 2>&1 &
  PIDS+=($!)
done
echo "Launched ${#PIDS[@]} judge processes: ${PIDS[*]}"
wait
echo "[$(date +%H:%M:%S)] All judges done"

echo
echo "═══════════ DONE ═══════════"
for t in team1 team2 team3 team4 team5 team6; do
  e=$(ls "$OUT_BASE/$t/judge_scores"/*_ensemble_*.json 2>/dev/null | wc -l)
  echo "  $t: $e ensemble files"
done
