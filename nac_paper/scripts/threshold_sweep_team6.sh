#!/usr/bin/env bash
# Threshold sweep on team 6 raw KG: NAC@{0.70, 0.80, 0.85, 0.90, 0.95}.
# Output: /home/ruiding/Hackathon2026/nac_paper/results/threshold_sweep/team6_<thresh>/

set -uo pipefail

VENV="/tmp/hackathon_eval_venv"
INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
NAC="/home/ruiding/Hackathon2026/nac_paper/code/nac.py"
SCORER="/home/ruiding/Hackathon2026/nac_paper/code/kg_similarity_scorer.py"
KB="/home/ruiding/Hackathon2026/nac_paper/code/curator_kb.json"
RAW_KG="/home/ruiding/Hackathon2026/participant_submissions/team6_extracted/LLM_team6/Clinical_KG_OS_LLM/EIR_260426/eir_results/v10_for_organizer/260427_082723/unified_graph_v10_260427_082723.json"
BASELINE="$INTERNAL/src/Clinical_KG_OS_LLM/baseline_results/baseline_curated/unified_graph_curated.json"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"
OUT_BASE="/home/ruiding/Hackathon2026/nac_paper/results/threshold_sweep"

mkdir -p "$OUT_BASE"
source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

THRESHOLDS=(0.70 0.80 0.85 0.90 0.95)

# Phase 1: apply NAC at each threshold + score A
for thr in "${THRESHOLDS[@]}"; do
  tag="team6_t${thr}"
  outdir="$OUT_BASE/$tag"
  mkdir -p "$outdir"
  echo "═══ NAC at threshold $thr ═══"
  python3 "$NAC" \
    --unified "$RAW_KG" \
    --kb "$KB" \
    --output "$outdir/kg.json" \
    --threshold "$thr" \
    --report "$outdir/report.json" 2>&1 | grep -E "REWRITTEN|REJECTED|threshold"
  python3 "$SCORER" \
    --student "$outdir/kg.json" \
    --baseline "$BASELINE" \
    --output "$outdir/score_A.json" 2>&1 | tail -1
done

# Phase 2: graphrag_qa for each threshold (parallel)
echo
echo "═══ Phase 2: graphrag_qa for 5 thresholds (parallel) ═══"
PIDS=()
for thr in "${THRESHOLDS[@]}"; do
  tag="team6_t${thr}"
  outdir="$OUT_BASE/$tag"
  echo "[$(date +%H:%M:%S)] [$tag] starting graphrag_qa"
  nohup python -m Clinical_KG_OS_LLM.graphrag_qa_pipeline \
    --kg "$outdir/kg.json" \
    --bundle "$BUNDLE" \
    --output "$outdir/qa_results" \
    > "$outdir/qa.log" 2>&1 &
  PIDS+=($!)
done
echo "Launched ${#PIDS[@]} QA processes: ${PIDS[*]}"
wait
echo "[$(date +%H:%M:%S)] All QA done"

# Phase 3: judge for each (parallel)
echo
echo "═══ Phase 3: llm_judge for 5 thresholds (parallel) ═══"
PIDS=()
for thr in "${THRESHOLDS[@]}"; do
  tag="team6_t${thr}"
  outdir="$OUT_BASE/$tag"
  echo "[$(date +%H:%M:%S)] [$tag] starting judge"
  nohup python -m Clinical_KG_OS_LLM.llm_judge_batch_parallel \
    --results-dir "$outdir/qa_results" \
    --bundle-dir "$BUNDLE" \
    --output-dir "$outdir/judge_scores" \
    --trials 1 \
    > "$outdir/judge.log" 2>&1 &
  PIDS+=($!)
done
echo "Launched ${#PIDS[@]} judge processes: ${PIDS[*]}"
wait
echo "[$(date +%H:%M:%S)] All judges done"

echo
echo "═══ DONE — threshold sweep summary ═══"
for thr in "${THRESHOLDS[@]}"; do
  tag="team6_t${thr}"
  outdir="$OUT_BASE/$tag"
  e=$(ls "$outdir/judge_scores"/*_ensemble_*.json 2>/dev/null | wc -l)
  echo "  $tag: $e ensemble files"
done
