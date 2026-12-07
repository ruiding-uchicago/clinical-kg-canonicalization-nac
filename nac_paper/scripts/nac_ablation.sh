#!/usr/bin/env bash
# NAC ablation: apply NAC@0.85 with --no-negation-check (i.e. canonicalize-only)
# to the same 6 teams. Compare against NAC-with-polarity (already done).
# Output: /home/ruiding/Hackathon2026/nac_paper/results/nac_ablation/<team>/

set -uo pipefail

VENV="/tmp/hackathon_eval_venv"
INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
NAC="/home/ruiding/Hackathon2026/nac_paper/code/nac.py"
SCORER="/home/ruiding/Hackathon2026/nac_paper/code/kg_similarity_scorer.py"
KB="/home/ruiding/Hackathon2026/nac_paper/code/curator_kb.json"
BASELINE="$INTERNAL/src/Clinical_KG_OS_LLM/baseline_results/baseline_curated/unified_graph_curated.json"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"
OUT_BASE="/home/ruiding/Hackathon2026/nac_paper/results/nac_ablation"
THRESHOLD=0.85

mkdir -p "$OUT_BASE"
source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

declare -A KG_PATHS=(
  [team1]="/home/ruiding/Hackathon2026/participant_submissions/team1_extracted/LLM_team1/Clinical_KG_OS_LLM/team1_unified/unified_graph_team1_kg.json"
  [team2]="/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM/unified_graph_zeyujin.json"
  [team3]="/home/ruiding/Hackathon2026/participant_submissions/team3_extracted/LLM_team3/Data-Geeks-main/Clinical_KG_OS_LLM/data/submission/unified_graph_Data_Geeks.json"
  [team4]="/home/ruiding/Hackathon2026/participant_submissions/team4_extracted/LLM_team4/Complete repo (including all our files)/unified_graph.json"
  [team5]="/home/ruiding/Hackathon2026/participant_submissions/team5/my_kg_team5_v3_complete/unified_graph_my_kg_team5_v3.json"
  [team6]="/home/ruiding/Hackathon2026/participant_submissions/team6_extracted/LLM_team6/Clinical_KG_OS_LLM/EIR_260426/eir_results/v10_for_organizer/260427_082723/unified_graph_v10_260427_082723.json"
)

# Phase 1: apply NAC --no-negation-check + score A
for t in team1 team2 team3 team4 team5 team6; do
  outdir="$OUT_BASE/$t"
  mkdir -p "$outdir"
  echo "═══ [$t] NAC@$THRESHOLD without negation check ═══"
  python3 "$NAC" \
    --unified "${KG_PATHS[$t]}" \
    --kb "$KB" \
    --output "$outdir/kg.json" \
    --threshold "$THRESHOLD" \
    --no-negation-check \
    --report "$outdir/report.json" 2>&1 | grep -E "REWRITTEN|REJECTED|threshold"
  python3 "$SCORER" \
    --student "$outdir/kg.json" \
    --baseline "$BASELINE" \
    --output "$outdir/score_A.json" 2>&1 | tail -1
done

# Phase 2: graphrag_qa parallel
echo
echo "═══ Phase 2: graphrag_qa (parallel) ═══"
PIDS=()
for t in team1 team2 team3 team4 team5 team6; do
  outdir="$OUT_BASE/$t"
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

# Phase 3: judge parallel
echo
echo "═══ Phase 3: llm_judge (parallel) ═══"
PIDS=()
for t in team1 team2 team3 team4 team5 team6; do
  outdir="$OUT_BASE/$t"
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
echo "═══ DONE ═══"
for t in team1 team2 team3 team4 team5 team6; do
  e=$(ls "$OUT_BASE/$t/judge_scores"/*_ensemble_*.json 2>/dev/null | wc -l)
  echo "  $t: $e ensemble files"
done
