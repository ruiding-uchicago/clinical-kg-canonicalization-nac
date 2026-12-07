#!/usr/bin/env bash
# Score the medspaCy/ScispaCy non-LLM baseline KG: A (kg_similarity) + B (graphrag_qa + llm_judge).
set -uo pipefail

VENV="/tmp/hackathon_eval_venv"
INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
SCORER="/home/ruiding/Hackathon2026/nac_paper/code/kg_similarity_scorer.py"
BASELINE="$INTERNAL/src/Clinical_KG_OS_LLM/baseline_results/baseline_curated/unified_graph_curated.json"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"

OUT_BASE="/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy"
KG="$OUT_BASE/unified_graph_per_patient_kgs.json"
EVAL="$OUT_BASE/eval"
mkdir -p "$EVAL"

source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

# Phase 1: score A
echo "═══ Phase 1: score_A ═══"
python3 "$SCORER" \
  --student "$KG" \
  --baseline "$BASELINE" \
  --output "$OUT_BASE/score_A.json" 2>&1 | tail -5

# Phase 2: graphrag_qa
echo
echo "═══ Phase 2: graphrag_qa ═══"
python -m Clinical_KG_OS_LLM.graphrag_qa_pipeline \
  --kg "$KG" \
  --bundle "$BUNDLE" \
  --output "$EVAL/qa_results" \
  > "$EVAL/qa.log" 2>&1
echo "graphrag_qa done; results in $EVAL/qa_results"

# Phase 3: judge
echo
echo "═══ Phase 3: llm_judge_batch_parallel ═══"
python -m Clinical_KG_OS_LLM.llm_judge_batch_parallel \
  --results-dir "$EVAL/qa_results" \
  --bundle-dir "$BUNDLE" \
  --output-dir "$EVAL/judge_scores" \
  --trials 1 \
  > "$EVAL/judge.log" 2>&1
echo "judge done; ensemble files: $(ls $EVAL/judge_scores/*_ensemble_*.json 2>/dev/null | wc -l)"

echo
echo "═══ DONE ═══"
