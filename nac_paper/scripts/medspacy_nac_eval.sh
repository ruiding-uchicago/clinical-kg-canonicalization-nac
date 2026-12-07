#!/usr/bin/env bash
# Reviewer #5 ablation #2: B-test the medspaCy KG AFTER NAC@0.85 +polarity has been applied.
# §7l only A-tested it; this closes the cross-extractor generalization claim.

set -uo pipefail
VENV="/tmp/hackathon_eval_venv"
INTERNAL="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
SCORER="/home/ruiding/Hackathon2026/nac_paper/code/kg_similarity_scorer.py"
BASELINE="$INTERNAL/src/Clinical_KG_OS_LLM/baseline_results/baseline_curated/unified_graph_curated.json"
BUNDLE="$INTERNAL/src/Clinical_KG_OS_LLM/transcripts"

# NAC'd medspaCy KG already exists from §7l
KG="/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy/unified_graph_NAC.json"
OUT_BASE="/home/ruiding/Hackathon2026/nac_paper/results/baselines/medspacy_nac"
EVAL="$OUT_BASE/eval"
mkdir -p "$EVAL"

source "$VENV/bin/activate"
cd "$INTERNAL"
export PYTHONPATH="$INTERNAL/src${PYTHONPATH:+:$PYTHONPATH}"

# A score (NAC'd KG vs curator)
echo "═══ Phase 1: score A on medspaCy + NAC@0.85+pol ═══"
python3 "$SCORER" --student "$KG" --baseline "$BASELINE" \
  --output "$OUT_BASE/score_A.json" 2>&1 | tail -3

# graphrag_qa
echo
echo "═══ Phase 2: graphrag_qa ═══"
CUDA_VISIBLE_DEVICES=0 python -m Clinical_KG_OS_LLM.graphrag_qa_pipeline \
  --kg "$KG" --bundle "$BUNDLE" --output "$EVAL/qa_results" \
  > "$EVAL/qa.log" 2>&1
echo "graphrag_qa done"

# judge
echo
echo "═══ Phase 3: 4-LLM judge ═══"
python -m Clinical_KG_OS_LLM.llm_judge_batch_parallel \
  --results-dir "$EVAL/qa_results" --bundle-dir "$BUNDLE" \
  --output-dir "$EVAL/judge_scores" --trials 1 \
  > "$EVAL/judge.log" 2>&1
n=$(ls "$EVAL/judge_scores"/*_ensemble_*.json 2>/dev/null | wc -l)
echo "judge done: $n / 140 ensembles"
