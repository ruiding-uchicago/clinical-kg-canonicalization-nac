#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ruiding/Hackathon2026/participant_submissions/team1_extracted/LLM_team1/Clinical_KG_OS_LLM"
KEY="sk-or-v1-REDACTED"
VENV="/tmp/hackathon_eval_venv"

cd "$ROOT"

echo "[1/6] removing the broken shipped .venv"
rm -rf .venv

echo "[2/6] writing api_keys.json"
printf '{"openrouter": "%s"}\n' "$KEY" > api_keys.json

echo "[3/6] creating /tmp venv (keeps conda base clean)"
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet openai numpy "llama-index-embeddings-huggingface"

echo "[4/6] PYTHONPATH so 'Clinical_KG_OS_LLM' package resolves"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "[5/6] build clinical dictionary"
python -m Clinical_KG_OS_LLM.build_dictionary

echo "[6/6] kg_extraction (3-agent, ~60 OpenRouter calls, 10-20 min)"
python -m Clinical_KG_OS_LLM.kg_extraction --output ./team1_kg

echo "[bonus] dump_graph (merge to unified, downloads BGE-M3 once)"
python -m Clinical_KG_OS_LLM.dump_graph --input ./team1_kg --output ./team1_unified

echo
echo "==== DONE ===="
echo "Unified KG: $ROOT/team1_unified/unified_graph_team1_kg.json"
echo
echo "==== _stats.json ===="
cat ./team1_kg/_stats.json 2>/dev/null || echo "(no stats file)"
