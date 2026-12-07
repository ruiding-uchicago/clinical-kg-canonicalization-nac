#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ruiding/Hackathon2026/participant_submissions/team2_extracted/LLM_team2/Clinical_KG_OS_LLM"
KEY="sk-or-v1-REDACTED"
VENV="/tmp/hackathon_eval_venv"

cd "$ROOT"

echo "[1/5] writing api_keys.json + symlinking data/ (team2 didn't ship transcripts)"
printf '{"openrouter": "%s"}\n' "$KEY" > api_keys.json
if [ ! -e data ]; then
  ln -sfn /home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_public/data data
fi

echo "[2/5] activating /tmp venv (reuse from team1/5 runs)"
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --quiet openai numpy "llama-index-embeddings-huggingface"

echo "[3/5] PYTHONPATH"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "[4/5] kg_extraction_v5_1 (8-stage, GLM-4.7-flash, ~160 OpenRouter calls, 10-15 min)"
python -m Clinical_KG_OS_LLM.kg_extraction_v5_1 --output ./team2_v51_kg

echo "[5/5] dump_graph (merge to unified)"
python -m Clinical_KG_OS_LLM.dump_graph --input ./team2_v51_kg --output ./team2_v51_unified

echo
echo "==== DONE ===="
KG="$ROOT/team2_v51_unified/unified_graph_team2_v51_kg.json"
echo "Unified KG: $KG"
ls -la "$KG" 2>/dev/null || echo "(KG not produced — check above output)"
echo
echo "==== quick stats ===="
python3 -c "
import json
kg = json.load(open('$KG'))
n = len(kg.get('nodes',[]))
e = len(kg.get('edges',[]))
res = set()
for node in kg.get('nodes', []):
    for occ in node.get('occurrences', []):
        if isinstance(occ,dict) and 'res_id' in occ:
            res.add(occ['res_id'])
print(f'nodes={n} edges={e} coverage={len(res)}/20')
" 2>/dev/null
