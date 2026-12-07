#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ruiding/Hackathon2026/participant_submissions/team5"
KEY="sk-or-v1-REDACTED"
VENV="/tmp/hackathon_eval_venv"
NB_IN="$ROOT/src/Clinical_KG_OS_LLM/kg_extraction_with_WHISPER_AUDIO.ipynb"
NB_OUT="$ROOT/whisper_executed.ipynb"

cd "$ROOT"

echo "[1/4] removing any shipped .venv (none expected)"
rm -rf .venv 2>/dev/null || true

echo "[2/4] activating /tmp venv (reuse if exists from team1 run)"
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet \
  openai numpy "llama-index-embeddings-huggingface" \
  sentence-transformers transformers torch \
  tqdm nbformat nbconvert ipykernel jupyter

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "[3/4] patching notebook (skip Colab/audio cells, inject API key, set YOUR_NAME=team5)"
python3 <<PYEOF
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

nb = nbformat.read("$NB_IN", as_version=4)

# Cells to skip:
#   1  = google.colab drive mount
#   2  = !uv pip install (we did pip ourselves)
#   8  = "Quick test" on RES0198/0199 (saves ~6 API calls; cell 9 covers them anyway)
#   12 = google.colab files download
#   13 = markdown separator (no-op anyway)
#   14 = whisper.load_model + transcribe 20 .mp3 (skip audio side per organizer scope)
#   15 = WER eval
#   16 = OPTIONAL audio-KG pipeline
SKIP = {1, 2, 8, 12, 13, 14, 15, 16}

# Cell 3: replace team's leaked OpenRouter key with organizer's key
src3 = "".join(nb["cells"][3]["source"])
src3 = src3.replace(
    "OPENROUTER_KEY = 'sk-or-v1-REDACTED'",
    "OPENROUTER_KEY = '$KEY'",
)
nb["cells"][3]["source"] = src3

# Cell 4: rename YOUR_NAME from 'team_name' to 'team5'
src4 = "".join(nb["cells"][4]["source"])
src4 = src4.replace("YOUR_NAME = 'team_name'", "YOUR_NAME = 'team5'")
nb["cells"][4]["source"] = src4

# Cell 9: tqdm.notebook -> tqdm (headless execution)
src9 = "".join(nb["cells"][9]["source"])
src9 = src9.replace("from tqdm.notebook import tqdm", "from tqdm import tqdm")
nb["cells"][9]["source"] = src9

# Blank skip cells
for i in SKIP:
    if i < len(nb["cells"]):
        nb["cells"][i]["source"] = "# skipped during organizer re-execution\n"
        nb["cells"][i]["cell_type"] = "code"
        nb["cells"][i]["outputs"] = []
        nb["cells"][i]["execution_count"] = None

print("Notebook patched. Cell count:", len(nb["cells"]))
nbformat.write(nb, "$ROOT/whisper_patched.ipynb")
PYEOF

echo "[4/4] executing notebook (extraction + dump_graph + scoring; ~15-25 min, BGE-M3 first-time download ~1.8 GB)"
jupyter nbconvert --to notebook --execute \
  --output whisper_executed.ipynb \
  --ExecutePreprocessor.timeout=3600 \
  --ExecutePreprocessor.kernel_name=python3 \
  "$ROOT/whisper_patched.ipynb"

echo
echo "==== DONE ===="
KG_PATH="$ROOT/my_kg_team5_v3_merged/unified_graph_team5.json"
echo "Unified KG: $KG_PATH"
ls -la "$KG_PATH" 2>/dev/null || echo "(KG not produced — check whisper_executed.ipynb for errors)"
echo
echo "==== Score report ===="
cat "$ROOT/my_kg_team5_v3_merged/score_report.json" 2>/dev/null | head -40 || echo "(no score report)"
