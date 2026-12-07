#!/usr/bin/env bash
# run_v10_260426.sh — one-line entrypoint for the EIR_260426 submission
#
# Usage:
#   ./run_v10_260426.sh in-corpus      # 20 in-corpus transcripts, scored vs in-corpus curator
#   ./run_v10_260426.sh aci-bench      # 20 ACI-Bench transcripts, scored vs OoC ACI curator
#   ./run_v10_260426.sh in-corpus --workers 4
#   ./run_v10_260426.sh aci-bench --no-score
#   ./run_v10_260426.sh aci-bench --no-canonicalize                  # skip BGE-M3 canon step
#   ./run_v10_260426.sh aci-bench --canon-threshold 0.75              # tighter canon threshold
#   ./run_v10_260426.sh in-corpus --node-model openai/gpt-oss-20b    # swap Stage 1 model
#   ./run_v10_260426.sh aci-bench --edge-model openai/gpt-oss-20b    # swap Stage 2 reasoning model
#
# Allowed OpenRouter models (per organizer's README):
#   z-ai/glm-4.7-flash, qwen/qwen3-14b, nvidia/nemotron-3-nano-30b-a3b,
#   openai/gpt-oss-20b, deepseek/deepseek-r1-distill-qwen-32b
#
# Pipeline (per run):
#   extract → convert → dump_graph (BGE-M3 ER) → canonicalize (BGE-M3 ≥ 0.70) → scorer
#
# The combined curated+synthetic KB is set as the default. To use the
# in-corpus-only 222-label KB, override with:
#   EIR_CURATED_KB_PATH=$(pwd)/curated_kb_260419.json ./run_v10_260426.sh ...
#
# To use any other KB:
#   EIR_CURATED_KB_PATH=/path/to/your_kb.json ./run_v10_260426.sh ...
#
# Created: 260426

set -euo pipefail

# Resolve fixed locations BEFORE cd-ing to project root.
HERE="$(cd "$(dirname "$0")" && pwd)"          # Clinical_KG_OS_LLM/EIR_260426/
EIR_ROOT="$HERE"                                # EIR_260426/
PROJECT_ROOT="$(cd "$HERE/.." && pwd)"         # Clinical_KG_OS_LLM/
cd "$PROJECT_ROOT"                              # so v8 path resolution works

# Auto-link .env from project root if eir/.env is missing (wrapper looks there).
if [ ! -e "$EIR_ROOT/.env" ] && [ ! -e "$EIR_ROOT/api_keys.json" ] \
   && [ -e "$PROJECT_ROOT/.env" ]; then
    ln -sf "$PROJECT_ROOT/.env" "$EIR_ROOT/.env"
fi

# Load OpenRouter key from api_keys.json when env var is not already set.
# We intentionally avoid printing the key value.
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    for key_file in "$PROJECT_ROOT/api_keys.json" "$EIR_ROOT/api_keys.json"; do
        if [ -f "$key_file" ]; then
            OR_KEY="$(python - "$key_file" <<'PY'
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
try:
    data = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    print("")
    raise SystemExit(0)

key = data.get("openrouter") if isinstance(data, dict) else None
print(key if isinstance(key, str) else "")
PY
)"
            if [ -n "$OR_KEY" ]; then
                export OPENROUTER_API_KEY="$OR_KEY"
                echo "[run_v10] loaded OPENROUTER_API_KEY from $key_file"
                break
            fi
        fi
    done
fi

# ─── Default: combined curated+synthetic KB ───────────────────────────────────
if [ -n "${EIR_CURATED_KB_PATH:-}" ] && [ ! -f "$EIR_CURATED_KB_PATH" ]; then
    echo "[run_v10] warning: EIR_CURATED_KB_PATH not found: $EIR_CURATED_KB_PATH"
    echo "[run_v10] warning: falling back to bundled curated_synthetic_kb_combined_260426.json"
    unset EIR_CURATED_KB_PATH
fi
export EIR_CURATED_KB_PATH="${EIR_CURATED_KB_PATH:-$EIR_ROOT/curated_synthetic_kb_combined_260426.json}"

# ─── Logging ─────────────────────────────────────────────────────────────────
mkdir -p "$HERE/run_logs"
TS=$(date +%y%m%d_%H%M%S)

cmd="${1:-help}"
shift || true

case "$cmd" in
    in-corpus)
        LOG="$HERE/run_logs/v10_in_corpus_${TS}.log"
        echo "[run_v10] mode: in-corpus 20 patients"
        echo "[run_v10] KB:   $EIR_CURATED_KB_PATH"
        echo "[run_v10] log:  $LOG"
        python "$EIR_ROOT/smoke_test_v10_260425.py" "$@" 2>&1 | tee "$LOG"
        ;;
    aci-bench)
        LOG="$HERE/run_logs/v10_aci_bench_${TS}.log"
        echo "[run_v10] mode: out-of-corpus ACI-Bench 20 patients"
        echo "[run_v10] KB:   $EIR_CURATED_KB_PATH"
        echo "[run_v10] log:  $LOG"
        # Auto-set the OoC baseline so the auto-scoring chain compares
        # against our hand-curated ACI graph, not the in-corpus one.
        python "$EIR_ROOT/smoke_test_v10_aci_bench_260425.py" \
            --baseline "$EIR_ROOT/eir_aci_bench/unified_graph_curated_aci.json" \
            "$@" 2>&1 | tee "$LOG"
        ;;
    help|--help|-h|"")
        sed -n '2,22p' "$0"
        exit 0
        ;;
    *)
        echo "unknown mode: $cmd" >&2
        echo "valid modes: in-corpus | aci-bench | help" >&2
        exit 2
        ;;
esac
