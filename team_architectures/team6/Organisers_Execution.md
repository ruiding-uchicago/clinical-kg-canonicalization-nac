# Organizer Quick Run Guide

Use this guide to run our pipeline on your own transcript set.

## 1) Place transcripts in the expected path

Put transcripts under:

`data/transcripts/`

Expected folder/file layout per patient:

- `data/transcripts/RES_D2N001/RES_D2N001.txt`
- `data/transcripts/RES_D2N002/RES_D2N002.txt`
- ...

Rules:

- Each transcript must be inside its own `RES*` folder.
- The text filename must match the folder name exactly (for example `RES_D2N001.txt` inside `RES_D2N001/`).

## 2) Run command

From repository root:

```bash
cd EIR_260426
./run_v10_260426.sh in-corpus
```

## 3) Default model configuration used

- Stage 1 (entity extraction / node model): `z-ai/glm-4.7-flash`
- Stage 2 (edge reasoning / edge model): `deepseek/deepseek-r1-distill-qwen-32b`

Optional override example:

```bash
./run_v10_260426.sh in-corpus \
  --node-model openai/gpt-oss-20b \
  --edge-model deepseek/deepseek-r1-distill-qwen-32b \
  --workers 4
```

## 4) Where outputs will be written

Run logs:

- `EIR_260426/run_logs/v10_in_corpus_<timestamp>.log`

Extraction outputs:

- `EIR_260426/eir_results/smoke_test_glm47_specialized_parallel_v10/<timestamp_run_dir>/`

Scoring-chain outputs:

- `EIR_260426/eir_results/v10_for_organizer/<run_name>/`

## 5) Notes

- API key can be provided via `OPENROUTER_API_KEY` or `api_keys.json` (`openrouter` field).
- If `--no-score` is used, extraction files are produced but scorer outputs are skipped.

## 6) Execution customizations

Detailed execution customizations (model swaps, scoring controls, canonicalization options, category flags, and other runtime options) are documented in:

- `EIR_260426/README_260426.md`
