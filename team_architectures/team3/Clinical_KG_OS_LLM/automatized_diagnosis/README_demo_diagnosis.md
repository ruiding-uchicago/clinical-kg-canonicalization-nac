# Automated Differential Diagnosis
## Clinical KG → Local LLM → Diagnoses with Probabilities

This module takes the V7f Knowledge Graph produced by the extraction pipeline and generates
differential diagnoses with probability estimates and clinical reasoning for each patient —
entirely on your local machine, with no external API calls and no cost.

---

## Requirements

### Hardware
| Component | Minimum | Tested on |
|---|---|---|
| GPU VRAM | 8 GB | NVIDIA RTX 5080 (16 GB) |
| RAM | 16 GB | — |
| CUDA | 11.x+ | 13.1 |

> **CPU inference is possible but slow** (~5–10 minutes per patient vs ~20 seconds on GPU).

### Software
```bash
# Ollama must be installed and running
ollama serve

# Pull the required model (one-time download, 4.9 GB)
ollama pull llama3.1:8b

# Optional: larger model for richer reasoning (7.1 GB)
ollama pull mistral-nemo:latest
```

Python dependencies are managed by `uv`. From the project root:
```bash
uv sync
```

---

## Directory Structure

```
automatized_diagnosis/
├── demo_diagnosis.ipynb        ← this notebook
├── data/
│   └── unified_graph_my_kg_v7f.json   ← copy of the V7f submission KG
├── results/
│   └── RES{id}_diagnosis.json         ← generated per patient (auto-saved)
└── figures/
    ├── differential_diagnosis_all.png ← bar charts per patient
    └── differential_diagnosis_heatmap.png ← probability heatmap

src/automatized_diagnosis/
├── kg_context.py       ← extracts clinical context from KG per patient
├── llm_diagnosis.py    ← calls Ollama local API, parses JSON response
└── visualize_dx.py     ← matplotlib charts (bar + heatmap)
```

---

## How It Works

```
unified_graph_my_kg_v7f.json
        │
        │  kg_context.py (pure Python, no API)
        │  Filter nodes and edges by patient
        │  Build structured clinical summary:
        │    symptoms · history · diagnoses · ruled out · edges
        │
        ▼
Clinical context string
        │
        │  llm_diagnosis.py (Ollama local API)
        │  POST http://localhost:11434/api/generate
        │  Model: llama3.1:8b on GPU
        │  temperature=0.2 for consistent clinical reasoning
        │
        ▼
JSON differential diagnosis
        │
        ├─ most_likely_diagnosis
        ├─ differential: [{diagnosis, probability, reasoning, evidence}]
        ├─ recommended_next_steps
        └─ confidence_level: high / medium / low
        │
        │  visualize_dx.py (matplotlib)
        │
        ▼
Bar charts + heatmap saved to figures/
```

**The probabilities are confidence estimates**, not actuarial values. The model distributes
confidence across diagnoses based on the weight of supporting evidence in the KG,
drawing on clinical patterns learned during pre-training. They reflect relative likelihood,
not absolute clinical probability.

---

## Notebook Walkthrough

| Step | Cell | What it does |
|---|---|---|
| 1 | Setup | Imports, adds `src/` to path, configures matplotlib |
| 2 | GPU check | Runs `nvidia-smi`, lists Ollama models available |
| 3 | Load KG | Reads `unified_graph_my_kg_v7f.json`, lists 20 patient IDs |
| 4 | Preview context | Shows raw clinical summary for one patient (pure Python, no LLM) |
| 5 | Single diagnosis | Calls Ollama, prints ranked differential with probabilities |
| 6 | Single chart | Bar chart of differential probabilities for one patient |
| 7 | Multiple patients | Diagnoses a configurable subset or all 20 patients |
| 8 | All charts | Grid of bar charts — one per patient |
| 9 | Heatmap | Cross-patient probability heatmap (requires ≥3 patients) |
| 10 | Load saved | Reloads previously saved results without re-running the LLM |

---

## Quick Start

```bash
cd automatized_diagnosis
jupyter lab demo_diagnosis.ipynb
```

Run cells top to bottom. To diagnose a single patient quickly, run only Steps 1–6
(~30 seconds total on GPU).

To change the patient or model, edit these variables in the relevant cells:
```python
PATIENT_ID = 'RES0200'        # any of RES0198–RES0217
MODEL = 'llama3.1:8b'         # or 'mistral-nemo:latest'
```

---

## Output Format

Each diagnosis is saved as `results/RES{id}_diagnosis.json`:

```json
{
  "patient_id": "RES0200",
  "most_likely_diagnosis": "COPD Exacerbation",
  "summary": "Patient presents with acute worsening of chronic respiratory symptoms...",
  "differential": [
    {
      "rank": 1,
      "diagnosis": "COPD Exacerbation",
      "probability": 0.72,
      "reasoning": "Worsening cough with purulent sputum change, increased Ventolin use...",
      "supporting_evidence": ["yellow sputum", "smoking", "COPD history"],
      "against_evidence": []
    },
    {
      "rank": 2,
      "diagnosis": "COVID-19",
      "probability": 0.18,
      "reasoning": "Symptom overlap; swab ordered; vaccination reduces prior probability.",
      "supporting_evidence": ["cough", "shortness of breath"],
      "against_evidence": ["COVID vaccine received", "absent fever"]
    }
  ],
  "recommended_next_steps": ["Await COVID swab results", "Monitor O2 saturation"],
  "confidence_level": "high",
  "_meta": {
    "model": "llama3.1:8b",
    "elapsed_seconds": 18.4,
    "kg_nodes_used": 24
  }
}
```

---

## Performance

| Model | Time per patient (GPU) | Time per patient (CPU) |
|---|---|---|
| `llama3.1:8b` | ~15–25s | ~5–8 min |
| `mistral-nemo:latest` | ~25–40s | ~10–15 min |

All 20 patients with `llama3.1:8b` on RTX 5080: **~8–10 minutes total.**

---

## Limitations

- **Probabilities are not clinically validated.** They reflect the model's confidence
  based on training data patterns, not actuarial disease prevalence rates.
- **Output quality depends on KG completeness.** If the V7f extraction missed a symptom
  or diagnosis, the LLM cannot compensate — it reasons only from what the KG captured.
- **`llama3.1:8b` is a general-purpose model**, not a medical specialist. For higher
  clinical accuracy, consider `medllama3` or `meditron` if available in your Ollama registry.
- **Not intended for clinical use.** This is a research demonstration of KG-driven
  clinical reasoning. All outputs must be reviewed by a qualified clinician before
  any medical decision is made.

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `Ollama is not running` | Run `ollama serve` in a terminal |
| `model not found` | Run `ollama pull llama3.1:8b` |
| CUDA out of memory | Use `llama3.1:8b` (4.9 GB) instead of larger models |
| Empty `differential` list | LLM returned malformed JSON — re-run the cell |
| `KG file not found` | Verify `data/unified_graph_my_kg_v7f.json` exists |
