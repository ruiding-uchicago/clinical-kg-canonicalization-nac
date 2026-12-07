#!/usr/bin/env python3
"""Build a curator KB JSON from the curated unified KG.

Each node in the curated unified graph becomes one entry:
  {"entity_id": "curated:<id>", "label": "<text>", "entity_type": "<TYPE>"}

This KB is then used as the canonicalization target for NAC.
"""
import json
from pathlib import Path

CURATED = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/baseline_results/baseline_curated/unified_graph_curated.json")
OUT     = Path("/home/ruiding/Hackathon2026/nac_paper/code/curator_kb.json")

kg = json.loads(CURATED.read_text())
entries = []
for n in kg["nodes"]:
    entries.append({
        "entity_id": f"curated:{n['id']}",
        "label": n["text"],
        "entity_type": (n.get("type") or "").upper(),
    })

OUT.write_text(json.dumps(entries, indent=2, ensure_ascii=False))
print(f"Wrote {OUT} with {len(entries)} curator labels")

# Show breakdown by type
from collections import Counter
by_type = Counter(e["entity_type"] for e in entries)
for t, c in sorted(by_type.items(), key=lambda x: -x[1]):
    print(f"  {t:20} {c}")
