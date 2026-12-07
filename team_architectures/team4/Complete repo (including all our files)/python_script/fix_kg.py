"""
KG Post-Processing Fix
======================
1. Remap invalid schema types: MODIFIER -> MEDICAL_HISTORY, EXPOSURE -> MEDICAL_HISTORY
2. Fix empty evidence fields by copying from node text
"""

import json
import argparse
from pathlib import Path

INVALID_TYPE_MAP = {
    "MODIFIER": "MEDICAL_HISTORY",
    "EXPOSURE": "MEDICAL_HISTORY",
    "VITAL_SIGN": "LAB_RESULT",
    "MEDICATION": "TREATMENT",
}

ALLOWED_TYPES = {
    "SYMPTOM", "DIAGNOSIS", "TREATMENT",
    "PROCEDURE", "LOCATION", "MEDICAL_HISTORY", "LAB_RESULT"
}

def fix_kg(input_path: Path, output_path: Path):
    with open(input_path, "r", encoding="utf-8") as f:
        kg = json.load(f)

    nodes = kg.get("nodes", [])
    edges = kg.get("edges", [])

    fixed_types = 0
    fixed_evidence = 0

    for n in nodes:
        # Fix invalid types
        if n.get("type") not in ALLOWED_TYPES:
            old_type = n["type"]
            n["type"] = INVALID_TYPE_MAP.get(old_type, "MEDICAL_HISTORY")
            fixed_types += 1
            print(f"  Remapped {old_type} -> {n['type']} | {n['text']}")

        # Fix empty evidence
        if not n.get("evidence", "").strip():
            n["evidence"] = n.get("text", "")
            fixed_evidence += 1

    kg["nodes"] = nodes
    kg["edges"] = edges

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(kg, f, indent=2, ensure_ascii=False)

    print(f"\n  Fixed types: {fixed_types}")
    print(f"  Fixed evidence: {fixed_evidence}")
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Fix KG schema and evidence issues")
    parser.add_argument("--input", required=True, help="Input unified graph JSON")
    parser.add_argument("--output", required=True, help="Output fixed JSON")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Fixing: {input_path}")
    fix_kg(input_path, output_path)
    print("Done!")


if __name__ == "__main__":
    main()
