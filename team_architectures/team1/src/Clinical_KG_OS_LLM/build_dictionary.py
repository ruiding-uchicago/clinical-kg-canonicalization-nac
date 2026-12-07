"""
Clinical Dictionary Builder
============================
Scans all curated_kg.json files and builds a reference dictionary that maps
colloquial patient expressions to normalized medical terms, grouped by entity type.

Output: data/clinical_dictionary.json

Usage:
    python build_dictionary.py
    python build_dictionary.py --output path/to/custom_dict.json

Improvements over original:
  - Evidence strings truncated to ≤8 words (removes long sentences that don't help matching)
  - Ambiguous mappings (same expression → different terms) detected and removed
  - format_dict_section(): inject only the entity types relevant to each agent
  - format_dict_for_prompt(): unchanged for backward compatibility
"""

import json
import re
import argparse
from pathlib import Path
from collections import defaultdict

from Clinical_KG_OS_LLM.paths import transcripts_dir, project_root


# ─────────────────────────────────────────────
# Evidence cleaning helpers
# ─────────────────────────────────────────────

def truncate_evidence(evidence: str, max_words: int = 8) -> str:
    """
    Keep only the first max_words words of an evidence string.
    Long sentences like "it was kind of mild, so 37.4 I think" are not useful
    for prompt matching — a short phrase like "37.4" or "kind of mild" is better.
    """
    words = evidence.split()
    if len(words) <= max_words:
        return evidence
    return " ".join(words[:max_words])


def clean_evidence(evidence: str) -> str:
    """Normalize whitespace and truncate."""
    evidence = re.sub(r'\s+', ' ', evidence).strip()
    return truncate_evidence(evidence)


# ─────────────────────────────────────────────
# Dictionary builder
# ─────────────────────────────────────────────

def build_dictionary(transcripts_root: Path) -> dict:
    """
    Scan all curated KGs and collect:
      - entity_type -> { normalized_term -> [oral expressions] }
      - edge_type examples (one per (edge_type, src_type, tgt_type) combo)

    Evidence strings are truncated to ≤8 words and deduplicated.
    Ambiguous mappings (same expression mapping to multiple terms) are removed.
    """
    # { type -> { normalized_term -> set(oral expressions) } }
    term_map = defaultdict(lambda: defaultdict(set))
    edge_examples = []

    for kg_path in sorted(transcripts_root.glob("RES*/*_curated_kg.json")):
        with open(kg_path, encoding="utf-8") as f:
            kg = json.load(f)

        node_by_id = {n["id"]: n for n in kg.get("nodes", [])}

        for node in kg.get("nodes", []):
            norm_term  = node.get("text", "").strip()
            evidence   = node.get("evidence", "").strip()
            entity_type = node.get("type", "")
            if norm_term and evidence and entity_type:
                cleaned = clean_evidence(evidence)
                if cleaned:
                    term_map[entity_type][norm_term].add(cleaned)

        # Collect edge examples (one per unique combination)
        for edge in kg.get("edges", []):
            src = node_by_id.get(edge.get("source_id", ""))
            tgt = node_by_id.get(edge.get("target_id", ""))
            if src and tgt:
                edge_examples.append({
                    "type":     edge.get("type", ""),
                    "src_text": src["text"],
                    "src_type": src.get("type", ""),
                    "tgt_text": tgt["text"],
                    "tgt_type": tgt.get("type", ""),
                })

    # Convert sets to sorted lists
    raw = {}
    for entity_type, terms in sorted(term_map.items()):
        raw[entity_type] = {}
        for norm_term, expressions in sorted(terms.items()):
            raw[entity_type][norm_term] = sorted(expressions)

    # ── Quality filter: remove ambiguous evidence strings ──
    # If the same oral expression maps to TWO different normalized terms
    # within the same entity type, it's unreliable — remove it from both.
    result = {}
    for entity_type, terms in raw.items():
        # Count how many norm_terms each expression points to
        expr_to_norms = defaultdict(set)
        for norm_term, expressions in terms.items():
            for expr in expressions:
                expr_to_norms[expr.lower()].add(norm_term)

        ambiguous_exprs = {e for e, norms in expr_to_norms.items() if len(norms) > 1}

        result[entity_type] = {}
        for norm_term, expressions in terms.items():
            clean_exprs = [e for e in expressions if e.lower() not in ambiguous_exprs]
            if clean_exprs:  # only keep terms that still have valid evidence
                result[entity_type][norm_term] = clean_exprs

    # Deduplicate edge examples: keep one per (type, src_type, tgt_type)
    seen_edge_keys = set()
    deduped_edges = []
    for ex in edge_examples:
        key = (ex["type"], ex["src_type"], ex["tgt_type"])
        if key not in seen_edge_keys:
            seen_edge_keys.add(key)
            deduped_edges.append(ex)

    return {"entities": result, "edge_examples": deduped_edges}


# ─────────────────────────────────────────────
# Prompt formatters
# ─────────────────────────────────────────────

def format_dict_section(dictionary: dict, entity_types: list) -> str:
    """
    Return only the dictionary sections for the specified entity_types.
    Use this to inject a focused, relevant subset into each agent's prompt
    instead of the full 191-line dictionary.

    Example:
        format_dict_section(d, ["SYMPTOM", "LAB_RESULT", "LOCATION"])  # Agent 1
        format_dict_section(d, ["MEDICAL_HISTORY", "TREATMENT"])        # Agent 2
        format_dict_section(d, ["DIAGNOSIS", "PROCEDURE", "TREATMENT"]) # Agent 3
    """
    lines = [
        "## CLINICAL REFERENCE DICTIONARY",
        "Normalize entity text to these standard terms (not the patient's oral words).\n",
    ]
    for etype in entity_types:
        terms = dictionary.get("entities", {}).get(etype, {})
        if not terms:
            continue
        lines.append(f"### {etype}")
        for norm_term, expressions in list(terms.items())[:25]:
            expr_str = " | ".join(f'"{e}"' for e in expressions[:3])
            lines.append(f'  "{norm_term}"  ←  {expr_str}')
        lines.append("")
    return "\n".join(lines)


def format_dict_for_prompt(dictionary: dict) -> str:
    """
    Render the full dictionary as a compact string for LLM prompt injection.
    Kept for backward compatibility with kg_extraction.py.
    For new code, prefer format_dict_section() with only the relevant types.
    """
    lines = [
        "## CLINICAL REFERENCE DICTIONARY",
        "Use these normalized terms (not the patient's oral expressions).\n",
    ]

    for entity_type, terms in dictionary["entities"].items():
        lines.append(f"### {entity_type}")
        for norm_term, expressions in list(terms.items())[:30]:
            expr_str = " | ".join(f'"{e}"' for e in expressions[:3])
            lines.append(f'  "{norm_term}"  ←  {expr_str}')
        lines.append("")

    lines.append("## NORMALIZATION RULES (common mistakes to avoid)")
    lines.append('  TYPE: All medical history must use exactly type="MEDICAL_HISTORY" — never "MEDICAL_HISTORY (social)" or "MEDICAL_HISTORY (exposure)"')
    lines.append("  TEXT: Use 'self-isolation' not '14-day isolation'")
    lines.append("  TEXT: Use 'smoking' not 'smoker' or 'ex-smoker'")
    lines.append("  TEXT: Use 'smoking history' for past smokers")
    lines.append("  TEXT: Use 'non-smoker' for patients who never smoked")
    lines.append("  TEXT: Use 'viral illness' not 'viral infection / common cold'")
    lines.append("  TEXT: Use 'COVID-19' not 'covid' or 'Covid-19'")
    lines.append("  TEXT: Use 'COVID swab' not 'COVID test' or 'covid swab'")
    lines.append("  TEXT: Sputum color goes in the symptom text: 'yellow sputum', 'green-yellow sputum'")
    lines.append("")

    lines.append("## EDGE EXAMPLES (use these relationship types correctly)")
    for ex in dictionary.get("edge_examples", []):
        lines.append(
            f'  [{ex["src_type"]}] {ex["src_text"]} '
            f'--[{ex["type"]}]--> '
            f'[{ex["tgt_type"]}] {ex["tgt_text"]}'
        )
    lines.append("  CAUSES: use when an exposure/history CAUSES or leads to a diagnosis")
    lines.append("  RULES_OUT: use ONLY when a test is explicitly ordered to EXCLUDE a specific diagnosis")
    lines.append("  CONFIRMS: use ONLY when a test result CONFIRMS a diagnosis (not just when ordered)")

    return "\n".join(lines)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Build clinical reference dictionary from curated KGs")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (default: data/clinical_dictionary.json)")
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else project_root() / "data" / "clinical_dictionary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    transcripts_root = transcripts_dir()
    print(f"Scanning curated KGs in: {transcripts_root}")

    dictionary = build_dictionary(transcripts_root)

    total_terms = sum(len(v) for v in dictionary["entities"].values())
    total_exprs = sum(
        len(exprs)
        for terms in dictionary["entities"].values()
        for exprs in terms.values()
    )
    print(f"Found {total_terms} unique normalized terms ({total_exprs} evidence strings) "
          f"across {len(dictionary['entities'])} entity types")
    for etype, terms in dictionary["entities"].items():
        n_exprs = sum(len(v) for v in terms.values())
        print(f"  {etype}: {len(terms)} terms, {n_exprs} evidence strings")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dictionary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {out_path}")

    # Quality report
    print("\n--- Quality report ---")
    for etype, terms in dictionary["entities"].items():
        long_ev = [(t, e) for t, exprs in terms.items() for e in exprs if len(e.split()) > 6]
        if long_ev:
            print(f"  [{etype}] {len(long_ev)} evidence strings still >6 words (truncation limit)")

    # Preview of Agent 1 dictionary section
    print("\n--- Agent 1 dict preview (SYMPTOM section, first 10 lines) ---")
    preview = format_dict_section(dictionary, ["SYMPTOM", "LAB_RESULT", "LOCATION"])
    print("\n".join(preview.split("\n")[:12]))


if __name__ == "__main__":
    main()
