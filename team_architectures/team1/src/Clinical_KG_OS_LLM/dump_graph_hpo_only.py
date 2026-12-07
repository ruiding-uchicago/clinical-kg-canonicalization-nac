"""
HPO-Only KG Graph Merger
=========================
Entity resolution using embedding similarity + HPO ontology only.
No LLM calls — borderline pairs not in HPO are kept separate.

Comparison:
  dump_graph.py          — embedding only        (no HPO, no LLM)
  dump_graph_hpo_only.py — embedding + HPO only  (no LLM)        ← this file
  dump_graph_llm.py      — embedding + HPO + LLM

Usage:
    uv run python -m Clinical_KG_OS_LLM.dump_graph_hpo_only --input ./kg_v9_node --output ./kg_v9_node_hpo_only_1
"""

import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

SIM_LOW  = 0.78
SIM_HIGH = 0.95
NEGATION_PREFIXES = ("absent ", "no ", "not ", "denied ", "negative ")
HPO_PATH = Path(__file__).parent.parent.parent / "data" / "hp.json"


# ============================================================
# HPO Reference
# ============================================================
def load_hpo_lookup(hpo_path: Path) -> tuple:
    if not hpo_path.exists():
        print(f"  WARNING: HPO file not found at {hpo_path}")
        return {}, {}
    with open(hpo_path) as f:
        hp = json.load(f)
    nodes = hp["graphs"][0]["nodes"]
    syn_to_canon = {}
    canon_to_syns = {}
    for node in nodes:
        if node.get("type") != "CLASS":
            continue
        lbl = node.get("lbl", "").strip()
        if not lbl:
            continue
        all_syns = [lbl]
        for s in node.get("meta", {}).get("synonyms", []):
            val = s.get("val", "").strip()
            if val:
                all_syns.append(val)
        canon_to_syns[lbl] = all_syns
        for syn in all_syns:
            if syn.lower() not in syn_to_canon:
                syn_to_canon[syn.lower()] = lbl
    print(f"  HPO: {len(syn_to_canon):,} synonym entries, {len(canon_to_syns):,} concepts")
    return syn_to_canon, canon_to_syns


def hpo_resolve(name_a: str, name_b: str, syn_to_canon: dict) -> tuple:
    canon_a = syn_to_canon.get(name_a.lower())
    canon_b = syn_to_canon.get(name_b.lower())
    if canon_a and canon_b:
        if canon_a == canon_b:
            return "merge", canon_a
        else:
            return "keep_separate", None
    return "unknown", None


# ============================================================
# Utilities
# ============================================================
def normalize(name: str) -> str:
    return name.strip().lower()


def is_negated(name: str) -> bool:
    return any(normalize(name).startswith(p) for p in NEGATION_PREFIXES)


def cosine_sim(a, b) -> float:
    d = np.dot(a, b)
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(d / n) if n > 0 else 0.0


def find_sub_kg_files(input_dir: Path) -> list:
    return sorted(f for f in input_dir.glob("RES*.json") if not f.name.startswith("_"))


def load_sub_kgs(input_dir: Path) -> tuple:
    all_raw_entities, all_raw_edges = [], []
    loaded = 0
    for kg_path in find_sub_kg_files(input_dir):
        res_id = kg_path.stem.split("_")[0]
        with open(kg_path) as f:
            kg = json.load(f)
        for node in kg.get("nodes", []):
            all_raw_entities.append({
                "res_id": res_id, "kg_id": node["id"],
                "text": node["text"], "type": node.get("type", "entity"),
                "evidence": node.get("evidence", ""), "turn_id": node.get("turn_id", ""),
            })
        for edge in kg.get("edges", []):
            all_raw_edges.append({
                "res_id": res_id, "source_id": edge["source_id"],
                "target_id": edge["target_id"], "type": edge["type"],
                "evidence": edge.get("evidence", ""), "turn_id": edge.get("turn_id", ""),
            })
        loaded += 1
    return all_raw_entities, all_raw_edges, loaded


# ============================================================
# HPO-Only Entity Resolution
# ============================================================
def entity_resolution_hpo_only(all_raw_entities: list, embed_model,
                                syn_to_canon: dict) -> tuple:
    type_groups = defaultdict(list)
    for ent in all_raw_entities:
        type_groups[ent["type"]].append(ent)

    canonical_map = {}
    merge_decisions = []
    stats = {"auto": 0, "hpo_merge": 0, "hpo_keep": 0, "unknown_kept": 0}

    for ent_type, entities in type_groups.items():
        unique_names = sorted(set(normalize(e["text"]) for e in entities))
        print(f"  {ent_type}: {len(unique_names)} unique names")

        if len(unique_names) <= 1:
            canon = unique_names[0] if unique_names else ""
            for e in entities:
                canonical_map[(e["res_id"], e["kg_id"])] = canon
            continue

        emb_results = embed_model.get_text_embedding_batch(unique_names)
        embeddings = {name: np.array(emb) for name, emb in zip(unique_names, emb_results)}

        parent = {n: n for n in unique_names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            parent[find(x)] = find(y)

        n = len(unique_names)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = unique_names[i], unique_names[j]
                if is_negated(a) != is_negated(b):
                    continue
                sim = cosine_sim(embeddings[a], embeddings[b])

                if sim >= SIM_HIGH:
                    union(a, b)
                    stats["auto"] += 1
                    continue

                if sim < SIM_LOW:
                    continue

                hpo_dec, hpo_canon = hpo_resolve(a, b, syn_to_canon)
                if hpo_dec == "merge":
                    union(a, b)
                    stats["hpo_merge"] += 1
                    merge_decisions.append({
                        "entity_type": ent_type, "a": a, "b": b,
                        "sim": round(sim, 4), "decision": "HPO_MERGE",
                        "canonical": hpo_canon,
                    })
                elif hpo_dec == "keep_separate":
                    stats["hpo_keep"] += 1
                else:
                    stats["unknown_kept"] += 1

        groups = defaultdict(list)
        for name in unique_names:
            groups[find(name)].append(name)

        name_to_canonical = {}
        for root, members in groups.items():
            canon = None
            for dec in merge_decisions:
                if dec["entity_type"] == ent_type and dec.get("canonical"):
                    if normalize(dec["a"]) in members or normalize(dec["b"]) in members:
                        hpo_c = dec["canonical"]
                        if hpo_c and normalize(hpo_c) in [normalize(m) for m in members]:
                            canon = normalize(hpo_c)
                            break
            if not canon:
                canon = min(members, key=len)
            for name in members:
                name_to_canonical[name] = canon

        for e in entities:
            canonical_map[(e["res_id"], e["kg_id"])] = name_to_canonical.get(
                normalize(e["text"]), normalize(e["text"])
            )

    print(f"\n  Decisions: AUTO={stats['auto']}, HPO_MERGE={stats['hpo_merge']}, "
          f"HPO_KEEP={stats['hpo_keep']}, UNKNOWN_KEPT={stats['unknown_kept']}")
    return canonical_map, merge_decisions, stats


def build_unified_graph(all_raw_entities: list, all_raw_edges: list,
                        canonical_map: dict) -> tuple:
    entity_nodes_map = {}
    node_key_to_id = {}
    node_counter = 1

    for ent in all_raw_entities:
        canon = canonical_map[(ent["res_id"], ent["kg_id"])]
        node_key = f"{canon}|{ent['type']}"
        if node_key not in entity_nodes_map:
            node_id = f"E_{node_counter:04d}"
            node_counter += 1
            node_key_to_id[node_key] = node_id
            entity_nodes_map[node_key] = {
                "id": node_id, "text": canon, "type": ent["type"], "occurrences": [],
            }
        entity_nodes_map[node_key]["occurrences"].append({
            "res_id": ent["res_id"], "turn_id": ent["turn_id"],
        })

    id_to_node_id = {}
    for ent in all_raw_entities:
        canon = canonical_map[(ent["res_id"], ent["kg_id"])]
        node_key = f"{canon}|{ent['type']}"
        id_to_node_id[(ent["res_id"], ent["kg_id"])] = node_key_to_id[node_key]

    edges = []
    for edge in all_raw_edges:
        src_id = id_to_node_id.get((edge["res_id"], edge["source_id"]))
        tgt_id = id_to_node_id.get((edge["res_id"], edge["target_id"]))
        if src_id and tgt_id and src_id != tgt_id:
            edges.append({
                "source_id": src_id, "target_id": tgt_id,
                "type": edge["type"],
                "res_id": edge["res_id"], "turn_id": edge["turn_id"],
            })

    return list(entity_nodes_map.values()), edges


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="HPO-only KG merger: embedding + HPO ontology (no LLM)"
    )
    parser.add_argument("--input",  required=True, help="Input dir with sub-KG JSON files")
    parser.add_argument("--output", required=True, help="Output dir for unified graph")
    args = parser.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = input_dir.name
    graph_filename = f"unified_graph_{suffix}.json"
    er_filename    = f"er_merge_decisions_{suffix}.json"

    print("KG Graph Merger — HPO-Only (no LLM)")
    print(f"  Input:  {input_dir}")
    print(f"  Output: {output_dir / graph_filename}")
    print("=" * 60)

    print("Loading HPO reference...")
    syn_to_canon, _ = load_hpo_lookup(HPO_PATH)

    print("Loading bge-m3...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

    all_raw_entities, all_raw_edges, loaded = load_sub_kgs(input_dir)
    print(f"Loaded {loaded} sub-KGs: {len(all_raw_entities)} entities, {len(all_raw_edges)} edges")

    unique_before = len(set(normalize(e["text"]) for e in all_raw_entities))
    print(f"\nEntity Resolution ({unique_before} unique names before):")
    canonical_map, merge_decisions, stats = entity_resolution_hpo_only(
        all_raw_entities, embed_model, syn_to_canon
    )
    unique_after = len(set(canonical_map.values()))
    print(f"  {unique_before} → {unique_after} canonical entities")

    nodes, edges = build_unified_graph(all_raw_entities, all_raw_edges, canonical_map)

    with open(output_dir / er_filename, "w") as f:
        json.dump({
            "method": "hpo_only",
            "embedding_model": "BAAI/bge-m3",
            "sim_range": [SIM_LOW, SIM_HIGH],
            "unique_before": unique_before,
            "unique_after": unique_after,
            "stats": stats,
            "llm_tokens": {"prompt": 0, "completion": 0, "total": 0},
            "merge_decisions": merge_decisions,
        }, f, indent=2, ensure_ascii=False)

    with open(output_dir / graph_filename, "w") as f:
        json.dump({"nodes": nodes, "edges": edges}, f, indent=2, ensure_ascii=False)

    print(f"\nUnified graph: {len(nodes)} nodes, {len(edges)} edges")
    print(f"Saved: {output_dir / graph_filename}")
    print("Done.")


if __name__ == "__main__":
    main()
