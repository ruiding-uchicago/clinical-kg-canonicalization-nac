"""
KG Node Timestamp Tagger
=========================
Matches KG node evidence text to Whisper word-level timestamps and adds
audio_start / audio_end fields to each node.

This enables click-to-timestamp UX: a user can click any node in the KG
visualization and jump directly to that moment in the audio recording.

Matching strategy:
  1. Each KG node has an "evidence" field (short quote from transcript)
     and a "turn_id" (e.g. "P-3", "D-7").
  2. We find the Whisper segment whose text best matches the evidence
     using normalized word overlap (handles minor ASR differences).
  3. We assign that segment's start/end as the node's audio timestamp.
  4. If word-level timestamps exist, we narrow down to the exact word span.

Output: enriched KG JSON with two new fields per node:
  "audio_start": 42.3   (seconds from start of recording)
  "audio_end":   45.1

Usage:
    python audio_timestamps/tag_kg_nodes.py \
        --kg my_kg/RES0198_v7f.json \
        --timestamps audio_timestamps/timestamps/RES0198_timestamps.json \
        --output my_kg_timestamped/RES0198_v7f.json

    # Process all patients at once
    python audio_timestamps/tag_kg_nodes.py --all \
        --kg-dir my_kg \
        --timestamps-dir audio_timestamps/timestamps \
        --output-dir my_kg_timestamped
"""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def word_overlap(a: str, b: str) -> float:
    """Fraction of words in a that appear in b."""
    words_a = set(normalize(a).split())
    words_b = set(normalize(b).split())
    if not words_a:
        return 0.0
    return len(words_a & words_b) / len(words_a)


def sequence_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def find_best_segment(evidence: str, segments: list[dict]) -> dict | None:
    """Find the Whisper segment that best matches the evidence text."""
    if not evidence or not segments:
        return None

    best_seg = None
    best_score = 0.0

    for seg in segments:
        # Combine word overlap and sequence similarity for robust matching
        overlap = word_overlap(evidence, seg["text"])
        similarity = sequence_similarity(evidence, seg["text"])
        score = 0.6 * overlap + 0.4 * similarity

        if score > best_score:
            best_score = score
            best_seg = seg

    # Only return if we have a reasonable match
    return best_seg if best_score >= 0.25 else None


def find_word_span(evidence: str, words: list[dict]) -> tuple[float, float] | None:
    """
    Narrow down to the exact word span within a segment.
    Returns (start, end) in seconds, or None if no match found.
    """
    if not words or not evidence:
        return None

    evidence_words = normalize(evidence).split()
    segment_words = [normalize(w["word"]) for w in words]

    best_start_idx = None
    best_score = 0.0

    for i in range(len(segment_words)):
        window = segment_words[i:i + len(evidence_words)]
        if not window:
            continue
        score = word_overlap(" ".join(evidence_words), " ".join(window))
        if score > best_score:
            best_score = score
            best_start_idx = i

    if best_start_idx is None or best_score < 0.4:
        return None

    end_idx = min(best_start_idx + len(evidence_words) - 1, len(words) - 1)
    return words[best_start_idx]["start"], words[end_idx]["end"]


def tag_nodes(kg: dict, timestamps: dict) -> tuple[dict, dict]:
    """
    Add audio_start / audio_end to each KG node.
    Returns (enriched_kg, stats).
    """
    segments = timestamps.get("segments", [])
    nodes = kg.get("nodes", [])

    tagged = 0
    unmatched = 0

    for node in nodes:
        evidence = node.get("evidence", "")
        seg = find_best_segment(evidence, segments)

        if seg is None:
            node["audio_start"] = None
            node["audio_end"] = None
            unmatched += 1
            continue

        # Try to narrow to word-level span
        span = find_word_span(evidence, seg.get("words", []))
        if span:
            node["audio_start"] = round(span[0], 3)
            node["audio_end"] = round(span[1], 3)
        else:
            node["audio_start"] = round(seg["start"], 3)
            node["audio_end"] = round(seg["end"], 3)

        tagged += 1

    stats = {
        "total_nodes": len(nodes),
        "tagged": tagged,
        "unmatched": unmatched,
        "coverage_pct": round(tagged / len(nodes) * 100, 1) if nodes else 0,
    }

    enriched_kg = {**kg, "nodes": nodes, "_audio": {
        "audio_file": timestamps.get("audio_file"),
        "duration_seconds": timestamps.get("duration_seconds"),
        "timestamp_coverage_pct": stats["coverage_pct"],
    }}

    return enriched_kg, stats


def process_one(kg_path: Path, timestamps_path: Path, output_path: Path) -> dict:
    kg = json.loads(kg_path.read_text(encoding="utf-8"))
    timestamps = json.loads(timestamps_path.read_text(encoding="utf-8"))

    enriched, stats = tag_nodes(kg, timestamps)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(enriched, indent=2, ensure_ascii=False))

    return stats


def main():
    parser = argparse.ArgumentParser(description="Tag KG nodes with audio timestamps")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--kg", type=str, help="Single KG JSON file")
    mode.add_argument("--all", action="store_true", help="Process all patients")

    parser.add_argument("--timestamps", type=str,
                        help="Timestamps JSON (required with --kg)")
    parser.add_argument("--output", type=str,
                        help="Output path (required with --kg)")
    parser.add_argument("--kg-dir", type=str, default="my_kg",
                        help="Input KG directory (used with --all)")
    parser.add_argument("--timestamps-dir", type=str,
                        default="audio_timestamps/timestamps",
                        help="Timestamps directory (used with --all)")
    parser.add_argument("--output-dir", type=str, default="my_kg_timestamped",
                        help="Output directory (used with --all)")
    args = parser.parse_args()

    if args.kg:
        if not args.timestamps or not args.output:
            raise SystemExit("--timestamps and --output are required with --kg")
        stats = process_one(
            Path(args.kg), Path(args.timestamps), Path(args.output)
        )
        print(f"Tagged {stats['tagged']}/{stats['total_nodes']} nodes "
              f"({stats['coverage_pct']}% coverage)")
        print(f"Output: {args.output}")
        return

    # --all mode
    kg_dir = PROJECT_ROOT / args.kg_dir
    ts_dir = PROJECT_ROOT / args.timestamps_dir
    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    kg_files = sorted(kg_dir.glob("RES*.json"))
    if not kg_files:
        raise SystemExit(f"No KG files found in {kg_dir}")

    print(f"Tagging {len(kg_files)} patients")
    print(f"KG dir:         {kg_dir}")
    print(f"Timestamps dir: {ts_dir}")
    print(f"Output dir:     {out_dir}")
    print("=" * 60)

    total_tagged = 0
    total_nodes = 0

    for kg_path in kg_files:
        res_id = kg_path.name.split("_")[0]
        ts_path = ts_dir / f"{res_id}_timestamps.json"
        out_path = out_dir / kg_path.name

        if not ts_path.exists():
            print(f"  {res_id}: no timestamps file, skipping")
            continue

        stats = process_one(kg_path, ts_path, out_path)
        total_tagged += stats["tagged"]
        total_nodes += stats["total_nodes"]
        print(f"  {res_id}: {stats['tagged']}/{stats['total_nodes']} nodes tagged "
              f"({stats['coverage_pct']}%)")

    overall = round(total_tagged / total_nodes * 100, 1) if total_nodes else 0
    print("=" * 60)
    print(f"Overall: {total_tagged}/{total_nodes} nodes tagged ({overall}%)")
    print(f"Output: {out_dir}/")


if __name__ == "__main__":
    main()
