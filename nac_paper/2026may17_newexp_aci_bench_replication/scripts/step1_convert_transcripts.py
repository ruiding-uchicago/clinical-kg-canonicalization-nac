#!/usr/bin/env python3
"""
Convert ACI-Bench valid.csv (20 encounters) to hackathon transcript format.

ACI-Bench dialogue lines look like:
    [doctor] hi , how are you ?
    [patient] doing okay .

Hackathon platform parse_transcript expects:
    [D-1] D: hi , how are you ?

    [P-1] P: doing okay .

We renumber D-turns and P-turns independently (matching RES* convention).
Consecutive same-speaker lines are merged into one turn.

Output:
    data/aci_transcripts/ACI001/ACI001.txt
    ...
    data/aci_transcripts/ACI020/ACI020.txt
"""
from __future__ import annotations
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "aci_bench_raw" / "data" / "challenge_data" / "valid.csv"
OUT_DIR = ROOT / "data" / "aci_transcripts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Match ANY [speaker_tag] anywhere in the line, not just at start.
SPEAKER_TAG_RE = re.compile(r"\[([a-z_]+)\]\s*", re.IGNORECASE)


def normalize_speaker(tag: str) -> str:
    t = tag.lower()
    # Any tag containing "doctor", "nurse", "clinician" → D
    if "doctor" in t or "nurse" in t or "clinician" in t or "provider" in t:
        return "D"
    # Everything else (patient, patient_guest, family, guest_family) → P
    return "P"


def convert_dialogue(text: str) -> str:
    """Parse [doctor]/[patient] dialogue and emit [D-N] D: ... format.

    Handles:
      (a) ACI-Bench-style line-per-turn ([doctor] ... \n [patient] ...)
      (b) embedded-tag prose where multiple [doctor]/[patient_guest] tags
          appear inline on the same physical line (some ACI rows).
    """
    # Flatten all lines into one stream of (speaker, content) by splitting on
    # any [speaker_tag] regardless of newline.
    flat = " ".join(text.splitlines())
    segments = []
    pos = 0
    last_speaker = None
    for m in SPEAKER_TAG_RE.finditer(flat):
        if last_speaker is not None:
            content = flat[pos:m.start()].strip()
            if content:
                segments.append((last_speaker, content))
        last_speaker = normalize_speaker(m.group(1))
        pos = m.end()
    if last_speaker is not None:
        tail = flat[pos:].strip()
        if tail:
            segments.append((last_speaker, tail))
    lines = segments

    # Merge consecutive same-speaker turns
    merged = []
    for sp, txt in lines:
        if merged and merged[-1][0] == sp:
            merged[-1] = (sp, merged[-1][1] + " " + txt)
        else:
            merged.append((sp, txt))

    # Renumber D and P independently
    out = []
    d_n, p_n = 0, 0
    for sp, txt in merged:
        if not txt:
            continue
        if sp == "D":
            d_n += 1
            out.append(f"[D-{d_n}] D: {txt}")
        else:
            p_n += 1
            out.append(f"[P-{p_n}] P: {txt}")
    # Use blank lines between turns to match RES* convention
    return "\n\n".join(out) + "\n"


def main():
    with open(RAW_CSV) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20, f"expected 20 valid rows, got {len(rows)}"

    mapping = []
    for i, row in enumerate(rows, start=1):
        aci_id = f"ACI{i:03d}"
        out_subdir = OUT_DIR / aci_id
        out_subdir.mkdir(parents=True, exist_ok=True)
        converted = convert_dialogue(row["dialogue"])
        (out_subdir / f"{aci_id}.txt").write_text(converted, encoding="utf-8")
        # also save reference clinical note + metadata for traceability
        (out_subdir / f"{aci_id}_note.txt").write_text(row.get("note", "") or "", encoding="utf-8")
        mapping.append({
            "aci_id": aci_id,
            "encounter_id": row.get("encounter_id", ""),
            "dataset": row.get("dataset", ""),
            "n_turns": converted.count("[D-") + converted.count("[P-"),
            "n_chars": len(converted),
        })
        print(f"  {aci_id}  encounter={row.get('encounter_id'):20}  turns={mapping[-1]['n_turns']:3}  chars={mapping[-1]['n_chars']:5}")

    import json
    (OUT_DIR / "_mapping.json").write_text(json.dumps(mapping, indent=2))
    print(f"\nWrote {len(mapping)} transcripts to {OUT_DIR}")


if __name__ == "__main__":
    main()
