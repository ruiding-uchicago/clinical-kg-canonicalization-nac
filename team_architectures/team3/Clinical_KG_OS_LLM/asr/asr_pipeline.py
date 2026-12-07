"""
ASR Pipeline: MP3 → Clinical Transcript (V7f compatible)
=========================================================
Transcribes clinical audio with Whisper and formats output to match
the [P-N]/[D-N] turn format required by the KG pipeline.

Reads split_manifest.json to process train/holdout sets separately.

Usage:
    # All patients (train + holdout)
    uv run python asr/asr_pipeline.py --all

    # Only holdout patients (for final WER evaluation)
    uv run python asr/asr_pipeline.py --holdout

    # Only training patients
    uv run python asr/asr_pipeline.py --train

    # Single patient
    uv run python asr/asr_pipeline.py --res-id RES0198

    # Choose model
    uv run python asr/asr_pipeline.py --all --model large-v3
"""

import argparse
import json
import time
from pathlib import Path

import whisper

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
ASR_DIR = PROJECT_ROOT / "asr"
RAW_DIR = ASR_DIR / "transcripts_raw"
FORMATTED_DIR = ASR_DIR / "transcripts_formatted"
SPLITS_DIR = ASR_DIR / "splits"

DEFAULT_MODEL = "large-v3"

# Clinical context prompt — improves Whisper vocabulary for medical terms
INITIAL_PROMPT = (
    "This is a clinical consultation between a doctor and a patient. "
    "Medical terms include COPD, diabetes, hypertension, COVID-19, "
    "spirometry, bronchodilators, Ventolin, Spiriva, atorvastatin, "
    "and common medications. The doctor asks questions and the patient answers."
)


def load_split_manifest() -> dict:
    """Load the split manifest created by create_splits.py."""
    manifest_path = SPLITS_DIR / "split_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "split_manifest.json not found. Run create_splits.py first."
        )
    return json.loads(manifest_path.read_text())


def find_audio_file(patient_dir: Path) -> Path | None:
    for ext in [".mp3", ".wav", ".m4a", ".flac"]:
        candidates = list(patient_dir.glob(f"*{ext}"))
        if candidates:
            return candidates[0]
    return None


def transcribe_audio(audio_path: Path, model: whisper.Whisper) -> dict:
    print(f"  Transcribing {audio_path.name}...", flush=True)
    result = model.transcribe(
        str(audio_path),
        language="en",
        task="transcribe",
        initial_prompt=INITIAL_PROMPT,
        word_timestamps=True,
        verbose=False,
    )
    return result


def assign_speakers(segments: list) -> list[dict]:
    """
    Heuristic speaker diarization using pause detection.
    Doctor speaks first (clinical convention).
    Pauses > 1.5 seconds signal a speaker change.
    """
    if not segments:
        return []

    PAUSE_THRESHOLD = 1.5
    current_speaker = "D"
    turns = []
    current_text = []
    current_start = segments[0]["start"]
    prev_end = segments[0]["end"]

    for seg in segments:
        pause = seg["start"] - prev_end
        if pause > PAUSE_THRESHOLD and current_text:
            turns.append({
                "speaker": current_speaker,
                "text": " ".join(current_text).strip(),
                "start": current_start,
                "end": prev_end,
            })
            current_speaker = "P" if current_speaker == "D" else "D"
            current_text = [seg["text"].strip()]
            current_start = seg["start"]
        else:
            current_text.append(seg["text"].strip())
        prev_end = seg["end"]

    if current_text:
        turns.append({
            "speaker": current_speaker,
            "text": " ".join(current_text).strip(),
            "start": current_start,
            "end": prev_end,
        })
    return turns


def format_as_transcript(turns: list[dict]) -> str:
    """Format turns as [P-N]/[D-N] clinical transcript format."""
    lines = []
    doctor_count = 0
    patient_count = 0

    for turn in turns:
        speaker = turn["speaker"]
        text = turn["text"]
        if not text:
            continue
        if speaker == "D":
            doctor_count += 1
            turn_id = doctor_count
        else:
            patient_count += 1
            turn_id = patient_count
        lines.append(f"[{speaker}-{turn_id}] {speaker}: {text}")

    return "\n\n".join(lines)


def process_patient(res_id: str, model: whisper.Whisper, split_label: str) -> dict:
    """Process a single patient. Returns stats dict."""
    patient_dir = TRANSCRIPTS_DIR / res_id
    audio_file = find_audio_file(patient_dir)

    if not audio_file:
        print(f"  {res_id}: NO AUDIO FILE")
        return {"res_id": res_id, "status": "no_audio", "split": split_label}

    # Skip if already transcribed
    out_path = FORMATTED_DIR / f"{res_id}_asr.txt"
    if out_path.exists():
        print(f"  [{split_label}] {res_id}: SKIP (already transcribed)")
        return {"res_id": res_id, "status": "skipped", "split": split_label}

    start = time.time()
    result = transcribe_audio(audio_file, model)
    turns = assign_speakers(result["segments"])
    formatted = format_as_transcript(turns)
    elapsed = time.time() - start

    # Save raw
    (RAW_DIR / f"{res_id}_raw.txt").write_text(result["text"])

    # Save formatted — include split label in metadata header
    header = f"# ASR Transcript | {res_id} | split:{split_label}\n\n"
    out_path.write_text(header + formatted)

    word_count = len(result["text"].split())
    print(f"  [{split_label}] {res_id}: {len(turns)} turns, {word_count} words, {elapsed:.0f}s")

    return {
        "res_id": res_id,
        "status": "ok",
        "split": split_label,
        "turns": len(turns),
        "words": word_count,
        "elapsed_s": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="ASR Pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="All patients")
    group.add_argument("--train", action="store_true", help="Train set only")
    group.add_argument("--holdout", action="store_true", help="Holdout set only")
    group.add_argument("--res-id", type=str, help="Single patient")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        choices=["base", "small", "medium", "large-v2", "large-v3"])
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FORMATTED_DIR.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest()
    train_ids = set(manifest["train"])
    holdout_ids = set(manifest["holdout"])

    if args.res_id:
        split_label = "holdout" if args.res_id in holdout_ids else "train"
        patients = [(args.res_id, split_label)]
    elif args.holdout:
        patients = [(pid, "holdout") for pid in sorted(holdout_ids)]
    elif args.train:
        patients = [(pid, "train") for pid in sorted(train_ids)]
    else:  # --all
        patients = (
            [(pid, "train") for pid in sorted(train_ids)] +
            [(pid, "holdout") for pid in sorted(holdout_ids)]
        )

    print(f"Loading Whisper {args.model}...")
    model = whisper.load_model(args.model)
    print(f"Model loaded.")
    print("=" * 60)
    print(f"Processing {len(patients)} patients  "
          f"({sum(1 for _,s in patients if s=='train')} train, "
          f"{sum(1 for _,s in patients if s=='holdout')} holdout)")
    print("=" * 60)

    start_total = time.time()
    stats = []
    for res_id, split_label in patients:
        s = process_patient(res_id, model, split_label)
        stats.append(s)

    total_elapsed = time.time() - start_total
    ok = sum(1 for s in stats if s.get("status") == "ok")

    print("=" * 60)
    print(f"Done. OK: {ok}/{len(patients)} | Time: {total_elapsed/60:.1f} min")
    print(f"Output: {FORMATTED_DIR}/")


if __name__ == "__main__":
    main()
