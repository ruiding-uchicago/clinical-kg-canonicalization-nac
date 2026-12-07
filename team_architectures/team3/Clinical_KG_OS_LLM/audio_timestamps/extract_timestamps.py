"""
Whisper Word-Level Timestamp Extractor
=======================================
Runs faster-whisper on a clinical .mp3 and saves word-level timestamps to JSON.
Uses the approach taught in NLP class (faster-whisper with word_timestamps=True).

Output JSON format per patient:
{
  "res_id": "RES0198",
  "audio_file": "RES0198.mp3",
  "duration_seconds": 312.4,
  "segments": [
    {
      "start": 0.0,
      "end": 4.2,
      "text": "What brought you in today?",
      "words": [
        {"word": "What", "start": 0.0, "end": 0.3, "probability": 0.99},
        ...
      ]
    }
  ]
}

Usage:
    python audio_timestamps/extract_timestamps.py --res-id RES0198
    python audio_timestamps/extract_timestamps.py --all
    python audio_timestamps/extract_timestamps.py --all --model small

Requirements:
    pip install faster-whisper
    ffmpeg must be installed (brew install ffmpeg / apt install ffmpeg)
"""

import argparse
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
OUTPUT_DIR = PROJECT_ROOT / "audio_timestamps" / "timestamps"

# Clinical prompt improves Whisper accuracy on medical vocabulary
INITIAL_PROMPT = (
    "Clinical consultation between a doctor and patient. "
    "Medical terms: COPD, diabetes, hypertension, COVID-19, "
    "Ventolin, Spiriva, atorvastatin, bronchodilators."
)


def find_audio(patient_dir: Path) -> Path | None:
    for ext in [".mp3", ".wav", ".m4a", ".flac"]:
        matches = list(patient_dir.glob(f"*{ext}"))
        if matches:
            return matches[0]
    return None


def transcribe(audio_path: Path, model) -> dict:
    segments_gen, info = model.transcribe(
        str(audio_path),
        language="en",
        beam_size=5,
        word_timestamps=True,
        initial_prompt=INITIAL_PROMPT,
    )

    segments = []
    for seg in segments_gen:
        words = []
        for w in (seg.words or []):
            words.append({
                "word": w.word,
                "start": round(w.start, 3),
                "end": round(w.end, 3),
                "probability": round(w.probability, 4),
            })
        segments.append({
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "text": seg.text.strip(),
            "words": words,
        })

    return {
        "duration_seconds": round(info.duration, 2),
        "language": info.language,
        "segments": segments,
    }


def process_patient(res_id: str, model) -> bool:
    patient_dir = TRANSCRIPTS_DIR / res_id
    audio_file = find_audio(patient_dir)

    if not audio_file:
        print(f"  {res_id}: no audio file found, skipping")
        return False

    out_path = OUTPUT_DIR / f"{res_id}_timestamps.json"
    if out_path.exists():
        print(f"  {res_id}: already done (delete to redo)")
        return True

    print(f"  {res_id}: transcribing {audio_file.name}...", end=" ", flush=True)
    t0 = time.time()

    result = transcribe(audio_file, model)
    result["res_id"] = res_id
    result["audio_file"] = audio_file.name

    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    elapsed = time.time() - t0
    n_words = sum(len(s["words"]) for s in result["segments"])
    print(f"done ({n_words} words, {elapsed:.0f}s) → {out_path.name}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Extract word-level timestamps from clinical audio")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--res-id", type=str, help="Single patient (e.g. RES0198)")
    group.add_argument("--all", action="store_true", help="All patients in data/transcripts/")
    parser.add_argument("--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large-v3"],
                        help="Whisper model size (default: base)")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise SystemExit(
            "faster-whisper not installed.\n"
            "Run: pip install faster-whisper\n"
            "Also ensure ffmpeg is installed on your system."
        )

    print(f"Loading faster-whisper {args.model} model...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    print("Model loaded.\n")

    if args.res_id:
        patients = [args.res_id]
    else:
        patients = sorted(p.name for p in TRANSCRIPTS_DIR.glob("RES*") if p.is_dir())

    print(f"Processing {len(patients)} patients | model: {args.model}")
    print("=" * 60)

    t0 = time.time()
    ok = sum(process_patient(pid, model) for pid in patients)
    elapsed = time.time() - t0

    print("=" * 60)
    print(f"Done. {ok}/{len(patients)} patients | {elapsed/60:.1f} min")
    print(f"Timestamps saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
