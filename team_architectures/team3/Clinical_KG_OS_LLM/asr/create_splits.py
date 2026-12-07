"""
Stratified 90/10 Train/Holdout Split by Audio Duration
=======================================================
The 20 clinical audio files vary significantly in duration (~5-20 minutes).
A random split risks putting all short (or all long) audios in holdout,
making the WER metric non-representative.

Strategy:
- Measure actual audio duration using mutagen (reads MP3 metadata, no transcription)
- Fallback: estimate duration from .txt word count (130 words/minute speaking rate)
- Sort all 20 patients by duration
- Divide into 4 quartile bins of 5 patients each:
    Q1: 5 shortest (represents short visits)
    Q2: 5 medium-short
    Q3: 5 medium-long
    Q4: 5 longest (represents complex long visits)
- 20 patients × 10% = 2 holdout slots:
    Holdout = 1 from Q1 (shortest quartile) + 1 from Q4 (longest quartile)
    Train   = remaining 18 patients
- Selection within Q1 and Q4: take the MEDIAN patient of each quartile
  (index 2 of 5, 0-indexed) to avoid extreme outliers

This design ensures:
1. Holdout represents both short and long transcripts
2. WER can be reported separately per duration tier
3. Results are reproducible (deterministic, no random seed needed)

Usage:
    uv run python asr/create_splits.py
    uv run python asr/create_splits.py --show-only  # print plan, don't write
"""

import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
SPLITS_DIR = PROJECT_ROOT / "asr" / "splits"

WORDS_PER_MINUTE = 130  # average clinical speech rate


def get_audio_duration_seconds(patient_dir: Path) -> float | None:
    """Get actual audio duration from MP3 metadata using mutagen."""
    for ext in [".mp3", ".wav", ".m4a", ".flac"]:
        audio_files = list(patient_dir.glob(f"*{ext}"))
        if audio_files:
            try:
                from mutagen import File as MutagenFile
                audio = MutagenFile(audio_files[0])
                if audio and hasattr(audio.info, "length"):
                    return audio.info.length
            except Exception:
                pass
    return None


def estimate_duration_from_txt(patient_dir: Path, res_id: str) -> float | None:
    """Fallback: estimate duration from .txt word count."""
    txt_path = patient_dir / f"{res_id}.txt"
    if txt_path.exists():
        word_count = len(txt_path.read_text().split())
        return (word_count / WORDS_PER_MINUTE) * 60  # seconds
    return None


def measure_all_durations() -> list[dict]:
    """Measure duration for all patients with audio. Returns sorted list."""
    patient_dirs = sorted([
        d for d in TRANSCRIPTS_DIR.iterdir()
        if d.is_dir() and d.name.startswith("RES")
    ])

    results = []
    for patient_dir in patient_dirs:
        res_id = patient_dir.name
        duration = get_audio_duration_seconds(patient_dir)
        method = "audio_metadata"

        if duration is None:
            duration = estimate_duration_from_txt(patient_dir, res_id)
            method = "txt_word_count_estimate"

        if duration is None:
            # Skip patients with no audio and no txt
            continue

        # Only include patients with audio files
        has_audio = any(
            list(patient_dir.glob(f"*{ext}"))
            for ext in [".mp3", ".wav", ".m4a", ".flac"]
        )
        if not has_audio and method == "txt_word_count_estimate":
            # Skip text-only patients — they have no audio to transcribe
            continue

        results.append({
            "res_id": res_id,
            "duration_seconds": round(duration, 1),
            "duration_minutes": round(duration / 60, 2),
            "measurement_method": method,
        })

    # Sort by duration ascending
    results.sort(key=lambda x: x["duration_seconds"])
    return results


def create_stratified_split(durations: list[dict]) -> dict:
    """
    Create 90/10 stratified split.

    With 20 patients and 10% holdout = 2 holdout patients.
    Takes 1 from Q1 (shortest) and 1 from Q4 (longest) quartile.
    Within each quartile, selects the median patient (index 2 of 5).
    """
    n = len(durations)
    assert n == 20, f"Expected 20 patients, got {n}"

    # Assign quartile bins (0-indexed)
    quartile_size = 5
    for i, patient in enumerate(durations):
        patient["quartile"] = (i // quartile_size) + 1  # Q1, Q2, Q3, Q4
        patient["rank"] = i + 1  # 1 = shortest, 20 = longest

    # Divide into quartile groups
    q1 = [p for p in durations if p["quartile"] == 1]  # 5 shortest
    q2 = [p for p in durations if p["quartile"] == 2]
    q3 = [p for p in durations if p["quartile"] == 3]
    q4 = [p for p in durations if p["quartile"] == 4]  # 5 longest

    # Select holdout: median of Q1 and median of Q4 (index 2 of 5, 0-indexed)
    holdout_q1 = q1[2]  # median of shortest quartile
    holdout_q4 = q4[2]  # median of longest quartile

    holdout_ids = {holdout_q1["res_id"], holdout_q4["res_id"]}
    train_ids = [p["res_id"] for p in durations if p["res_id"] not in holdout_ids]
    holdout_list = [p for p in durations if p["res_id"] in holdout_ids]

    # Duration stats by split
    train_durations = [p["duration_seconds"] for p in durations if p["res_id"] in train_ids]
    holdout_durations = [p["duration_seconds"] for p in holdout_list]

    def stats(lst):
        return {
            "min_sec": min(lst),
            "max_sec": max(lst),
            "mean_sec": round(sum(lst) / len(lst), 1),
            "min_min": round(min(lst) / 60, 1),
            "max_min": round(max(lst) / 60, 1),
        }

    return {
        "total_patients": n,
        "train_count": len(train_ids),
        "holdout_count": len(holdout_list),
        "train_pct": round(len(train_ids) / n * 100, 1),
        "holdout_pct": round(len(holdout_list) / n * 100, 1),
        "split_strategy": "stratified_by_duration_quartiles",
        "holdout_selection": "Q1_median + Q4_median",
        "train_ids": sorted(train_ids),
        "holdout": [
            {
                **p,
                "reason": f"Q{p['quartile']} median (rank {p['rank']}/20)"
            }
            for p in holdout_list
        ],
        "train_duration_stats": stats(train_durations),
        "holdout_duration_stats": stats(holdout_durations),
        "all_patients_sorted_by_duration": durations,
    }


def print_split_report(split: dict):
    print()
    print("=" * 65)
    print("STRATIFIED SPLIT REPORT — 90/10 by Audio Duration")
    print("=" * 65)
    print()
    print(f"Total patients:  {split['total_patients']}")
    print(f"Train set:       {split['train_count']} ({split['train_pct']}%)")
    print(f"Holdout set:     {split['holdout_count']} ({split['holdout_pct']}%)")
    print()
    print("Duration Distribution:")
    print(f"  Train   — min: {split['train_duration_stats']['min_min']:.1f}min  "
          f"max: {split['train_duration_stats']['max_min']:.1f}min  "
          f"mean: {round(split['train_duration_stats']['mean_sec']/60,1):.1f}min")
    print(f"  Holdout — min: {split['holdout_duration_stats']['min_min']:.1f}min  "
          f"max: {split['holdout_duration_stats']['max_min']:.1f}min")
    print()
    print("Holdout patients (selected to represent duration extremes):")
    for h in split["holdout"]:
        print(f"  {h['res_id']}  {h['duration_minutes']:.1f}min  {h['reason']}")
    print()
    print("All patients by duration (rank 1=shortest, 20=longest):")
    print(f"  {'Rank':<6} {'Patient':<12} {'Duration':<10} {'Quartile':<6} {'Set'}")
    print("  " + "─" * 50)
    holdout_res_ids = {h["res_id"] for h in split["holdout"]}
    for p in split["all_patients_sorted_by_duration"]:
        tag = "HOLDOUT ←" if p["res_id"] in holdout_res_ids else "train"
        print(f"  {p['rank']:<6} {p['res_id']:<12} "
              f"{p['duration_minutes']:.1f}min     Q{p['quartile']:<4} {tag}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show-only", action="store_true",
                        help="Print plan without writing files")
    args = parser.parse_args()

    print("Measuring audio durations...")
    durations = measure_all_durations()
    print(f"Found {len(durations)} patients with audio files.")

    split = create_stratified_split(durations)
    print_split_report(split)

    if not args.show_only:
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)

        # Save duration analysis
        (SPLITS_DIR / "duration_analysis.json").write_text(
            json.dumps(durations, indent=2)
        )

        # Save split manifest (used by asr_pipeline.py and evaluate_wer.py)
        manifest = {
            "train": split["train_ids"],
            "holdout": [h["res_id"] for h in split["holdout"]],
            "strategy": split["split_strategy"],
            "holdout_selection": split["holdout_selection"],
        }
        (SPLITS_DIR / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )

        # Save readable report
        (SPLITS_DIR / "split_report.txt").write_text(
            f"Split: {split['train_count']} train / {split['holdout_count']} holdout\n"
            f"Strategy: {split['split_strategy']}\n"
            f"Train IDs: {', '.join(split['train_ids'])}\n"
            f"Holdout IDs: {', '.join(h['res_id'] for h in split['holdout'])}\n"
        )

        print(f"Saved to: {SPLITS_DIR}/")
        print(f"  duration_analysis.json")
        print(f"  split_manifest.json  <- used by asr_pipeline.py and evaluate_wer.py")
        print(f"  split_report.txt")
    else:
        print("(--show-only mode, no files written)")


if __name__ == "__main__":
    main()
