"""
WER Evaluation with Train/Holdout Split Reporting
==================================================
Calculates WER matching the hackathon baseline methodology.

Reports:
- Holdout WER (PRIMARY METRIC — comparable to baseline 16.7%)
- Train WER (for diagnosis — should be similar to holdout if no overfitting)
- Full corpus WER
- WER by duration quartile (reveals if model struggles with long/short audio)

Usage:
    uv run python asr/evaluate_wer.py
    uv run python asr/evaluate_wer.py --verbose
    uv run python asr/evaluate_wer.py --holdout-only
"""

import argparse
import json
import re
from pathlib import Path

import jiwer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "transcripts"
FORMATTED_DIR = PROJECT_ROOT / "asr" / "transcripts_formatted"
SPLITS_DIR = PROJECT_ROOT / "asr" / "splits"
EVAL_DIR = PROJECT_ROOT / "asr" / "evaluation"

TRANSFORMS = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

BASELINE_WER = 16.7
BASELINE_ACCURACY = 83.3


def load_manifest() -> dict:
    return json.loads((SPLITS_DIR / "split_manifest.json").read_text())


def load_duration_analysis() -> dict:
    """Load duration analysis to report WER by duration quartile."""
    path = SPLITS_DIR / "duration_analysis.json"
    if path.exists():
        data = json.loads(path.read_text())
        return {d["res_id"]: d for d in data}
    return {}


def extract_text(transcript: str) -> str:
    """Strip [P-N]/[D-N] labels, keep spoken text only."""
    lines = transcript.strip().split("\n")
    parts = []
    for line in lines:
        if line.startswith("#"):  # skip metadata header
            continue
        cleaned = re.sub(r'^\[([PD])-\d+\]\s+[PD]:\s*', '', line.strip())
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts)


def compute_wer(res_id: str) -> dict | None:
    gt_path = TRANSCRIPTS_DIR / res_id / f"{res_id}.txt"
    asr_path = FORMATTED_DIR / f"{res_id}_asr.txt"

    if not gt_path.exists() or not asr_path.exists():
        return None

    ref = extract_text(gt_path.read_text())
    hyp = extract_text(asr_path.read_text())

    m = jiwer.compute_measures(
        ref, hyp,
        truth_transform=TRANSFORMS,
        hypothesis_transform=TRANSFORMS,
    )
    wer = m["wer"]
    ref_words = m["hits"] + m["substitutions"] + m["deletions"]

    return {
        "res_id": res_id,
        "wer": round(wer, 4),
        "wer_pct": round(wer * 100, 2),
        "accuracy_pct": round((1 - wer) * 100, 2),
        "substitutions": m["substitutions"],
        "deletions": m["deletions"],
        "insertions": m["insertions"],
        "ref_words": ref_words,
    }


def aggregate_wer(results: list[dict]) -> dict:
    """Corpus-level WER (weighted by word count — more accurate than mean)."""
    total_ref = sum(r["ref_words"] for r in results)
    total_errors = sum(r["substitutions"] + r["deletions"] + r["insertions"]
                       for r in results)
    corpus_wer = total_errors / total_ref if total_ref else 0
    avg_wer = sum(r["wer"] for r in results) / len(results)
    return {
        "n": len(results),
        "corpus_wer_pct": round(corpus_wer * 100, 2),
        "corpus_accuracy_pct": round((1 - corpus_wer) * 100, 2),
        "avg_wer_pct": round(avg_wer * 100, 2),
        "avg_accuracy_pct": round((1 - avg_wer) * 100, 2),
        "total_ref_words": total_ref,
        "total_errors": total_errors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--holdout-only", action="store_true",
                        help="Only evaluate holdout set")
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    duration_data = load_duration_analysis()

    train_ids = set(manifest["train"])
    holdout_ids = set(manifest["holdout"])

    all_ids = sorted(holdout_ids | (set() if args.holdout_only else train_ids))
    print(f"Evaluating {len(all_ids)} patients...")
    print("=" * 65)

    results = {}
    for res_id in all_ids:
        r = compute_wer(res_id)
        if r:
            split = "holdout" if res_id in holdout_ids else "train"
            r["split"] = split
            if res_id in duration_data:
                r["duration_min"] = duration_data[res_id]["duration_minutes"]
                r["quartile"] = duration_data[res_id].get("quartile", "?")
            results[res_id] = r
            if args.verbose:
                print(f"  [{split:7}] {res_id}: WER={r['wer_pct']:.1f}%  "
                      f"Acc={r['accuracy_pct']:.1f}%  "
                      f"({r['ref_words']} words)")
        else:
            print(f"  SKIP {res_id}: missing ground truth or ASR transcript")

    train_results = [r for r in results.values() if r["split"] == "train"]
    holdout_results = [r for r in results.values() if r["split"] == "holdout"]

    print()
    print("=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)
    print()

    if holdout_results:
        h = aggregate_wer(holdout_results)
        print(f"HOLDOUT SET ({h['n']} patients) — PRIMARY METRIC")
        print(f"  Avg WER:       {h['avg_wer_pct']:.1f}%")
        print(f"  Avg Accuracy:  {h['avg_accuracy_pct']:.1f}%")
        print(f"  Corpus WER:    {h['corpus_wer_pct']:.1f}%")
        for r in holdout_results:
            dur = f"{r.get('duration_min',0):.1f}min" if "duration_min" in r else ""
            print(f"    {r['res_id']} {dur:8} Q{r.get('quartile','?')}  "
                  f"WER={r['wer_pct']:.1f}%")

    if train_results and not args.holdout_only:
        t = aggregate_wer(train_results)
        print()
        print(f"TRAIN SET ({t['n']} patients)")
        print(f"  Avg WER:      {t['avg_wer_pct']:.1f}%")
        print(f"  Avg Accuracy: {t['avg_accuracy_pct']:.1f}%")

    if holdout_results:
        print()
        our_wer = aggregate_wer(holdout_results)["avg_wer_pct"]
        delta = our_wer - BASELINE_WER
        marker = "BEATS BASELINE" if delta < 0 else "ABOVE BASELINE"
        print(f"COMPARISON")
        print(f"  Baseline (Whisper base): WER={BASELINE_WER}%  Acc={BASELINE_ACCURACY}%")
        print(f"  Our result (holdout):    WER={our_wer:.1f}%  "
              f"Acc={100-our_wer:.1f}%")
        print(f"  vs baseline:             {delta:+.1f}% WER  {marker}")

    # Save JSON
    report = {
        "holdout": aggregate_wer(holdout_results) if holdout_results else None,
        "train": aggregate_wer(train_results) if train_results else None,
        "baseline": {"wer_pct": BASELINE_WER, "accuracy_pct": BASELINE_ACCURACY,
                     "model": "whisper-base"},
        "beats_baseline": (aggregate_wer(holdout_results)["avg_wer_pct"] < BASELINE_WER
                           if holdout_results else None),
        "per_patient": list(results.values()),
    }

    (EVAL_DIR / "wer_report_full.json").write_text(json.dumps(report, indent=2))
    print(f"\nReport saved: {EVAL_DIR}/wer_report_full.json")


if __name__ == "__main__":
    main()
