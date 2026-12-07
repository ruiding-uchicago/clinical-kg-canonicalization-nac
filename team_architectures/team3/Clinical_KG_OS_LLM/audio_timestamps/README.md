# Audio Timestamp Tagging

Tags every KG node with the exact moment it was mentioned in the audio recording.
A user can click any node in the KG visualization and jump straight to that point.

## How it works

1. **`extract_timestamps.py`** — runs `faster-whisper` on the `.mp3` with
   `word_timestamps=True`, saving a JSON with start/end times for every word.

2. **`tag_kg_nodes.py`** — matches each KG node's `evidence` text against the
   Whisper word stream using normalized word overlap + sequence similarity,
   then writes `audio_start` and `audio_end` (seconds) onto each node.

## Node output format

```json
{
  "id": "N_003",
  "text": "shortness of breath",
  "type": "SYMPTOM",
  "evidence": "I've had shortness of breath",
  "turn_id": "P-2",
  "audio_start": 42.3,
  "audio_end":   45.1
}
```

## Setup

```bash
pip install faster-whisper

# ffmpeg (required by Whisper)
# macOS:   brew install ffmpeg
# Ubuntu:  sudo apt-get install ffmpeg
# Windows: https://ffmpeg.org/download.html
```

## Usage

```bash
# Step 1 — extract word-level timestamps from audio
python audio_timestamps/extract_timestamps.py --all --model base

# Step 2 — tag KG nodes with timestamps
python audio_timestamps/tag_kg_nodes.py --all \
    --kg-dir my_kg \
    --timestamps-dir audio_timestamps/timestamps \
    --output-dir my_kg_timestamped
```

## WER evaluation

Gus's pipeline already includes full WER evaluation in `asr/evaluate_wer.py`.
Run it after `asr/asr_pipeline.py` to compare against the baseline (16.7% WER).
