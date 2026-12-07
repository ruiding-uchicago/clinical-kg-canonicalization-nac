"""Consolidate per-question expert answer files into a single human_grades.json.

Reads `prompts/a001.txt` ... `a100.txt` (one JSON answer per file) and emits
`human_grades.json` in the format the analyzer expects.

Tolerates:
  - JSON wrapped in ``` or ```json fences
  - Leading/trailing whitespace
  - Trailing commas (mild)
  - Single quotes (will try a fallback re-parse with quotes flipped)

Usage:
  python consolidate_expert_answers.py
  # writes /home/ruiding/Hackathon2026/nac_paper/results/spotcheck/human_grades.json
  # then:
  python analyze_human_spotcheck.py --grades .../human_grades.json
"""
import json
import re
import sys
from pathlib import Path

DIR = Path("/home/ruiding/Hackathon2026/nac_paper/results/spotcheck")
PROMPTS = DIR / "prompts"
SAMPLE_PATH = DIR / "sample.json"
OUT_PATH = DIR / "human_grades.json"

DIMS = ["correctness", "completeness", "faithfulness", "relevance"]


def strip_fences(text: str) -> str:
    """Remove leading/trailing ``` and ```json fences if present."""
    t = text.strip()
    # Match ```json ... ``` or ``` ... ```
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", t, re.DOTALL)
    if m:
        return m.group(1).strip()
    return t


def auto_escape_inner_quotes(text: str) -> str:
    """Heuristic: in lines like `"key": "value with "inner" quotes"`, escape the
    inner quotes. We do this by finding lines matching `^\\s*"\\w+":\\s*"...".*$`
    where the value-string is followed by an unbalanced `,` or `}`.

    Approach: walk line by line; for each `"key": "..."` line, if the line has
    >2 unescaped `"`, replace all middle `"` with `\\"`.
    """
    out_lines = []
    pat = re.compile(r'^(\s*"[\w_]+"\s*:\s*)(".*")(\s*[,}]?\s*)$')
    for line in text.splitlines():
        m = pat.match(line)
        if not m:
            out_lines.append(line)
            continue
        prefix, value, suffix = m.group(1), m.group(2), m.group(3)
        # Count quotes in value (excluding the outer ones)
        inner = value[1:-1]
        if '"' in inner:
            # Escape any unescaped " inside
            fixed_inner = re.sub(r'(?<!\\)"', r'\\"', inner)
            value = '"' + fixed_inner + '"'
        out_lines.append(prefix + value + suffix)
    return "\n".join(out_lines)


def try_parse(text: str):
    """Try to parse text as JSON; return obj or None with error message."""
    stripped = strip_fences(text)
    candidates = [
        text,
        stripped,
        # Remove trailing commas
        re.sub(r",(\s*[}\]])", r"\1", stripped),
        # Auto-escape inner quotes (handles humans writing free-text with " inside)
        auto_escape_inner_quotes(stripped),
        re.sub(r",(\s*[}\]])", r"\1", auto_escape_inner_quotes(stripped)),
    ]
    last_err = None
    for c in candidates:
        try:
            return json.loads(c), None
        except Exception as e:
            last_err = str(e)
    return None, last_err


def validate(obj) -> tuple[bool, str]:
    """Schema-check the parsed answer dict."""
    if not isinstance(obj, dict):
        return False, "top-level not a JSON object"
    if "scores" not in obj:
        return False, "missing 'scores'"
    s = obj["scores"]
    if not isinstance(s, dict):
        return False, "'scores' must be a JSON object"
    for d in DIMS:
        v = s.get(d)
        if not isinstance(v, int) or v < 1 or v > 5:
            return False, f"scores.{d} must be integer 1-5 (got {v!r})"
    if "reasoning" not in obj:
        return False, "missing 'reasoning'"
    r = obj["reasoning"]
    if not isinstance(r, dict):
        return False, "'reasoning' must be a JSON object"
    for d in DIMS:
        v = r.get(d)
        if not isinstance(v, str) or not v.strip():
            return False, f"reasoning.{d} must be a non-empty string"
    if "average_score" not in obj or not isinstance(obj["average_score"], (int, float)):
        return False, "missing/invalid 'average_score'"
    if "summary" not in obj or not isinstance(obj["summary"], str) or not obj["summary"].strip():
        return False, "missing 'summary'"
    return True, "ok"


def main():
    sample = json.load(open(SAMPLE_PATH))
    sample_by_seq = {s["seq"]: s for s in sample}

    n_total = len(sample)
    found = []
    missing = []
    bad = []

    for seq in range(1, n_total + 1):
        ans_path = PROMPTS / f"a{seq:03d}.txt"
        if not ans_path.exists():
            missing.append(seq)
            continue
        text = ans_path.read_text(encoding="utf-8")
        if not text.strip():
            missing.append(seq)
            continue
        obj, err = try_parse(text)
        if obj is None:
            bad.append((seq, f"JSON parse: {err}"))
            continue
        ok, msg = validate(obj)
        if not ok:
            bad.append((seq, msg))
            continue
        # Auto-correct average if mismatched
        scores = obj["scores"]
        expected = sum(scores[d] for d in DIMS) / 4.0
        if abs(obj.get("average_score", 0) - expected) > 0.01:
            obj["average_score"] = expected
        found.append((seq, obj))

    print(f"Reading from {PROMPTS}/aNNN.txt …")
    print(f"  Found:    {len(found)}/{n_total}")
    print(f"  Missing:  {len(missing)}")
    print(f"  Invalid:  {len(bad)}")
    if missing:
        print(f"\nMissing seqs: {missing[:30]}{' …' if len(missing) > 30 else ''}")
    if bad:
        print(f"\nInvalid files (showing first 10):")
        for seq, msg in bad[:10]:
            print(f"  a{seq:03d}.txt: {msg}")

    # Build human_grades.json in the format analyze_human_spotcheck.py expects
    grades = []
    for seq, obj in found:
        meta = sample_by_seq.get(seq, {})
        grades.append({
            "seq": seq,
            "condition": meta.get("condition", ""),
            "res_id": meta.get("res_id", ""),
            "qid": meta.get("qid", ""),
            "qtype": meta.get("qtype", ""),
            "output": obj,
            "scores": obj["scores"],
            "note": obj.get("summary", ""),
        })

    OUT_PATH.write_text(json.dumps(grades, indent=2, ensure_ascii=False))
    print(f"\nWrote {len(grades)} consolidated grades to {OUT_PATH}")

    if len(grades) == n_total:
        print(f"\n✓ COMPLETE — ready to analyze:")
        print(f"  python {Path(__file__).parent}/analyze_human_spotcheck.py --grades {OUT_PATH}")
    else:
        print(f"\n⚠ INCOMPLETE — {n_total - len(grades)} answers still needed before analysis is meaningful")
        print(f"  (You can still run the analyzer on the partial set; it will report n={len(grades)}.)")

    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
