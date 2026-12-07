"""Run the 3 LLM adjudicators (gpt-5.2, claude-sonnet-4.5, gemini-3-flash-preview)
on the 16-case pool.

Each case is labeled by each model with category A/B/C/D using an identical
prompt. Responses are forced to a single-line JSON object. Up to 3 retries on
parse failure (stricter prompt). Results are written to:

  results/gpt5_labels.json
  results/claude_labels.json
  results/gemini_labels.json
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
EXP = ROOT / "2026may16_newexp_multi_adjudicator"
DATA = EXP / "data"
RESULTS = EXP / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
LOG = EXP / "run.log"

API_KEYS = json.loads(
    Path(
        "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json"
    ).read_text()
)

GPT5_MODEL = "gpt-5.2"
CLAUDE_MODEL = "claude-sonnet-4-5-20250929"
GEMINI_MODEL = "gemini-3-flash-preview"

PROMPT_TEMPLATE = """You are evaluating whether a clinical knowledge-graph canonicalization rewrite preserves the assertion polarity of the original mention.

Classify the rewrite below into ONE category:

  A = clear assertion flip
       The original asserts the ABSENCE of a symptom (e.g., "absent X",
       "no Y", "denied Z") and the proposed rewrite is a POSITIVE-presence
       label of the same concept. Rewriting would silently invert the
       patient's clinical state.

  B = conservative block on a "loss-of-function" idiom
       The original mentions absence of a physiological function (e.g.,
       "absent sense of smell") and the canonical label is the
       loss-of-function clinical term ("loss of smell" / anosmia). In
       clinical practice these refer to the SAME positive finding. NAC
       blocks the rewrite by lexical rule, but the canonicalization
       would arguably have been correct.

  C = not an assertion-polarity issue
       The rewrite involves a synonym, hypernym, or wrong-concept
       substitution but assertion polarity is preserved on both sides.

  D = unclear
       Insufficient context to decide.

ORIGINAL mention: {text_original}
PROPOSED canonical: {text_canonical}
ENTITY TYPE: {entity_type}
COSINE SIMILARITY: {cosine}

Return strictly a single-line JSON object:
  {{"label": "A|B|C|D", "reasoning": "<one short sentence>"}}"""

STRICTER_SUFFIX = (
    "\n\nIMPORTANT: respond with ONLY the single-line JSON object — no markdown,"
    " no code fences, no extra prose. Example: "
    '{"label": "A", "reasoning": "absent X rewritten to X is an assertion flip."}'
)


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


JSON_OBJ_RE = re.compile(r"\{[^{}]*\"label\"\s*:\s*\"[ABCD]\"[^{}]*\}", re.S)


def parse_response(raw: str) -> tuple[str | None, str | None]:
    """Return (label, reasoning) or (None, None) if unparseable."""
    if raw is None:
        return None, None
    s = raw.strip()
    # Strip markdown code fences if present.
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    # Try strict json parse first.
    try:
        obj = json.loads(s)
        label = obj.get("label", "").strip().upper()
        if label in {"A", "B", "C", "D"}:
            return label, str(obj.get("reasoning", "")).strip()
    except Exception:
        pass
    # Fallback: regex search.
    m = JSON_OBJ_RE.search(s)
    if m:
        try:
            obj = json.loads(m.group(0))
            label = obj.get("label", "").strip().upper()
            if label in {"A", "B", "C", "D"}:
                return label, str(obj.get("reasoning", "")).strip()
        except Exception:
            pass
    return None, None


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def call_gpt5(prompt: str) -> tuple[str, dict]:
    import openai

    client = openai.OpenAI(api_key=API_KEYS["openai"])
    t0 = time.time()
    # gpt-5.x reasoning models route via the Responses API and don't accept
    # temperature; use minimal reasoning effort to keep cost low.
    resp = client.responses.create(
        model=GPT5_MODEL,
        input=prompt,
        max_output_tokens=2000,
        reasoning={"effort": "low"},
    )
    latency = int((time.time() - t0) * 1000)
    text = (resp.output_text or "").strip()
    meta = {"latency_ms": latency, "model": GPT5_MODEL}
    return text, meta


def call_claude(prompt: str) -> tuple[str, dict]:
    import anthropic

    client = anthropic.Anthropic(api_key=API_KEYS["anthropic"])
    t0 = time.time()
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=200,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    latency = int((time.time() - t0) * 1000)
    text = "".join(b.text for b in resp.content if hasattr(b, "text")).strip()
    meta = {"latency_ms": latency, "model": CLAUDE_MODEL}
    return text, meta


def call_gemini(prompt: str) -> tuple[str, dict]:
    import google.generativeai as g

    g.configure(api_key=API_KEYS["gemini"])
    model = g.GenerativeModel(GEMINI_MODEL)
    t0 = time.time()
    resp = model.generate_content(
        prompt,
        generation_config={"temperature": 0.0, "max_output_tokens": 2000},
    )
    latency = int((time.time() - t0) * 1000)
    # Some preview models hide text behind candidates; fall back gracefully.
    try:
        text = (resp.text or "").strip()
    except Exception:
        text = ""
        for cand in getattr(resp, "candidates", []) or []:
            for part in getattr(getattr(cand, "content", None), "parts", []) or []:
                text += getattr(part, "text", "")
        text = text.strip()
    meta = {"latency_ms": latency, "model": GEMINI_MODEL}
    return text, meta


BACKENDS = {
    "gpt5": call_gpt5,
    "claude": call_claude,
    "gemini": call_gemini,
}


def adjudicate_one(case: dict, backend: str, max_retries: int = 3) -> dict:
    base_prompt = PROMPT_TEMPLATE.format(
        text_original=case["text_original"],
        text_canonical=case["text_canonical"],
        entity_type=case["entity_type"],
        cosine=case["cosine"],
    )
    fn = BACKENDS[backend]
    last_raw = ""
    last_meta: dict = {}
    label: str | None = None
    reasoning: str | None = None
    err = None
    for attempt in range(1, max_retries + 1):
        prompt = base_prompt if attempt == 1 else base_prompt + STRICTER_SUFFIX
        try:
            raw, meta = fn(prompt)
            last_raw = raw
            last_meta = meta
            label, reasoning = parse_response(raw)
            if label is not None:
                break
        except Exception as e:
            err = repr(e)
            log(f"  [{backend}] {case['case_id']} attempt {attempt} EXC: {err}")
            time.sleep(2 * attempt)
            continue
        log(
            f"  [{backend}] {case['case_id']} attempt {attempt} parse-fail. "
            f"raw={last_raw[:200]!r}"
        )
    return {
        "case_id": case["case_id"],
        "label": label,
        "reasoning": reasoning,
        "raw_response": last_raw,
        "model_id_used": last_meta.get("model"),
        "latency_ms": last_meta.get("latency_ms"),
        "error": err if label is None else None,
    }


def run_backend(cases: list[dict], backend: str, out_path: Path) -> None:
    log(f"=== running backend {backend} on {len(cases)} cases ===")
    results = []
    for case in cases:
        rec = adjudicate_one(case, backend)
        results.append(rec)
        log(
            f"  [{backend}] {rec['case_id']} -> label={rec['label']} "
            f"({rec['latency_ms']}ms)"
        )
    out_path.write_text(json.dumps(results, indent=2))
    log(f"wrote {out_path}")


def main() -> None:
    cases_doc = json.loads((DATA / "cases.json").read_text())
    cases = cases_doc["cases"]
    run_backend(cases, "gpt5", RESULTS / "gpt5_labels.json")
    run_backend(cases, "claude", RESULTS / "claude_labels.json")
    run_backend(cases, "gemini", RESULTS / "gemini_labels.json")


if __name__ == "__main__":
    main()
