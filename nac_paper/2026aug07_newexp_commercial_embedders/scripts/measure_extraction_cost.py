"""Measure the real billed token cost of the KG-extraction arms.

The extraction run (run_commercial_kg_extraction.py) did not capture usage, and
usage cannot be reconstructed from the cached outputs: reasoning models
(gpt-5.2, grok-4-1-fast-reasoning) bill hidden reasoning tokens that never appear
in the returned text, so counting the cached JSON would understate their cost —
in the worst case badly.

So we re-run ONE transcript per model with usage capture, then extrapolate to the
20-transcript run. Input is near-identical across transcripts (fixed prompt +
one transcript), so per-call input tokens are stable; output varies more, hence
the extrapolation is reported as an estimate with the measured per-call figure
shown alongside.

TOKENS are the durable measurement here. Prices move, so they live in one table
below with the date they were taken; update PRICES and re-run to re-price without
spending anything (usage is cached).

Output: results/extraction_cost.json
"""
import json
import time
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/2026aug07_newexp_commercial_embedders")
CACHE = OUT / "results" / "cost_cache"
CACHE.mkdir(parents=True, exist_ok=True)
HACK = Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_public")
KEYS = json.loads(Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json").read_text())

N_TRANSCRIPTS = 20          # the size of the actual run being priced

# USD per 1M tokens, list price, taken 2026-08-08. Open-weight models are priced
# at what we actually paid to rent them through OpenRouter — self-hosting them on
# the 4x A5500 already in the lab is a fixed cost, not a per-token one.
PRICES = {
    "gpt-5.2":           {"in": 1.25,  "out": 10.00, "tier": "commercial"},
    "claude-sonnet-4-5": {"in": 3.00,  "out": 15.00, "tier": "commercial"},
    "gemini-3-flash":    {"in": 0.30,  "out": 2.50,  "tier": "commercial"},
    "grok-4-1":          {"in": 0.20,  "out": 0.50,  "tier": "commercial"},
    "glm-4.7-flash":     {"in": 0.00,  "out": 0.00,  "tier": "open-weight"},
    "qwen3-14b":         {"in": 0.06,  "out": 0.24,  "tier": "open-weight"},
}

MODELS = {
    "gpt-5.2":           ("openai", "gpt-5.2"),
    "claude-sonnet-4-5": ("anthropic", "claude-sonnet-4-5-20250929"),
    "gemini-3-flash":    ("google", "gemini-3-flash-preview"),
    "grok-4-1":          ("xai", "grok-4-1-fast-reasoning"),
    "glm-4.7-flash":     ("openrouter", "z-ai/glm-4.7-flash"),
    "qwen3-14b":         ("openrouter", "qwen/qwen3-14b"),
}

PROMPT = json.loads(Path(OUT / "results/_prompt_snapshot.json").read_text())["prompt"] \
    if (OUT / "results/_prompt_snapshot.json").exists() else None


def call_with_usage(provider, model, prompt):
    """Return (text, {input, output, reasoning}). reasoning is None when the
    provider does not break it out."""
    if provider == "openai":
        import openai
        c = openai.OpenAI(api_key=KEYS["openai"])
        r = c.chat.completions.create(model=model, max_completion_tokens=16000,
                                      messages=[{"role": "user", "content": prompt}])
        u = r.usage
        det = getattr(u, "completion_tokens_details", None)
        return r.choices[0].message.content or "", {
            "input": u.prompt_tokens, "output": u.completion_tokens,
            "reasoning": getattr(det, "reasoning_tokens", None) if det else None}
    if provider == "anthropic":
        import anthropic
        c = anthropic.Anthropic(api_key=KEYS["anthropic"])
        r = c.messages.create(model=model, max_tokens=8000,
                              messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if hasattr(b, "text")), {
            "input": r.usage.input_tokens, "output": r.usage.output_tokens,
            "reasoning": None}
    if provider == "google":
        import google.generativeai as g
        g.configure(api_key=KEYS["gemini"])
        r = g.GenerativeModel(model).generate_content(prompt)
        m = r.usage_metadata
        return r.text, {"input": m.prompt_token_count,
                        "output": m.candidates_token_count,
                        "reasoning": getattr(m, "thoughts_token_count", None)}
    base = "https://api.x.ai/v1" if provider == "xai" else "https://openrouter.ai/api/v1"
    key = KEYS["xai"] if provider == "xai" else KEYS["openrouter"]
    import openai
    c = openai.OpenAI(api_key=key, base_url=base)
    r = c.chat.completions.create(model=model, max_tokens=16000,
                                  messages=[{"role": "user", "content": prompt}])
    u = r.usage
    det = getattr(u, "completion_tokens_details", None)
    return r.choices[0].message.content or "", {
        "input": u.prompt_tokens, "output": u.completion_tokens,
        "reasoning": getattr(det, "reasoning_tokens", None) if det else None}


def main():
    # rebuild the exact prompt used by the extraction run
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "kgx", OUT / "scripts/run_commercial_kg_extraction.py")
    kgx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kgx)

    d = sorted((HACK / "data/transcripts").iterdir())[0]
    transcript = (d / f"{d.name}.txt").read_text(encoding="utf-8", errors="ignore")
    prompt = kgx.EXTRACTION_PROMPT.format(transcript=transcript)
    print(f"probe transcript: {d.name}  ({len(prompt)} chars of prompt)\n")

    rows = {}
    for label, (provider, model) in MODELS.items():
        cf = CACHE / f"{label}.json"
        if cf.exists():
            usage = json.loads(cf.read_text())
            print(f"[{label}] cached")
        else:
            print(f"[{label}] probing …", flush=True)
            usage = None
            for attempt in range(3):
                try:
                    _txt, usage = call_with_usage(provider, model, prompt)
                    break
                except Exception as e:
                    print(f"   retry {attempt+1}: {str(e)[:80]}")
                    time.sleep(3 * (attempt + 1))
            if usage is None:
                print(f"   FAILED — skipping {label}")
                continue
            cf.write_text(json.dumps(usage))

        p = PRICES[label]
        # reasoning tokens are billed as output; providers that report them
        # separately already include them in `output` for OpenAI/xAI, but Gemini
        # reports thoughts separately, so add it there.
        out_tok = usage["output"]
        if provider == "google" and usage.get("reasoning"):
            out_tok += usage["reasoning"]
        per_call = usage["input"] / 1e6 * p["in"] + out_tok / 1e6 * p["out"]
        rows[label] = {
            "tier": p["tier"],
            "input_tokens_per_call": usage["input"],
            "output_tokens_per_call": out_tok,
            "reasoning_tokens_per_call": usage.get("reasoning"),
            "usd_per_call": round(per_call, 5),
            "usd_per_20_transcripts": round(per_call * N_TRANSCRIPTS, 4),
            "price_in_per_mtok": p["in"], "price_out_per_mtok": p["out"],
        }
        r = rows[label]
        print(f"   in {usage['input']:>6} · out {out_tok:>6}"
              f"{' (reasoning ' + str(usage['reasoning']) + ')' if usage.get('reasoning') else '':>22}"
              f"  ${per_call:.5f}/call  →  ${r['usd_per_20_transcripts']:.3f} for the run")

    comm = [v["usd_per_20_transcripts"] for v in rows.values() if v["tier"] == "commercial"]
    openw = [v["usd_per_20_transcripts"] for v in rows.values() if v["tier"] == "open-weight"]
    payload = {
        "measured": "one probe call per model with real billed usage; extrapolated x20",
        "n_transcripts": N_TRANSCRIPTS,
        "price_table_date": "2026-08-08 list prices, USD per 1M tokens",
        "note": ("Open-weight models are priced at rented (OpenRouter) rates. "
                 "Self-hosting them is a fixed hardware cost, not per-token, so the "
                 "true open-weight marginal cost in this lab is ~$0."),
        "per_model": rows,
        "commercial_range_usd": [min(comm), max(comm)] if comm else None,
        "open_weight_range_usd": [min(openw), max(openw)] if openw else None,
    }
    (OUT / "results" / "extraction_cost.json").write_text(json.dumps(payload, indent=2))

    print(f"\n{'model':20s} {'tier':12s} {'in':>7s} {'out':>7s} {'$/run(20)':>11s}")
    for k, v in sorted(rows.items(), key=lambda kv: -kv[1]["usd_per_20_transcripts"]):
        print(f"{k:20s} {v['tier']:12s} {v['input_tokens_per_call']:7d} "
              f"{v['output_tokens_per_call']:7d} {v['usd_per_20_transcripts']:11.4f}")
    if comm and openw:
        print(f"\ncommercial  ${min(comm):.4f} – ${max(comm):.4f}")
        print(f"open-weight ${min(openw):.4f} – ${max(openw):.4f}")
    print(f"\nSaved {OUT / 'results' / 'extraction_cost.json'}")


if __name__ == "__main__":
    main()
