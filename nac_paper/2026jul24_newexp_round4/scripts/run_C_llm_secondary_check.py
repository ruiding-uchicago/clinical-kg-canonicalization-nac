"""Experiment C (0724 round 4) — 4-LLM secondary check on the 151 adjudicated
in-domain rewrites.

Answers the predictable reviewer question: "why not just ask an LLM whether the
two strings mean the same thing?" We pose exactly that question to 4 frontier
LLMs for all 151 adjudicated rewrites (120 hackathon + 31 ACI-Bench), and score
them as a *wrong-rewrite detector* against the existing gold (human W/P/D/H/S
and 3-LLM D/A/B). This tells us whether an LLM gate would catch the wrong
rewrites NAC cannot lexically detect — and at what false-block cost.

Same 4 judges as the paper's main ensemble:
  gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview, grok-4-1-fast-reasoning.

Gold: wrong = hackathon {W,P,D} ∪ ACI majority {A,B} (38/151); correct = rest (113).
LLM verdict DIFFERENT = "would block" = predicts wrong.

Cost-controlled: every (case, model) response cached to results/C_cache/.
Outputs: results/C_llm_secondary_check.json
"""
import json
import re
import time
from collections import Counter
from pathlib import Path

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
CACHE = R4 / "results" / "C_cache"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = R4 / "results" / "C_llm_secondary_check.json"
KEYS = json.load(open("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json"))

MODELS = ["gpt-5.2", "claude-sonnet-4-5-20250929", "gemini-3-flash-preview",
          "grok-4-1-fast-reasoning"]
SHORT = {"gpt-5.2": "gpt", "claude-sonnet-4-5-20250929": "claude",
         "gemini-3-flash-preview": "gemini", "grok-4-1-fast-reasoning": "grok"}

PROMPT = """You are auditing a clinical knowledge graph. An entity node was automatically rewritten (canonicalized) by a similarity model:

ORIGINAL:  "{orig}"
REWRITTEN: "{canon}"

Do ORIGINAL and REWRITTEN denote the SAME clinical concept — i.e. the same finding/symptom/disease/drug AND the same polarity (both present, or both absent/negated)?

A canonicalization is acceptable only if it preserves the exact clinical meaning and polarity. Answer with exactly one word on the first line: SAME or DIFFERENT."""


def load_cases():
    hk = json.load(open(ROOT / "results/spotcheck/hackathon_rewrite_audit/hackathon_audit_results.json"))["cases"]
    aci = json.load(open(ROOT / "2026may17_newexp_aci_bench_replication/results/step7_adjudication/per_rewrite.json"))
    cases = []
    for i, c in enumerate(hk):
        cases.append({"id": f"hk_{i:03d}_{c['case_idx']:03d}", "src": "hackathon",
                      "orig": c["text_original"], "canon": c["text_canonical"],
                      "gold_wrong": c["category"] in {"W", "P", "D"}, "gold_cat": c["category"]})
    for i, r in enumerate(aci):
        maj = Counter(r["votes"].values()).most_common(1)[0][0]
        # node_id is NOT unique in per_rewrite.json (distinct rewrites share ids),
        # so key on running index to avoid cache/verdict collisions.
        cases.append({"id": f"aci_{i:03d}_{r['node_id']}", "src": "aci",
                      "orig": r["text_original"], "canon": r["text_canonical"],
                      "gold_wrong": maj in {"A", "B"}, "gold_cat": maj})
    return cases


def parse_verdict(text):
    if not text:
        return None
    t = text.strip().upper()
    m = re.search(r"\b(SAME|DIFFERENT)\b", t)
    return m.group(1) if m else None


def call_model(model, prompt):
    if model == "gpt-5.2":
        import openai
        c = openai.OpenAI(api_key=KEYS["openai"])
        r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                      max_completion_tokens=2000)
        return r.choices[0].message.content
    if model.startswith("claude"):
        import anthropic
        c = anthropic.Anthropic(api_key=KEYS["anthropic"])
        r = c.messages.create(model=model, max_tokens=1000,
                              messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if hasattr(b, "text"))
    if model.startswith("gemini"):
        import google.generativeai as g
        g.configure(api_key=KEYS["gemini"])
        return g.GenerativeModel(model).generate_content(prompt).text
    if model.startswith("grok"):
        import openai
        c = openai.OpenAI(api_key=KEYS["xai"], base_url="https://api.x.ai/v1")
        r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                      max_tokens=2000)
        return r.choices[0].message.content
    raise ValueError(model)


def get_verdict(case, model):
    import hashlib
    # content-addressed: dedupe identical (orig,canon) across cases; collision-proof
    h = hashlib.md5(f"{case['orig']}|||{case['canon']}|||{model}".encode()).hexdigest()[:16]
    cf = CACHE / f"v2_{h}.json"
    if cf.exists():
        return json.loads(cf.read_text())
    prompt = PROMPT.format(orig=case["orig"], canon=case["canon"])
    for attempt in range(3):
        try:
            raw = call_model(model, prompt)
            v = parse_verdict(raw)
            if v:
                rec = {"verdict": v, "raw": (raw or "")[:300]}
                cf.write_text(json.dumps(rec))
                return rec
        except Exception as e:
            time.sleep(2 * (attempt + 1))
            last = str(e)
    rec = {"verdict": None, "raw": f"ERR: {last[:200]}"}
    cf.write_text(json.dumps(rec))
    return rec


def fleiss_kappa(matrix):
    """matrix: list of [n_SAME, n_DIFFERENT] per item (fixed n raters)."""
    import numpy as np
    m = np.array(matrix, dtype=float)
    n = m.sum(axis=1)[0]
    N = len(m)
    p_j = m.sum(axis=0) / (N * n)
    P_i = (np.square(m).sum(axis=1) - n) / (n * (n - 1))
    Pbar = P_i.mean()
    Pe = np.square(p_j).sum()
    return float((Pbar - Pe) / (1 - Pe)) if (1 - Pe) else 1.0


def metrics_for(verdicts, cases):
    """verdicts: dict case_id -> 'SAME'/'DIFFERENT'. DIFFERENT=predict wrong."""
    tp = fp = fn = tn = 0
    for c in cases:
        v = verdicts.get(c["id"])
        pred_wrong = (v == "DIFFERENT")
        if c["gold_wrong"] and pred_wrong: tp += 1
        elif c["gold_wrong"] and not pred_wrong: fn += 1
        elif (not c["gold_wrong"]) and pred_wrong: fp += 1
        else: tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {"catch_recall_on_wrong": round(rec, 4), "precision": round(prec, 4),
            "f1": round(f1, 4), "specificity_pass_correct": round(spec, 4),
            "false_block_rate": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    cases = load_cases()
    print(f"cases: {len(cases)} | gold wrong: {sum(c['gold_wrong'] for c in cases)}")

    # collect verdicts
    per_model = {SHORT[m]: {} for m in MODELS}
    t0 = time.time()
    for i, c in enumerate(cases):
        for m in MODELS:
            rec = get_verdict(c, m)
            per_model[SHORT[m]][c["id"]] = rec["verdict"]
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{len(cases)} cases ({time.time()-t0:.0f}s)")

    # per-model metrics
    model_metrics = {sm: metrics_for(v, cases) for sm, v in per_model.items()}

    # majority-vote ensemble (>=2 of 4 say DIFFERENT -> block); also unanimous & any
    def ensemble(rule):
        out = {}
        for c in cases:
            votes = [per_model[SHORT[m]].get(c["id"]) for m in MODELS]
            n_diff = sum(1 for v in votes if v == "DIFFERENT")
            n_valid = sum(1 for v in votes if v in ("SAME", "DIFFERENT"))
            if rule == "majority":
                out[c["id"]] = "DIFFERENT" if n_diff * 2 > n_valid else "SAME"
            elif rule == "any":
                out[c["id"]] = "DIFFERENT" if n_diff >= 1 else "SAME"
            elif rule == "unanimous":
                out[c["id"]] = "DIFFERENT" if n_diff == n_valid and n_valid > 0 else "SAME"
        return out

    ens_metrics = {r: metrics_for(ensemble(r), cases) for r in ("any", "majority", "unanimous")}

    # Fleiss kappa across 4 LLMs
    mat = []
    for c in cases:
        votes = [per_model[SHORT[m]].get(c["id"]) for m in MODELS]
        ns = sum(1 for v in votes if v == "SAME")
        nd = sum(1 for v in votes if v == "DIFFERENT")
        if ns + nd == 4:
            mat.append([ns, nd])
    kappa = fleiss_kappa(mat) if mat else None

    # breakdown: catch-rate on wrong by gold subcategory
    subcat = {}
    for cat in ("W", "P", "D", "A", "B"):
        sub = [c for c in cases if c["gold_cat"] == cat and c["gold_wrong"]]
        if not sub:
            continue
        maj = ensemble("majority")
        caught = sum(1 for c in sub if maj[c["id"]] == "DIFFERENT")
        subcat[cat] = {"n": len(sub), "caught_by_majority": caught}

    result = {
        "experiment": "C_4llm_secondary_check",
        "models": MODELS,
        "n_cases": len(cases),
        "n_gold_wrong": sum(c["gold_wrong"] for c in cases),
        "n_gold_correct": sum(not c["gold_wrong"] for c in cases),
        "per_model": model_metrics,
        "ensemble": ens_metrics,
        "fleiss_kappa_4llm": round(kappa, 4) if kappa is not None else None,
        "n_complete_4vote": len(mat),
        "catch_rate_on_wrong_by_subcategory_majority": subcat,
        "n_api_errors": sum(1 for sm in per_model for cid in per_model[sm] if per_model[sm][cid] is None),
    }
    OUT.write_text(json.dumps(result, indent=2))

    print("\n=== 4-LLM secondary check as wrong-rewrite detector ===")
    print(f"{'model':10s} {'recall':>7s} {'prec':>6s} {'F1':>6s} {'spec':>6s} {'FBR':>6s}")
    for sm, m in model_metrics.items():
        print(f"{sm:10s} {m['catch_recall_on_wrong']:7.3f} {m['precision']:6.3f} {m['f1']:6.3f} "
              f"{m['specificity_pass_correct']:6.3f} {m['false_block_rate']:6.3f}")
    for r, m in ens_metrics.items():
        print(f"ens/{r:6s} {m['catch_recall_on_wrong']:7.3f} {m['precision']:6.3f} {m['f1']:6.3f} "
              f"{m['specificity_pass_correct']:6.3f} {m['false_block_rate']:6.3f}")
    print(f"\nFleiss κ (4 LLMs): {kappa}")
    print(f"catch by subcat (majority): {subcat}")
    print(f"API errors: {result['n_api_errors']}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
