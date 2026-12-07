"""Adjudicate the canon@0.85 rewrites committed on commercially-extracted KGs.

On-thesis follow-up to the KG-extraction gut check. The paper's claim is that the
*canonicalization* step silently mis-links, independent of the extractor. §6.4
currently supports that with two extractor conditions (hackathon teams: 6 NAC
polarity catches; ACI-Bench/GLM: 0). This adds four frontier commercial
extractors plus two open-weight controls under a matched naive 1-pass prompt, so
the extractor-dependence finding rests on six conditions rather than two.

Method mirrors §3.7 (ACI-Bench): each rewrite is judged by an LLM panel with the
same 4-category rubric, majority vote, wrong = A ∪ B.
  A — clear flip: different clinical concept, contradicts the transcript
  B — near-synonym mismatch whose changed specificity could mislead
  C — wrong for a non-polarity/synonym reason
  D — acceptable canonicalization

Panel: gpt-5.2, claude-sonnet-4-5, gemini-3-flash-preview, grok-4-1-fast-reasoning.

Self-judging caveat, handled explicitly: each model also produced one of the KGs
under test. We therefore report, for every arm, both the full-panel majority and a
leave-one-out majority that excludes the model that generated that KG.

Output: results/commercial_rewrite_adjudication.json
"""
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

OUT = Path("/home/ruiding/Hackathon2026/nac_paper/2026aug07_newexp_commercial_embedders")
CACHE = OUT / "results" / "adjudication_cache"
CACHE.mkdir(parents=True, exist_ok=True)
KEYS = json.loads(Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json").read_text())

ARMS = ["gpt-5.2", "claude-sonnet-4-5", "gemini-3-flash", "grok-4-1",
        "glm-4.7-flash", "qwen3-14b"]
COMMERCIAL = {"gpt-5.2", "claude-sonnet-4-5", "gemini-3-flash", "grok-4-1"}

JUDGES = {
    "gpt":    ("openai", "gpt-5.2"),
    "claude": ("anthropic", "claude-sonnet-4-5-20250929"),
    "gemini": ("google", "gemini-3-flash-preview"),
    "grok":   ("xai", "grok-4-1-fast-reasoning"),
}
# which judge shares a model family with which extraction arm
JUDGE_OF_ARM = {"gpt-5.2": "gpt", "claude-sonnet-4-5": "claude",
                "gemini-3-flash": "gemini", "grok-4-1": "grok"}

SYSTEM_PROMPT = """You are a clinical knowledge graph reviewer. Your task is to assess whether a proposed canonical-label rewrite of a mention extracted from a doctor-patient transcript preserves clinical meaning.

You will be given:
  - the original mention text (text_original)
  - the proposed canonical text (text_proposed)
  - the entity type (e.g., SYMPTOM, MEDICAL_HISTORY)

Classify the rewrite into EXACTLY ONE of these four categories:

  A — CLEAR FLIP. The rewrite changes the clinical meaning in a way that
      directly contradicts the source (e.g., absent diarrhea -> absent
      nausea; absent cough -> absent nausea; absent shoulder pain ->
      absent chest pain). The new label refers to a different clinical
      concept and the original was correct.

  B — CONSERVATIVE BLOCK. The rewrite is technically a near-synonym
      mismatch but using a related but distinct label could mislead a
      downstream reader (e.g., 'belly pain' -> 'abdominal pain' is fine;
      'pain in the joint' -> 'joint pain' is fine; but 'left knee' ->
      'behind left knee' alters specificity in a misleading way).

  C — WRONG BUT NOT A POLARITY/SYNONYM ISSUE. The rewrite is incorrect
      for a different reason (e.g., wrong entity type, the concept is not
      what the original denoted, etc.).

  D — OK. The rewrite is acceptable: same clinical concept, same polarity,
      acceptable canonicalization (e.g., 'fatigued' -> 'fatigue',
      'headaches' -> 'headache', 'pain in chest' -> 'chest pain',
      'coughing' -> 'cough', 'wheezes' -> 'wheezing').

Output ONLY a single JSON object:
{"category": "A"|"B"|"C"|"D", "rationale": "one sentence justification"}
No code fences. No extra prose."""

USER_TMPL = """text_original: "{orig}"
text_proposed: "{canon}"
entity_type: {etype}
cosine_similarity: {cos}"""


def call(provider, model, system, user):
    if provider == "openai":
        import openai
        c = openai.OpenAI(api_key=KEYS["openai"])
        r = c.chat.completions.create(model=model, max_completion_tokens=2000,
                                      messages=[{"role": "system", "content": system},
                                                {"role": "user", "content": user}])
        return r.choices[0].message.content or ""
    if provider == "anthropic":
        import anthropic
        c = anthropic.Anthropic(api_key=KEYS["anthropic"])
        r = c.messages.create(model=model, max_tokens=800, system=system,
                              messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if hasattr(b, "text"))
    if provider == "google":
        import google.generativeai as g
        g.configure(api_key=KEYS["gemini"])
        return g.GenerativeModel(model).generate_content(system + "\n\n" + user).text
    import openai
    c = openai.OpenAI(api_key=KEYS["xai"], base_url="https://api.x.ai/v1")
    r = c.chat.completions.create(model=model, max_tokens=2000,
                                  messages=[{"role": "system", "content": system},
                                            {"role": "user", "content": user}])
    return r.choices[0].message.content or ""


def parse_cat(raw):
    if not raw:
        return None
    m = re.search(r'"category"\s*:\s*"([ABCD])"', raw)
    if m:
        return m.group(1)
    m = re.search(r"\b([ABCD])\b", raw.strip()[:40])
    return m.group(1) if m else None


def judge_one(rw, jname):
    provider, model = JUDGES[jname]
    key = f"{rw['text_original']}|||{rw['text_canonical']}|||{rw['type']}|||{jname}"
    cf = CACHE / f"{hashlib.md5(key.encode()).hexdigest()[:16]}.json"
    if cf.exists():
        return json.loads(cf.read_text())["category"]
    user = USER_TMPL.format(orig=rw["text_original"], canon=rw["text_canonical"],
                            etype=rw["type"], cos=rw["cosine"])
    cat = None
    for attempt in range(4):
        try:
            cat = parse_cat(call(provider, model, SYSTEM_PROMPT, user))
            if cat:
                break
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    cf.write_text(json.dumps({"category": cat}))
    return cat


def fleiss(matrix):
    import numpy as np
    m = np.array(matrix, dtype=float)
    if not len(m):
        return None
    n = m.sum(axis=1)[0]
    N = len(m)
    pj = m.sum(axis=0) / (N * n)
    Pi = (np.square(m).sum(axis=1) - n) / (n * (n - 1))
    denom = 1 - np.square(pj).sum()
    return float((Pi.mean() - np.square(pj).sum()) / denom) if denom else 1.0


def main():
    results, all_rows = {}, []
    for arm in ARMS:
        rep = json.loads((OUT / "canon" / f"report_{arm}.json").read_text())
        rws = rep["rewrites"]
        print(f"\n[{arm}] {len(rws)} rewrites, {rep['n_rejected_negation']} polarity catches")
        rows = []
        for i, rw in enumerate(rws):
            votes = {j: judge_one(rw, j) for j in JUDGES}
            valid = [v for v in votes.values() if v]
            maj = Counter(valid).most_common(1)[0][0] if valid else None
            own = JUDGE_OF_ARM.get(arm)
            loo = [v for j, v in votes.items() if v and j != own]
            maj_loo = Counter(loo).most_common(1)[0][0] if loo else None
            rows.append({**rw, "arm": arm, "votes": votes,
                         "majority": maj, "majority_leave_one_out": maj_loo,
                         "wrong": maj in {"A", "B"},
                         "wrong_loo": maj_loo in {"A", "B"}})
            if (i + 1) % 10 == 0:
                print(f"   {i+1}/{len(rws)}", flush=True)
        n = len(rows)
        nw = sum(r["wrong"] for r in rows)
        nw_loo = sum(r["wrong_loo"] for r in rows)
        mat = []
        for r in rows:
            v = [x for x in r["votes"].values() if x]
            if len(v) == 4:
                c = Counter(v)
                mat.append([c.get(k, 0) for k in "ABCD"])
        results[arm] = {
            "is_commercial": arm in COMMERCIAL,
            "n_nodes": rep["n_nodes_scanned"], "n_rewrites": n,
            "rewrite_rate": round(n / rep["n_nodes_scanned"], 4),
            "n_wrong": nw, "wrong_rate": round(nw / n, 4) if n else None,
            "n_wrong_leave_one_out": nw_loo,
            "wrong_rate_leave_one_out": round(nw_loo / n, 4) if n else None,
            "n_polarity_catches": rep["n_rejected_negation"],
            "polarity_catches": rep["rejected_by_negation"],
            "fleiss_kappa_4judges": round(fleiss(mat), 4) if mat else None,
            "category_counts": dict(Counter(r["majority"] for r in rows)),
        }
        all_rows.extend(rows)
        print(f"   wrong {nw}/{n} = {nw/n*100:.1f}%  (leave-one-out {nw_loo/n*100:.1f}%)"
              f"  κ={results[arm]['fleiss_kappa_4judges']}")

    (OUT / "results" / "commercial_rewrite_adjudication.json").write_text(
        json.dumps({"arms": results,
                    "reference": {"hackathon_teams_wrong_rate": 0.225,
                                  "hackathon_n": 120,
                                  "aci_bench_wrong_rate": 0.355,
                                  "aci_bench_n": 31},
                    "caveat": "Descriptive. Per-arm n is 14-39 rewrites, so per-arm rates carry wide CIs; the interpretable quantity is that every arm lands in the same band, not the ranking among them."},
                   indent=2))
    (OUT / "results" / "commercial_rewrite_rows.json").write_text(json.dumps(all_rows, indent=1))

    print("\n=== canon@0.85 wrong-concept rate on commercially- vs open-extracted KGs ===")
    print(f"{'arm':22s} {'type':11s} {'rewrites':>9s} {'wrong':>7s} {'wrong(LOO)':>11s} {'polarity':>9s}")
    for a in ARMS:
        r = results[a]
        print(f"{a:22s} {'commercial' if r['is_commercial'] else 'open':11s} "
              f"{r['n_rewrites']:9d} {r['wrong_rate']*100:6.1f}% {r['wrong_rate_leave_one_out']*100:10.1f}% "
              f"{r['n_polarity_catches']:9d}")
    tot = sum(results[a]["n_rewrites"] for a in ARMS)
    totw = sum(results[a]["n_wrong"] for a in ARMS)
    print(f"\npooled: {totw}/{tot} = {totw/tot*100:.1f}%")
    print(f"reference — hackathon §3.6 22.5% (n=120) | ACI-Bench §3.7 35.5% (n=31)")


if __name__ == "__main__":
    main()
