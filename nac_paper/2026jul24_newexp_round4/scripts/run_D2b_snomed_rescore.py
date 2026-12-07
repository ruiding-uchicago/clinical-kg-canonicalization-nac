"""Experiment D2b (0724 round 4, REPLACES D2's headline) — defensible rescoring
of SNOMED CT canonicalization on BC5CDR.

Why this exists. D2's original criterion scored a retrieval correct only if the
retrieved SNOMED concept's CUI co-lists the exact gold MeSH descriptor. An
independent review showed that number (47.0% wrong @0.85) is dominated by
bridge lossiness, not by concept-selection error:
  * 89.1% of SNOMED CUIs carry NO MeSH atom at all -> unscoreable, counted wrong
  * a uniform random sample of the "wrong" cases is ~2/3 orthographic or
    morphological variants of the SAME concept:
        ischemic stroke -> Ischaemic stroke        (scored WRONG)
        kidney lesions  -> Kidney lesion           (scored WRONG)
        artesunate      -> Product containing artesunate (scored WRONG)
So 47% measured "cross-namespace identifier disagreement," while the manuscript
described it as concept-selection failure. This script replaces it with layered,
explicitly-labelled criteria and an LLM-adjudicated estimate of the true rate.

Criteria, from strictest to most semantic:
  C1 exact-bridge   — gold MeSH UI in retrieved CUI's MeSH atom set (= original D2)
  C2 scoreable-only — C1, restricted to retrievals whose CUI HAS >=1 MeSH atom
                      (removes the unscoreable-by-construction mass)
  C3 +normalized-string — C2, plus: correct if the retrieved surface form
                      normalizes to any surface form of the gold MeSH concept
                      (handles ise/ize, ae/e, plurals, "(finding)" tags,
                      "Product containing X", hyphens, word order)
  C4 LLM-adjudicated — a 4-LLM panel judges a random sample of everything still
                      counted wrong under C3: "same clinical concept, yes/no?"
                      Gives a calibrated genuine-error rate with a Wilson CI.

Outputs: results/D2b_snomed_rescore.json
"""
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
PARQUET = ROOT / "data_external_0724"
EMB = R4 / "data" / "embeddings"
OUT = R4 / "results" / "D2b_snomed_rescore.json"
CACHE = R4 / "results" / "D2b_llm_cache"
CACHE.mkdir(parents=True, exist_ok=True)
KEYS = json.load(open("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json"))

THRESHOLDS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
SAMPLE_N = 200          # LLM-adjudicated sample of C3-wrong cases at tau=0.85
MODELS = ["gpt-5.2", "claude-sonnet-4-5-20250929", "gemini-3-flash-preview",
          "grok-4-1-fast-reasoning"]
SHORT = {m: s for m, s in zip(MODELS, ["gpt", "claude", "gemini", "grok"])}
DISEASE_TAGS = {"disorder", "finding", "morphologic abnormality"}
CHEM_TAGS = {"substance", "medicinal product", "product", "clinical drug",
             "medicinal product form"}
FSN_TAG = re.compile(r"\s*\(([^)]+)\)\s*$")

BRIT = [("aemia", "emia"), ("aemic", "emic"), ("oedema", "edema"),
        ("haem", "hem"), ("oesoph", "esoph"), ("ischaem", "ischem"),
        ("anaem", "anem"), ("diarrhoea", "diarrhea"), ("tumour", "tumor"),
        ("oestro", "estro"), ("paediat", "pediat"), ("leucocyt", "leukocyt"),
        ("caesar", "cesar"), ("coeliac", "celiac"), ("gynaec", "gynec")]
NOISE = re.compile(r"\b(product containing|products containing|containing product|"
                   r"substance|finding|disorder|procedure|structure|entity|"
                   r"qualifier value|navigational concept|only|precisely)\b")


def normalize(s):
    """Aggressive clinical string normalization for concept-identity comparison."""
    s = s.lower()
    s = FSN_TAG.sub("", s)
    s = re.sub(r"\(.*?\)", " ", s)
    for a, b in BRIT:
        s = s.replace(a, b)
    s = s.replace("-", " ").replace("/", " ").replace(",", " ")
    s = NOISE.sub(" ", s)
    toks = [t for t in re.sub(r"[^a-z0-9\s]", " ", s).split()
            if t not in {"the", "of", "a", "an", "and", "or", "with", "nos"}]
    out = []
    for t in toks:                      # crude singularization
        if t.endswith("ies") and len(t) > 4: t = t[:-3] + "y"
        elif t.endswith("ses") and len(t) > 4: t = t[:-2]
        elif t.endswith("s") and not t.endswith("ss") and len(t) > 3: t = t[:-1]
        out.append(t)
    return " ".join(sorted(out))        # order-insensitive


def load_test_mentions():
    seen, out = set(), []
    for line in (ROOT / "data" / "bc5cdr_test.txt").read_text().splitlines():
        if not line.strip() or "|t|" in line or "|a|" in line:
            continue
        p = line.split("\t")
        if len(p) < 6 or p[1] == "CID":
            continue
        mention, etype, mesh = p[3].strip(), p[4].strip(), p[5].split("|")[0].strip()
        if not mesh or mesh == "-1":
            continue
        k = (mention.lower(), etype, mesh)
        if k in seen:
            continue
        seen.add(k)
        out.append({"mention": mention, "type": etype, "mesh_id": mesh})
    return out


def build():
    cui2mesh, cui2tag, atoms = defaultdict(set), {}, defaultdict(set)
    mesh2strings = defaultdict(set)     # gold MeSH UI -> all its UMLS surface forms
    for i in range(6):
        df = pd.read_parquet(PARQUET / f"train-0000{i}-of-00006.parquet",
                             columns=["CUI", "LAT", "SAB", "TTY", "CODE", "STR", "SUPPRESS"])
        msh = df[df.SAB == "MSH"]
        for cui, code, s in zip(msh.CUI.values, msh.CODE.values, msh.STR.values):
            if isinstance(code, str) and code:
                cui2mesh[cui].add(code)
                if isinstance(s, str):
                    mesh2strings[code].add(s)
        sn = df[(df.SAB == "SNOMEDCT_US") & (df.LAT == "ENG")]
        sn = sn[sn.SUPPRESS != "Y"]
        for cui, tty, s in zip(sn.CUI.values, sn.TTY.values, sn.STR.values):
            if not isinstance(s, str) or not s:
                continue
            if tty in ("FN", "MTH_FN"):
                m = FSN_TAG.search(s)
                if m and cui not in cui2tag:
                    cui2tag[cui] = m.group(1).lower()
                s = FSN_TAG.sub("", s)
            atoms[cui].add(s)
    return cui2mesh, cui2tag, atoms, mesh2strings


def call_llm(model, prompt):
    if model.startswith("gpt"):
        import openai
        c = openai.OpenAI(api_key=KEYS["openai"])
        return c.chat.completions.create(model=model, max_completion_tokens=1500,
                                         messages=[{"role": "user", "content": prompt}]).choices[0].message.content
    if model.startswith("claude"):
        import anthropic
        c = anthropic.Anthropic(api_key=KEYS["anthropic"])
        r = c.messages.create(model=model, max_tokens=800,
                              messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if hasattr(b, "text"))
    if model.startswith("gemini"):
        import google.generativeai as g
        g.configure(api_key=KEYS["gemini"])
        return g.GenerativeModel(model).generate_content(prompt).text
    import openai
    c = openai.OpenAI(api_key=KEYS["xai"], base_url="https://api.x.ai/v1")
    return c.chat.completions.create(model=model, max_tokens=1500,
                                     messages=[{"role": "user", "content": prompt}]).choices[0].message.content


PROMPT = """In a biomedical knowledge base, an entity mention from a PubMed abstract was automatically linked to a concept from SNOMED CT.

MENTION (from the abstract): "{mention}"
LINKED CONCEPT (SNOMED CT):  "{retrieved}"
The gold-standard annotation for this mention is the MeSH concept: "{gold}"

Question: does the LINKED CONCEPT denote the SAME clinical/biomedical concept as the gold MeSH concept? Treat pure spelling, plural, word-order, and substance-vs-product-formulation variants of the same thing as the SAME concept. Treat a different disease, different anatomical site, different chemical, or a substantially broader/narrower concept as DIFFERENT.

Answer with exactly one word on the first line: SAME or DIFFERENT."""


def adjudicate(cases):
    import hashlib
    votes = []
    for i, c in enumerate(cases):
        v = {}
        for m in MODELS:
            h = hashlib.md5(f"{c['mention']}|{c['best_label']}|{c['gold_str']}|{m}".encode()).hexdigest()[:16]
            cf = CACHE / f"{h}.json"
            if cf.exists():
                v[SHORT[m]] = json.loads(cf.read_text())["verdict"]
                continue
            verdict = None
            for attempt in range(3):
                try:
                    raw = call_llm(m, PROMPT.format(mention=c["mention"],
                                                    retrieved=c["best_label"],
                                                    gold=c["gold_str"]))
                    mm = re.search(r"\b(SAME|DIFFERENT)\b", (raw or "").upper())
                    if mm:
                        verdict = mm.group(1)
                        break
                except Exception:
                    time.sleep(2 * (attempt + 1))
            cf.write_text(json.dumps({"verdict": verdict}))
            v[SHORT[m]] = verdict
        votes.append(v)
        if (i + 1) % 25 == 0:
            print(f"    adjudicated {i+1}/{len(cases)}")
    return votes


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    import math
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def main():
    t0 = time.time()
    mentions = load_test_mentions()
    print(f"BC5CDR test mentions: {len(mentions)}")
    cui2mesh, cui2tag, atoms, mesh2strings = build()

    kb = {"Disease": [], "Chemical": []}
    for cui in sorted(atoms):
        tag = cui2tag.get(cui)
        tp = "Disease" if tag in DISEASE_TAGS else ("Chemical" if tag in CHEM_TAGS else None)
        if tp is None:
            continue
        for form in sorted(atoms[cui]):
            kb[tp].append({"label": form, "cui": cui})
    print(f"KB: Disease {len(kb['Disease']):,} / Chemical {len(kb['Chemical']):,}")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-m3", device="cuda")
    kb_embs = {}
    for tp in ("Disease", "Chemical"):
        labels = [e["label"] for e in kb[tp]]
        print(f"  embedding {tp} ({len(labels):,}) …")
        kb_embs[tp] = model.encode(labels, batch_size=256, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    q = model.encode([m["mention"] for m in mentions], batch_size=256, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    # precompute normalized gold surface sets
    gold_norm = {ui: {normalize(s) for s in strs} for ui, strs in mesh2strings.items()}

    rows = []
    for m, e in zip(mentions, q):
        K = kb_embs[m["type"]]
        sims = K @ e
        bi = int(np.argmax(sims))
        best = kb[m["type"]][bi]
        bm = cui2mesh.get(best["cui"], set())
        gset = gold_norm.get(m["mesh_id"], set())
        nb = normalize(best["label"])
        rows.append({
            "mention": m["mention"], "type": m["type"], "gold": m["mesh_id"],
            "gold_str": sorted(mesh2strings.get(m["mesh_id"], {m["mesh_id"]}))[0],
            "best_score": float(sims[bi]), "best_cui": best["cui"],
            "best_label": best["label"],
            "c1_exact_bridge": m["mesh_id"] in bm,
            "scoreable": len(bm) > 0,
            "c3_norm_match": (m["mesh_id"] in bm) or (nb in gset and bool(gset)),
        })

    def sweep(key, subset_fn=None):
        out = []
        base = [r for r in rows if (subset_fn is None or subset_fn(r))]
        for thr in THRESHOLDS:
            rew = [r for r in base if r["best_score"] >= thr
                   and r["best_label"].lower() != r["mention"].lower()]
            nc = sum(1 for r in rew if r[key])
            out.append({"threshold": thr, "n_rewrites": len(rew),
                        "wrong_rate": round(1 - nc / len(rew), 4) if rew else 0.0})
        return out

    c1 = sweep("c1_exact_bridge")
    c2 = sweep("c1_exact_bridge", lambda r: r["scoreable"])
    c3 = sweep("c3_norm_match", lambda r: r["scoreable"])

    # ── C4: LLM adjudication of remaining C3-wrong at tau=0.85 ──
    pool = [r for r in rows if r["best_score"] >= 0.85 and r["scoreable"]
            and r["best_label"].lower() != r["mention"].lower() and not r["c3_norm_match"]]
    rng = random.Random(42)
    sample = rng.sample(pool, min(SAMPLE_N, len(pool)))
    print(f"\nC3-wrong pool at τ=0.85: {len(pool)}; adjudicating random {len(sample)} with 4 LLMs …")
    votes = adjudicate(sample)
    genuinely_diff = 0
    for v in votes:
        vals = [x for x in v.values() if x]
        if vals and sum(1 for x in vals if x == "DIFFERENT") * 2 > len(vals):
            genuinely_diff += 1
    frac_genuine = genuinely_diff / len(sample) if sample else 0.0

    c3_085 = next(s for s in c3 if s["threshold"] == 0.85)
    n_rew_085 = c3_085["n_rewrites"]
    n_c3wrong_085 = round(c3_085["wrong_rate"] * n_rew_085)
    est_genuine_rate = (n_c3wrong_085 * frac_genuine) / n_rew_085 if n_rew_085 else 0.0
    lo, hi = wilson(genuinely_diff, len(sample))

    result = {
        "experiment": "D2b_snomed_rescore",
        "why": "original D2 47.0% conflated cross-namespace bridge lossiness with concept-selection error",
        "diagnostics": {
            "snomed_cuis_total": len(atoms),
            "snomed_cuis_without_any_mesh_atom_pct": round(
                100 * sum(1 for c in atoms if not cui2mesh.get(c)) / len(atoms), 1),
        },
        "C1_exact_bridge_ORIGINAL": c1,
        "C2_scoreable_only": c2,
        "C3_scoreable_plus_normalized_string": c3,
        "C4_llm_adjudicated_at_085": {
            "c3_wrong_pool": len(pool), "sample_n": len(sample),
            "majority_DIFFERENT": genuinely_diff,
            "frac_of_c3wrong_that_are_genuine": round(frac_genuine, 4),
            "wilson95_on_frac": [lo, hi],
            "estimated_genuine_wrong_rate_at_085": round(est_genuine_rate, 4),
            "estimated_genuine_wrong_rate_ci": [round(est_genuine_rate * lo / frac_genuine, 4) if frac_genuine else 0,
                                                round(est_genuine_rate * hi / frac_genuine, 4) if frac_genuine else 0],
            "models": MODELS,
        },
        "runtime_sec": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(result, indent=2))

    print("\nτ     C1 exact-bridge   C2 scoreable   C3 +normalized")
    for a, b, c in zip(c1, c2, c3):
        print(f"{a['threshold']:.2f}   {a['wrong_rate']*100:5.1f}% (n={a['n_rewrites']:4d})  "
              f"{b['wrong_rate']*100:5.1f}% (n={b['n_rewrites']:4d})  {c['wrong_rate']*100:5.1f}% (n={c['n_rewrites']:4d})")
    print(f"\nC4 @0.85: {genuinely_diff}/{len(sample)} of C3-wrong are genuinely different concepts "
          f"({frac_genuine*100:.1f}%, Wilson95 [{lo*100:.1f},{hi*100:.1f}])")
    print(f"=> estimated GENUINE wrong-concept rate at τ=0.85: {est_genuine_rate*100:.1f}%")
    print(f"\nSaved {OUT} ({result['runtime_sec']}s)")


if __name__ == "__main__":
    main()
