#!/usr/bin/env python3
"""
Mention-level adjudication of all canon@0.85 rewrites (Finding A replication of §3.6).

For each of the 31 canon@0.85 rewrites we run a 3-LLM (gpt, claude, gemini)
adjudication using the §6.2 4-category schema:
  A — clear medical flip (rewrite is wrong: changes meaning materially)
  B — conservative block / synonym mismatch that should keep original
  C — not polarity / not a flip but still wrong
  D — unclear / harmless

For each rewrite we also classify "wrong-among-accepted" (categories A or C
or B depending on the schema; the §3.6 reference uses A+B+C as the wrong
class and D as "ok"). We compute the wrong-among-accepted rate and report
adjudicator agreement (Fleiss κ across the 3 LLMs).

Output:
  results/step7_adjudication/per_rewrite.json     (full per-rewrite votes)
  results/step7_adjudication/summary.json         (wrong-rate, κ)
"""
from __future__ import annotations
import json
import time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_DIR = ROOT / "data" / "aci_transcripts"
NAC_REPORTS = ROOT / "results" / "step4_nac_reports"
OUT_DIR = ROOT / "results" / "step7_adjudication"
OUT_DIR.mkdir(parents=True, exist_ok=True)

API_KEYS = json.loads(Path("/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/api_keys.json").read_text())

ADJUDICATORS = ["gpt", "claude", "gemini"]

SYSTEM_PROMPT = """You are a clinical knowledge graph reviewer. Your task is to assess whether a proposed canonical-label rewrite of a mention extracted from a doctor-patient transcript preserves clinical meaning.

You will be given:
  - the original mention text (text_original)
  - the proposed canonical text (text_proposed)
  - the entity type (e.g., SYMPTOM, MEDICAL_HISTORY)
  - the transcript turn evidence and turn_id

Classify the rewrite into EXACTLY ONE of these four categories:

  A — CLEAR FLIP. The rewrite changes the clinical meaning in a way that
      directly contradicts the transcript (e.g., absent diarrhea -> absent
      nausea; absent cough -> absent nausea; absent shoulder pain ->
      absent chest pain). The new label refers to a different clinical
      concept and the original was correct.

  B — CONSERVATIVE BLOCK. The rewrite is technically a near-synonym
      mismatch but using a related but distinct label could mislead a
      downstream reader (e.g., 'belly pain' -> 'abdominal pain' is fine;
      'pain in the joint' -> 'joint pain' is fine; but 'left knee' ->
      'behind left knee' alters specificity in a misleading way).

  C — WRONG BUT NOT A POLARITY/SYNONYM ISSUE. The rewrite is incorrect
      for a different reason (e.g., wrong entity type, the transcript
      doesn't actually contain that concept, etc.).

  D — OK. The rewrite is acceptable: same clinical concept, same polarity,
      acceptable canonicalization (e.g., 'fatigued' -> 'fatigue',
      'headaches' -> 'headache', 'pain in chest' -> 'chest pain',
      'coughing' -> 'cough', 'wheezes' -> 'wheezing').

Output ONLY a single JSON object:
{"category": "A"|"B"|"C"|"D", "rationale": "one sentence justification"}
No code fences. No extra prose.
"""


def build_user_prompt(rec, transcript_evidence: str) -> str:
    return (
        f"## Mention\n"
        f"- text_original: {rec['text_original']!r}\n"
        f"- text_proposed: {rec['text_canonical']!r}\n"
        f"- entity_type:  {rec['type']}\n"
        f"- cosine:       {rec['cosine']}\n"
        f"- source_transcript_id: {rec['source_aci_id']}\n\n"
        f"## Transcript evidence\n{transcript_evidence}\n\n"
        "Classify the rewrite per the rubric. Output ONLY the JSON object."
    )


def call_gpt(prompt):
    from openai import OpenAI
    client = OpenAI(api_key=API_KEYS["openai"])
    r = client.responses.create(
        model="gpt-5.2",
        input=[{"role": "system", "content": SYSTEM_PROMPT},
               {"role": "user", "content": prompt}],
        reasoning={"effort": "low"},
    )
    return r.output_text


def call_claude(prompt):
    import anthropic
    client = anthropic.Anthropic(api_key=API_KEYS["anthropic"])
    r = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return r.content[0].text


def call_gemini(prompt):
    from google import genai
    client = genai.Client(api_key=API_KEYS["gemini"])
    r = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=SYSTEM_PROMPT + "\n\n" + prompt,
        config={"response_mime_type": "application/json", "temperature": 0.0},
    )
    return r.text


CALLERS = {"gpt": call_gpt, "claude": call_claude, "gemini": call_gemini}


def parse_judgment(text):
    import re
    text = (text or "").strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            inner = parts[1]
            if inner.lstrip().startswith("json"):
                inner = inner.lstrip()[4:]
            text = inner.strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try: return json.loads(m.group(0))
            except Exception: return None
    return None


def fleiss_kappa(votes_per_item, categories):
    """votes_per_item: list of lists; each inner list is the categories chosen by the K raters.
    categories: full set of category labels."""
    N = len(votes_per_item)
    if N == 0: return float("nan")
    K = len(votes_per_item[0])
    cats = list(categories)
    # counts table n_ij
    counts = []
    for votes in votes_per_item:
        c = [0] * len(cats)
        for v in votes:
            if v in cats:
                c[cats.index(v)] += 1
        counts.append(c)
    # P_i = sum_j n_ij(n_ij-1) / [K(K-1)]
    Pi_vals = []
    for c in counts:
        Pi_vals.append(sum(n * (n - 1) for n in c) / (K * (K - 1)))
    Pbar = sum(Pi_vals) / N
    # p_j = sum_i n_ij / (NK)
    p_j = [sum(counts[i][j] for i in range(N)) / (N * K) for j in range(len(cats))]
    Pe = sum(p ** 2 for p in p_j)
    if Pe == 1.0: return 1.0
    return (Pbar - Pe) / (1 - Pe)


def main():
    # 1) Collect all 31 canon@0.85 rewrites with their transcript evidence
    rewrites = []
    for canon_report_path in sorted(NAC_REPORTS.glob("ACI*_canon085.json")):
        aci_id = canon_report_path.stem.replace("_canon085", "")
        report = json.loads(canon_report_path.read_text())
        # also load the original student KG to get evidence + turn_id for each node
        student_kg = json.loads((ROOT / "data" / "aci_kgs" / "student_original" / f"{aci_id}.json").read_text())
        node_by_id = {n["id"]: n for n in student_kg["nodes"]}
        for rw in report["rewrites"]:
            node = node_by_id.get(rw["node_id"], {})
            evidence_txt = (
                f"evidence: {node.get('evidence', '')!r}\n"
                f"turn_id : {node.get('turn_id', '')}"
            )
            rec = dict(rw)
            rec["source_aci_id"] = aci_id
            rec["evidence_text"] = evidence_txt
            rewrites.append(rec)
    print(f"[step7] {len(rewrites)} canon@0.85 rewrites to adjudicate")

    cost_lock = Lock()
    results = []
    # 2) Run 3 adjudicators in parallel for each rewrite
    tasks = [(i, rec, adj) for i, rec in enumerate(rewrites) for adj in ADJUDICATORS]
    votes_by_idx = defaultdict(dict)  # idx -> {adj: cat}
    rationale_by_idx = defaultdict(dict)

    def run(task):
        i, rec, adj = task
        cache_path = OUT_DIR / f"_cache_{i:03d}_{adj}.json"
        if cache_path.exists():
            d = json.loads(cache_path.read_text())
            return i, adj, d.get("category"), d.get("rationale")
        prompt = build_user_prompt(rec, rec["evidence_text"])
        try:
            raw = CALLERS[adj](prompt)
            d = parse_judgment(raw)
        except Exception as e:
            d = None
        if not d or "category" not in d:
            cat, rat = "?", f"parse_fail"
        else:
            cat, rat = d["category"], d.get("rationale", "")
        cache_path.write_text(json.dumps({"category": cat, "rationale": rat}, indent=2, ensure_ascii=False))
        return i, adj, cat, rat

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run, t): t for t in tasks}
        done = 0
        for fut in as_completed(futs):
            i, adj, cat, rat = fut.result()
            votes_by_idx[i][adj] = cat
            rationale_by_idx[i][adj] = rat
            done += 1
            if done % 15 == 0 or done == len(tasks):
                print(f"  ... {done}/{len(tasks)} adjudication calls done", flush=True)

    # 3) Compile per-rewrite
    per_rewrite_out = []
    for i, rec in enumerate(rewrites):
        votes = votes_by_idx[i]
        cats = [votes.get(a, "?") for a in ADJUDICATORS]
        # majority
        cnt = defaultdict(int)
        for c in cats: cnt[c] += 1
        maj = max(cnt.items(), key=lambda x: x[1])[0]
        per_rewrite_out.append({
            **rec, "votes": votes, "rationales": rationale_by_idx[i],
            "majority": maj,
            "wrong_by_majority": maj in ("A", "B", "C"),
            "unanimous": len(set(cats)) == 1,
        })
    (OUT_DIR / "per_rewrite.json").write_text(json.dumps(per_rewrite_out, indent=2, ensure_ascii=False))

    # 4) Summary
    n_total = len(per_rewrite_out)
    n_wrong = sum(1 for r in per_rewrite_out if r["wrong_by_majority"])
    n_unan = sum(1 for r in per_rewrite_out if r["unanimous"])
    cat_counts = defaultdict(int)
    for r in per_rewrite_out:
        cat_counts[r["majority"]] += 1

    # Fleiss κ across the 3 LLM adjudicators
    kappa_votes = []
    for i in range(len(rewrites)):
        cats = [votes_by_idx[i].get(a, "?") for a in ADJUDICATORS]
        kappa_votes.append(cats)
    kappa = fleiss_kappa(kappa_votes, ["A", "B", "C", "D", "?"])

    summary = {
        "n_rewrites_total": n_total,
        "n_wrong_by_majority": n_wrong,
        "wrong_rate": round(n_wrong / max(1, n_total), 4),
        "majority_category_counts": dict(cat_counts),
        "n_unanimous": n_unan,
        "unanimous_rate": round(n_unan / max(1, n_total), 4),
        "fleiss_kappa_3_LLMs": round(kappa, 4),
        "hackathon_comparison": {
            "hackathon_section_3_6_wrong_rate": 0.225,
            "hackathon_n": 120,
        }
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Step 7 summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
