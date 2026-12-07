"""Extend causal-trace worksheet from 30 worst-ΔB cases to 80 stratified cases.

Adds three new strata to the existing c001-c030 (worst-ΔB):

  c031-c050 (n=20)  mid-harm:    ΔB ∈ [-1.0, -0.5]
  c051-c070 (n=20)  benign control: |ΔB| < 0.3
  c071-c080 (n=10)  canon-helped: ΔB > +0.5

Sampling within each stratum: random with seed=42 from candidates that fall
in the ΔB range, deduplicated (no patient/qid repeat across strata).
"""
import glob
import json
import random
import re
from pathlib import Path

random.seed(42)

INTERNAL = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
RESULTS = "/home/ruiding/Hackathon2026/nac_paper/results"
OUT = Path(f"{RESULTS}/spotcheck/causal_trace")
teams = ["team1","team2","team3","team4","team5"]


def load_per_question(d):
    out = {}
    for f in glob.glob(f"{d}/*_ensemble_*.json"):
        x = json.load(open(f))
        rid = x.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        qid = x.get("qid") or re.search(r"_(Q\d+)_", Path(f).name).group(1)
        out[(rid, qid)] = x["ensemble"]["average"]
    return out


def load_answers(d):
    out = {}
    for pdir in sorted(Path(d).iterdir()):
        if not pdir.is_dir(): continue
        rid = pdir.name
        af = pdir / f"{rid}_answers.json"
        if not af.exists(): continue
        for a in json.load(open(af)):
            out[(rid, a["id"])] = {"question": a["question"], "answer": a["answer"]}
    return out


def load_transcript_gold(rid):
    bundle = Path(f"{INTERNAL}/src/Clinical_KG_OS_LLM/transcripts/{rid}")
    transcript = ""
    if (bundle / f"{rid}.txt").exists():
        transcript = (bundle / f"{rid}.txt").read_text(encoding="utf-8")
    gold = {}
    if (bundle / f"{rid}_standard_answer.json").exists():
        for q in json.load(open(bundle / f"{rid}_standard_answer.json")):
            gold[q["id"]] = q.get("gold_answer", "")
    return transcript, gold


# ─── Build full pool ────────────────────────────────────────────────────
pool = []
for t in teams:
    teamname = "team5_v3" if t == "team5" else t
    orig = load_per_question(f"{INTERNAL}/eval_runs/{teamname}/judge_scores")
    canon = load_per_question(f"{RESULTS}/cross_team_canon/{t}/judge_scores")
    orig_ans = load_answers(f"{INTERNAL}/eval_runs/{teamname}/qa_results")
    canon_ans = load_answers(f"{RESULTS}/cross_team_canon/{t}/qa_results")
    for k, c in canon.items():
        if k not in orig: continue
        delta = c - orig[k]
        pool.append({
            "team": t, "res_id": k[0], "qid": k[1],
            "delta": delta, "orig_avg": orig[k], "canon_avg": c,
            "question": orig_ans.get(k, {}).get("question", ""),
            "orig_answer": orig_ans.get(k, {}).get("answer", ""),
            "canon_answer": canon_ans.get(k, {}).get("answer", ""),
        })

# Already-used cases (worst 30 from existing manifest)
existing_manifest = json.load(open(OUT / "manifest.json"))
used_keys = {(m["team"], m["res_id"], m["qid"]) for m in existing_manifest}

# Stratify the remaining pool
def filter_pool(pool, predicate, exclude_keys):
    return [p for p in pool
            if predicate(p["delta"])
            and (p["team"], p["res_id"], p["qid"]) not in exclude_keys]

mid_pool = filter_pool(pool, lambda d: -1.0 <= d <= -0.5, used_keys)
benign_pool = filter_pool(pool, lambda d: abs(d) < 0.3, used_keys)
helped_pool = filter_pool(pool, lambda d: d > 0.5, used_keys)

print(f"Pool sizes after excluding worst-30:")
print(f"  mid-harm (-1.0 to -0.5):  {len(mid_pool)}")
print(f"  benign (|ΔB| < 0.3):       {len(benign_pool)}")
print(f"  canon-helped (ΔB > +0.5):  {len(helped_pool)}")

# Sample
random.seed(42)
mid_sample = random.sample(mid_pool, min(20, len(mid_pool)))
benign_sample = random.sample(benign_pool, min(20, len(benign_pool)))
helped_sample = random.sample(helped_pool, min(10, len(helped_pool)))

print(f"\nSampled: {len(mid_sample)} mid + {len(benign_sample)} benign + {len(helped_sample)} helped")

# Assign case indices c031..c080
team_reports = {}
for t in teams:
    rp = f"{RESULTS}/cross_team_canon/{t}/report.json"
    if Path(rp).exists():
        team_reports[t] = json.load(open(rp))


def write_case(idx, c, stratum_label):
    transcript, gold = load_transcript_gold(c["res_id"])
    gold_ans = gold.get(c["qid"], "")
    rep = team_reports.get(c["team"], {})
    rewrites = rep.get("rewrites", [])
    blocks = rep.get("rejected_by_negation", [])

    body = f"""=========================================================================
CASE c{idx:03d} / 80     [stratum: {stratum_label}]
=========================================================================
team        = {c['team']}
patient     = {c['res_id']}
question    = {c['qid']}
orig B      = {c['orig_avg']:.2f}
canon@0.70 B = {c['canon_avg']:.2f}
ΔB          = {c['delta']:+.2f}    (negative = canon hurt; positive = canon helped)

=========================================================================
Q (the question being scored)
=========================================================================
{c['question']}

=========================================================================
GOLD ANSWER
=========================================================================
{gold_ans}

=========================================================================
ORIGINAL-KG ANSWER  (B = {c['orig_avg']:.2f})
=========================================================================
{c['orig_answer']}

=========================================================================
canon@0.70 KG ANSWER  (B = {c['canon_avg']:.2f})
=========================================================================
{c['canon_answer']}

=========================================================================
REWRITES MADE BY canon@0.70 ON team {c['team']}'s KG (full team — 20 patients)
Total rewrites: {len(rewrites)}    polarity-blocked: {len(blocks)}
=========================================================================
"""
    for r in rewrites[:25]:
        body += f"  {r.get('text_original',''):<35} → {r.get('text_canonical',''):<35}  cos={r.get('cosine','?')}\n"
    if len(rewrites) > 25:
        body += f"  ... ({len(rewrites)-25} more rewrites in cross_team_canon/{c['team']}/report.json)\n"

    body += f"""
=========================================================================
SOURCE TRANSCRIPT
=========================================================================
{transcript}

=========================================================================
YOUR TASK
=========================================================================
Per SCHEMA.txt, classify why canon@0.70 produced this ΔB:
  - For HARM cases (ΔB < 0): which mechanism caused the harm?
  - For BENIGN cases (|ΔB| ≈ 0): canon was applied but didn't hurt — why?
    Often the answer is L (rewrites are correct/innocuous) or X (random
    judge variance), or the rewrites in this team don't touch the
    answer's evidence path.
  - For HELPED cases (ΔB > 0): canon may have done something useful.
    Use category L if it's just lexical compatibility, or X if
    unattributable.

Write your response in **r{idx:03d}.txt** as a single JSON object:

  {{
    "category": "<W|O|L|P|R|X>",
    "note":     "<one short sentence pinpointing the offending or
                  innocuous rewrite>"
  }}
"""
    (OUT / f"c{idx:03d}.txt").write_text(body, encoding="utf-8")


idx = 31
new_manifest = list(existing_manifest)  # keep c001-c030 entries
for c in mid_sample:
    write_case(idx, c, "mid-harm  (-1.0 ≤ ΔB ≤ -0.5)")
    new_manifest.append({"case_idx": idx, "stratum": "mid_harm",
                         "team": c["team"], "res_id": c["res_id"], "qid": c["qid"],
                         "orig_b": c["orig_avg"], "canon_b": c["canon_avg"],
                         "delta": c["delta"]})
    idx += 1
for c in benign_sample:
    write_case(idx, c, "benign control (|ΔB| < 0.3)")
    new_manifest.append({"case_idx": idx, "stratum": "benign_control",
                         "team": c["team"], "res_id": c["res_id"], "qid": c["qid"],
                         "orig_b": c["orig_avg"], "canon_b": c["canon_avg"],
                         "delta": c["delta"]})
    idx += 1
for c in helped_sample:
    write_case(idx, c, "canon-helped (ΔB > +0.5)")
    new_manifest.append({"case_idx": idx, "stratum": "canon_helped",
                         "team": c["team"], "res_id": c["res_id"], "qid": c["qid"],
                         "orig_b": c["orig_avg"], "canon_b": c["canon_avg"],
                         "delta": c["delta"]})
    idx += 1

# Tag worst-30 with its stratum label so manifest has uniform schema
for entry in new_manifest:
    if entry.get("stratum") is None:
        entry["stratum"] = "worst_harm"

(OUT / "manifest.json").write_text(json.dumps(new_manifest, indent=2))

# Update README.txt with the stratified design info
(OUT / "README.txt").write_text(f"""\
=========================================================================
CAUSAL TRACE WORKSHEET — 80 stratified cases (case-control design)
=========================================================================

WHY 80 (NOT 30 OR 100)
----------------------
- Reviewer #2 §16.5 asked for 20-30 cases.
- We extended to 80 with a stratified case-control design that turns
  the qualitative trace into a quantitative argument:

  c001-c030 (n=30)  WORST harm:     ΔB < ~-1.4   — what causes severe drops
  c031-c050 (n=20)  MID-harm:       ΔB ∈ [-1, -0.5] — what causes moderate drops
  c051-c070 (n=20)  BENIGN control: |ΔB| < 0.3   — canon applied but didn't hurt
  c071-c080 (n=10)  HELPED:         ΔB > +0.5    — canon-helped reverse cases

This lets the paper say (for example):
  "Wrong-concept rewrites occur in 60% of worst-harm cases (18/30),
   30% of mid-harm cases (6/20), 10% of benign controls (2/20), and 0%
   of canon-helped cases (0/10). The mechanism is causally associated
   with B harm (Fisher's exact p < 0.001)."

If we only had 30 worst cases we couldn't say that — there'd be no
control group.

WORKFLOW
--------
1. Read SCHEMA.txt once (categories W/O/L/P/R/X).
2. For each c{{NNN}}.txt (NNN = 001..080):
   - Read the case header (note its stratum)
   - Decide which category best explains the ΔB
   - Create r{{NNN}}.txt with JSON:
       {{ "category": "W", "note": "<one sentence>" }}
3. After all 80 done, run:
     python /home/ruiding/Hackathon2026/nac_paper/scripts/aggregate_causal_trace.py

The aggregator will tally per-stratum distributions and dump
causal_trace_results.json.

ESTIMATED TIME
--------------
~5 min/case × 80 = ~6.5 hours.
Splittable: do the 30 worst cases first, the other 50 later.

FILES
-----
  SCHEMA.txt              — category definitions + decision rules + examples
  README.txt              — this file
  manifest.json           — 80 cases with stratum labels and ΔB
  c001.txt … c080.txt     — case prompts (read these)
  r001.txt … r080.txt     — your answers (you create these)
""", encoding="utf-8")

print(f"\nWrote 50 new case files (c031-c080).")
print(f"Total now: 80 cases across 4 strata.")
print(f"Updated manifest.json + README.txt")
