"""Reviewer #2 §16.5 — Optional causal-trace worksheet generator.

For 30 question-condition pairs with the largest canon@0.70 B drop, produce
a worksheet the human author can manually annotate to establish causal
linkage from rewrite events to answer-quality changes.

Output: nac_paper/results/spotcheck/causal_trace/case_001.md … case_030.md
Each case shows:
  - the question + transcript + gold answer
  - the orig generated answer + B
  - the canon@0.70 generated answer + B
  - the canon report (which nodes were rewritten)
  - blank fields for human classification

Categories (per reviewer #2):
  W. wrong-concept rewrite (e.g., hepatic→hippocampal)
  O. over-generalization (e.g., bipolar→mood disorder)
  L. lay-clinical lexical mismatch (correct rewrite hurts retrieval anyway)
  P. polarity flip
  R. retrieval failure unrelated to canon
  X. cannot attribute to canon

Author fills `category` + 1-line `note` per case; aggregator (separate script)
counts and tabulates.
"""
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

INTERNAL = "/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal"
RESULTS = "/home/ruiding/Hackathon2026/nac_paper/results"
OUT = Path(f"{RESULTS}/spotcheck/causal_trace")
OUT.mkdir(parents=True, exist_ok=True)

teams = ["team1","team2","team3","team4","team5"]


def load_per_question(d):
    out = {}
    for f in glob.glob(f"{d}/*_ensemble_*.json"):
        x = json.load(open(f))
        rid = x.get("res_id") or re.search(r"(RES\d+)", Path(f).name).group(1)
        qid = x.get("qid") or re.search(r"_(Q\d+)_", Path(f).name).group(1)
        out[(rid, qid)] = {"avg": x["ensemble"]["average"], "per_dim": x["ensemble"]}
    return out


def load_answers(d):
    """Returns {(res_id, qid): generated_answer_text}."""
    out = {}
    for pdir in sorted(Path(d).iterdir()):
        if not pdir.is_dir(): continue
        rid = pdir.name
        af = pdir / f"{rid}_answers.json"
        if not af.exists(): continue
        for a in json.load(open(af)):
            out[(rid, a["id"])] = {"question": a["question"], "answer": a["answer"]}
    return out


# Build candidate list across 5 teams with biggest B drops
candidates = []  # (team, res_id, qid, delta, ...)
for t in teams:
    teamname = "team5_v3" if t=="team5" else t
    orig = load_per_question(f"{INTERNAL}/eval_runs/{teamname}/judge_scores")
    canon = load_per_question(f"{RESULTS}/cross_team_canon/{t}/judge_scores")
    orig_ans = load_answers(f"{INTERNAL}/eval_runs/{teamname}/qa_results")
    canon_ans = load_answers(f"{RESULTS}/cross_team_canon/{t}/qa_results")
    for k, c in canon.items():
        if k not in orig: continue
        delta = c["avg"] - orig[k]["avg"]
        candidates.append({
            "team": t, "res_id": k[0], "qid": k[1],
            "delta": delta, "orig_avg": orig[k]["avg"], "canon_avg": c["avg"],
            "orig_question": orig_ans.get(k, {}).get("question", ""),
            "orig_answer": orig_ans.get(k, {}).get("answer", ""),
            "canon_answer": canon_ans.get(k, {}).get("answer", ""),
        })

# Sort by largest negative delta (canon hurt the most)
candidates.sort(key=lambda c: c["delta"])
selected = candidates[:30]

# Load NAC reports per team to surface which nodes were rewritten
team_reports = {}
for t in teams:
    rp = f"{RESULTS}/cross_team_canon/{t}/report.json"
    if Path(rp).exists():
        team_reports[t] = json.load(open(rp))

# Load transcripts + gold
def load_transcript_gold(rid):
    bundle = Path(f"{INTERNAL}/src/Clinical_KG_OS_LLM/transcripts/{rid}")
    transcript = (bundle / f"{rid}.txt").read_text(encoding="utf-8") if (bundle / f"{rid}.txt").exists() else ""
    gold = {}
    gp = bundle / f"{rid}_standard_answer.json"
    if gp.exists():
        for q in json.load(open(gp)):
            gold[q["id"]] = q.get("gold_answer", "")
    return transcript, gold

SCHEMA = """\
==============================================================================
CAUSAL CATEGORY (pick ONE):
  W  wrong-concept rewrite (e.g., hepatic injury → hippocampal injury)
  O  over-generalization (e.g., bipolar disorder → mood disorder)
  L  lay-clinical lexical mismatch (rewrite is "correct" but kills retrieval)
  P  polarity flip (e.g., absent X → X)
  R  retrieval failure unrelated to canon (other root cause)
  X  cannot attribute B drop to any specific rewrite

Write your answer as r{NNN}.txt at the same path containing:
  { "category": "W", "note": "<one short sentence>" }
==============================================================================
"""

# Build manifest + write 30 case files
manifest = []
for i, c in enumerate(selected, 1):
    transcript, gold = load_transcript_gold(c["res_id"])
    gold_ans = gold.get(c["qid"], "")
    rep = team_reports.get(c["team"], {})
    rewrites = rep.get("rewrites", [])  # list of {node_id, type, text_original, text_canonical, cosine}
    blocks = rep.get("rejected_by_negation", [])

    body = f"""# Causal Trace Case c{i:03d}
# team={c['team']}  {c['res_id']}  {c['qid']}
# orig B = {c['orig_avg']:.2f}  canon@0.70 B = {c['canon_avg']:.2f}  ΔB = {c['delta']:+.2f}

==============================================================================
QUESTION
==============================================================================
{c['orig_question']}

==============================================================================
GOLD ANSWER
==============================================================================
{gold_ans}

==============================================================================
ORIGINAL KG → ANSWER (B = {c['orig_avg']:.2f})
==============================================================================
{c['orig_answer']}

==============================================================================
canon@0.70 KG → ANSWER (B = {c['canon_avg']:.2f}, ΔB={c['delta']:+.2f})
==============================================================================
{c['canon_answer']}

==============================================================================
canon@0.70 REWRITES (this team, all 20 patients)
==============================================================================
Total rewrites: {len(rewrites)}; total polarity-blocked: {len(blocks)}.
First 25 rewrites (text_original → text_canonical, cosine):
"""
    for r in rewrites[:25]:
        body += f"  {r.get('text_original',''):<35} → {r.get('text_canonical',''):<35}  cos={r.get('cosine','?')}\n"
    body += f"\n(see full report at cross_team_canon/{c['team']}/report.json)\n"

    body += f"\n==============================================================================\nTRANSCRIPT (search relevant turns by hand)\n==============================================================================\n{transcript}\n"

    body += SCHEMA
    body += f"""

WRITE YOUR ANSWER AT: r{i:03d}.txt
WITH JSON CONTENT:
  {{ "category": "<W|O|L|P|R|X>", "note": "<one sentence>" }}
"""
    (OUT / f"c{i:03d}.txt").write_text(body, encoding="utf-8")
    manifest.append({
        "case_idx": i, "team": c["team"], "res_id": c["res_id"], "qid": c["qid"],
        "orig_b": c["orig_avg"], "canon_b": c["canon_avg"], "delta": c["delta"],
    })

(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
(OUT / "README.txt").write_text(f"""\
CAUSAL TRACE WORKSHEET — 30 worst canon@0.70 B drops

Workflow:
1. Read SCHEMA in any c{{NNN}}.txt for the 6 categories.
2. For each c{{NNN}}.txt (sorted ΔB ascending — worst first), classify
   the failure into one of W / O / L / P / R / X.
3. Write your answer as r{{NNN}}.txt with JSON:
     {{ "category": "W", "note": "..." }}
4. Once all 30 r files exist, run:
     python /home/ruiding/Hackathon2026/nac_paper/scripts/aggregate_causal_trace.py

Estimated time: ~5 min/case × 30 = 2.5 hours.
The output (W/O/L/P/R/X distribution) goes into Appendix as causal evidence
that the §4 cross-team B drops trace to specific rewrite mechanisms in §3.

This is **strongly recommended** by reviewer #2 §16.5 but not blocking for
submission.
""", encoding="utf-8")

print(f"Wrote 30 causal-trace cases + README + manifest to {OUT}/")
print(f"  worst ΔB: {selected[0]['delta']:+.3f} ({selected[0]['team']} {selected[0]['res_id']} {selected[0]['qid']})")
print(f"  30th-worst: {selected[29]['delta']:+.3f}")
