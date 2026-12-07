#!/usr/bin/env bash
# Score 6 NAC-canonicalized KGs against curated baseline using the standard scorer.
# Output: /home/ruiding/Hackathon2026/nac_paper/results/nac_scores/<team>.json

set -uo pipefail

VENV="/tmp/hackathon_eval_venv"
SCORER="/home/ruiding/Hackathon2026/nac_paper/code/kg_similarity_scorer.py"
BASELINE="/home/ruiding/Hackathon2026/Clinical_KG_OS_LLM_internal/src/Clinical_KG_OS_LLM/baseline_results/baseline_curated/unified_graph_curated.json"
NAC_DIR="/home/ruiding/Hackathon2026/nac_paper/results/nac_kgs"
OUT="/home/ruiding/Hackathon2026/nac_paper/results/nac_scores"

mkdir -p "$OUT"
source "$VENV/bin/activate"

for t in team1 team2 team3 team4 team5 team6; do
  echo "[$t] scoring NAC-canonicalized KG"
  python3 "$SCORER" \
    --student "$NAC_DIR/${t}_nac.json" \
    --baseline "$BASELINE" \
    --output "$OUT/${t}_nac_score.json" 2>&1 | tail -3
done

echo
echo "════════════════════ NAC vs original A-score comparison ════════════════════"
python3 <<'PY'
import json
print(f'{"team":<6} {"orig_A":>7} {"NAC_A":>7} {"Δ":>7}  {"orig_entF1":>11} {"NAC_entF1":>10} {"Δ_F1":>7}')
print('-'*70)
ORIG = {
    'team1': '/tmp/phase1_scores/team1.json',
    'team2': '/tmp/phase1_scores/team2.json',
    'team3': '/tmp/phase1_scores/team3.json',
    'team4': '/tmp/phase1_scores/team4.json',
    'team5': '/tmp/phase1_scores/team5_v3_complete.json',
    'team6': '/tmp/phase1_scores/team6_canon.json',  # team6 original = canonicalized at 0.70
}
for t in ['team1','team2','team3','team4','team5','team6']:
    o = json.load(open(ORIG[t]))
    n = json.load(open(f'/home/ruiding/Hackathon2026/nac_paper/results/nac_scores/{t}_nac_score.json'))
    print(f'{t:<6} {o["composite_score"]:>7.4f} {n["composite_score"]:>7.4f} {n["composite_score"]-o["composite_score"]:>+7.4f}  '
          f'{o["component_scores"]["entity_f1"]:>11.4f} {n["component_scores"]["entity_f1"]:>10.4f} '
          f'{n["component_scores"]["entity_f1"]-o["component_scores"]["entity_f1"]:>+7.4f}')
print()
print("NOTE: team6 'orig' = team's own canonicalize-at-0.70. team6 'NAC' = our raw+NAC@0.85.")
print("      All others 'orig' = team's shipped/recomputed final KG. 'NAC' = same KG with NAC applied on top.")
PY
