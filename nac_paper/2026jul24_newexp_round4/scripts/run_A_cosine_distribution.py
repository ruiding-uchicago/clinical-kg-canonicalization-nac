"""Experiment A (0724 round 4) — cosine distribution of correct vs wrong rewrites.
REVISED after independent review (see REPORT_drafts/A_cosine_distribution.md).

Expert feedback (round 2, item #2): the abstention/threshold conclusion is
argued with a table (0.70/0.85/0.95 rows). A distribution plot overlaying the
cosine of *correct* vs *wrong* rewrites is stronger — if they overlap, no
threshold separates them.

Three corrections applied after review:
  1. Panel (a) previously pooled all 2318 top-1 retrievals, which includes 533
     exact-string self-matches (521 of them correct — the spike at cos≈1.0) and
     the 838 out-of-KB mentions that are wrong by construction. That population
     is NOT what the paper's wrong-rate metric is computed over, and its
     apparent separability overstated the discriminative power of cosine in
     both directions. We now restrict panel (a) to the 1785 *genuine rewrites*
     (retrieved label != mention), which is exactly the denominator used for
     "wrong-among-accepted" throughout §3.
  2. The overlap coefficient was computed with histograms whose bin widths
     differed by 2.4x between panels (0.018 vs 0.0075), making the two numbers
     incomparable. We now use a bin-free Gaussian-KDE overlap (OVL) integrated
     on a common grid, plus the Bhattacharyya coefficient as a cross-check.
  3. Panel (b) contained duplicate rewrite patterns (9 identical points at
     cos=0.9372), producing artificial density spikes. It is now deduplicated
     to unique (original, canonical) pairs.

Outputs:
  results/A_cosine_distribution.json
  figures/figA_cosine_distribution.{pdf,png}
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
R4 = ROOT / "2026jul24_newexp_round4"
OUT_JSON = R4 / "results" / "A_cosine_distribution.json"
FIG_DIR = R4 / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 400,
    # NeurIPS 2026 textwidth is 5.5in; author at that width and save WITHOUT a
    # tight bbox so includegraphics[width=linewidth] scales by exactly 1.0 and
    # every font renders at the size set here.
    "savefig.bbox": None,
})
C_CORRECT, C_WRONG = "#2c7fb8", "#d95f0e"


def load_bc5cdr_rewrites():
    """Genuine rewrites only (retrieved label != mention) — the same population
    the paper's wrong-among-accepted rate is computed over."""
    rows = json.load(open(ROOT / "results/bc5cdr/abstention_topk_rows.json"))
    correct, wrong, n_exact = [], [], 0
    for r in rows:
        t = r["top"][0]
        if t["label"].lower() == r["mention"].lower():
            n_exact += 1
            continue
        (correct if t["is_correct"] else wrong).append(t["cos"])
    return np.array(correct), np.array(wrong), n_exact


def load_in_domain_unique():
    """Hackathon (human gold) + ACI (3-LLM gold), deduplicated to unique
    (original, canonical) rewrite patterns."""
    hk = json.load(open(ROOT / "results/spotcheck/hackathon_rewrite_audit/hackathon_audit_results.json"))["cases"]
    aci = json.load(open(ROOT / "2026may17_newexp_aci_bench_replication/results/step7_adjudication/per_rewrite.json"))
    seen, correct, wrong, n_dup = {}, [], [], 0
    for c in hk:
        k = (c["text_original"], c["text_canonical"])
        if k in seen:
            n_dup += 1
            continue
        seen[k] = 1
        (wrong if c["category"] in {"W", "P", "D"} else correct).append(c["cosine"])
    for r in aci:
        k = (r["text_original"], r["text_canonical"])
        if k in seen:
            n_dup += 1
            continue
        seen[k] = 1
        maj = Counter(r["votes"].values()).most_common(1)[0][0]
        (wrong if maj in {"A", "B"} else correct).append(r["cosine"])
    return np.array(correct), np.array(wrong), n_dup


def kde_overlap(a, b, lo=None, hi=None, n=2048):
    """Bin-free overlap: OVL = ∫ min(f_a, f_b), plus Bhattacharyya coefficient.
    Both computed on a common grid, so values ARE comparable across panels."""
    if len(a) < 2 or len(b) < 2:
        return None, None
    lo = min(a.min(), b.min()) if lo is None else lo
    hi = max(a.max(), b.max()) if hi is None else hi
    pad = 0.05 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, n)
    fa = stats.gaussian_kde(a)(grid)
    fb = stats.gaussian_kde(b)(grid)
    fa /= np.trapz(fa, grid)
    fb /= np.trapz(fb, grid)
    ovl = float(np.trapz(np.minimum(fa, fb), grid))
    bc = float(np.trapz(np.sqrt(fa * fb), grid))
    return round(ovl, 4), round(bc, 4)


def best_threshold(correct, wrong):
    allv = np.unique(np.round(np.concatenate([correct, wrong]), 4))
    best = None
    for t in allv:
        tp = int(np.sum(correct >= t)); fn = int(np.sum(correct < t))
        fp = int(np.sum(wrong >= t));   tn = int(np.sum(wrong < t))
        sens = tp / (tp + fn) if (tp + fn) else 0
        spec = tn / (tn + fp) if (tn + fp) else 0
        bal = 0.5 * (sens + spec)
        if best is None or bal > best["balanced_acc"]:
            best = {"threshold": float(t), "balanced_acc": round(bal, 4),
                    "sensitivity": round(sens, 4), "specificity": round(spec, 4),
                    "wrong_accepted": fp, "wrong_total": len(wrong),
                    "correct_rejected": fn, "correct_total": len(correct)}
    return best


def main():
    bc_c, bc_w, n_exact = load_bc5cdr_rewrites()
    id_c, id_w, n_dup = load_in_domain_unique()

    ovl_bc, bc_bc = kde_overlap(bc_c, bc_w)
    ovl_id, bc_id = kde_overlap(id_c, id_w)

    stats_out = {
        "panel_a_bc5cdr_genuine_rewrites_only": {
            "n_correct": len(bc_c), "n_wrong": len(bc_w),
            "n_exact_string_matches_excluded": n_exact,
            "note": "restricted to retrieved-label != mention, i.e. the same denominator as wrong-among-accepted in §3",
            "correct_mean_cos": round(float(bc_c.mean()), 4),
            "wrong_mean_cos": round(float(bc_w.mean()), 4),
            "kde_overlap_OVL": ovl_bc, "bhattacharyya": bc_bc,
            "best_threshold": best_threshold(bc_c, bc_w),
        },
        "panel_b_in_domain_unique_patterns": {
            "n_correct": len(id_c), "n_wrong": len(id_w),
            "n_duplicate_patterns_removed": n_dup,
            "correct_mean_cos": round(float(id_c.mean()), 4),
            "wrong_mean_cos": round(float(id_w.mean()), 4),
            "kde_overlap_OVL": ovl_id, "bhattacharyya": bc_id,
            "best_threshold": best_threshold(id_c, id_w),
            "note": "conditioned on cos>=0.85 by construction (these are accepted rewrites); read as 'residual signal above the operating threshold', not as a global separability claim",
        },
        "overlap_method": "Gaussian-KDE OVL on a common grid (bin-free); Bhattacharyya coefficient reported as cross-check. Panel values are comparable to each other.",
    }
    OUT_JSON.write_text(json.dumps(stats_out, indent=2))
    print(json.dumps(stats_out, indent=2))

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(5.5, 2.7), layout="constrained")
    bins_a = np.linspace(0.3, 1.0, 36)
    axa.hist(bc_c, bins=bins_a, density=True, alpha=0.55, color=C_CORRECT, label=f"correct (n={len(bc_c)})")
    axa.hist(bc_w, bins=bins_a, density=True, alpha=0.55, color=C_WRONG, label=f"wrong (n={len(bc_w)})")
    for t in (0.85, 0.95):
        axa.axvline(t, ls="--", lw=1.0, color="0.35")
    axa.text(0.845, axa.get_ylim()[1] * 0.5, "τ=0.85", rotation=90, fontsize=6.5, color="0.35", ha="right")
    axa.set_xlabel("top-1 cosine")
    axa.set_ylabel("density")
    axa.set_title(f"(a) BC5CDR rewrites, n={len(bc_c)+len(bc_w)}\nKDE overlap {ovl_bc:.2f}", fontsize=8.5)
    axa.legend(frameon=False)

    bins_b = np.linspace(0.85, 1.0, 16)
    axb.hist(id_c, bins=bins_b, density=True, alpha=0.55, color=C_CORRECT, label=f"correct (n={len(id_c)})")
    axb.hist(id_w, bins=bins_b, density=True, alpha=0.55, color=C_WRONG, label=f"wrong (n={len(id_w)})")
    axb.axvline(0.95, ls="--", lw=1.0, color="0.35")
    axb.text(0.947, axb.get_ylim()[1] * 0.5, "τ=0.95", rotation=90, fontsize=6.5, color="0.35", ha="right")
    axb.set_xlabel("cosine (accepted, τ≥0.85)")
    axb.set_ylabel("density")
    axb.set_title(f"(b) in-domain patterns, n={len(id_c)+len(id_w)}\nKDE overlap {ovl_id:.2f}", fontsize=8.5)
    axb.legend(frameon=False)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"figA_cosine_distribution.{ext}")
    print(f"\nSaved figA to {FIG_DIR}")


if __name__ == "__main__":
    main()
