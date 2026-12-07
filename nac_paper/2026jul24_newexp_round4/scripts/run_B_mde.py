"""Experiment B (0724 round 4) — Minimum Detectable Effect for the τ=0.85 null.

Expert feedback (round 2, item #4): §4.3 / §5 argue that canon@0.85 shows "no
detectable B regression" (mean ΔB=+0.010, 95% CI [−0.024,+0.052], p=0.68, n=5
teams). A reviewer's first reaction to an n=5 null is "under-powered." We
pre-empt it: compute the *minimum detectable effect* (MDE) — the smallest true
ΔB our team-clustered paired test could detect with 80% power at α=0.05 — and
show the observed null is uninformative for effects below that, while the
τ=0.70 harm we *do* report (−0.168) sits comfortably above it.

This reframes the null from "no effect" to "our conservative n=5 design cannot
see effects below ~X, and that blind spot is itself the deployment concern."

Inputs (recovered from results/bootstrap_cis.json, verified against RESULTS §7w):
  per-team ΔB(canon@0.85 − orig), n=5 teams:
    team1 −0.0368, team2 −0.0124, team3 −0.0165, team4 +0.0899, team5 +0.0250
  mean = +0.0099, sd = 0.0500  (matches reported +0.010)

Method: one-sample (paired) t-test power. MDE via noncentral-t, solved so that
power = 0.80 at α=0.05 (two-sided), df = n−1 = 4. Cross-checked with the
closed-form (t_{1−α/2}+t_{1−β})·s/√n approximation and with the question-level
(n=700) design for contrast.

Output: results/B_mde.json  (+ printed paste-ready text)
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/home/ruiding/Hackathon2026/nac_paper")
OUT = ROOT / "2026jul24_newexp_round4" / "results" / "B_mde.json"

# Per-team paired differences recovered from bootstrap_cis.json (verified).
DIFFS = np.array([-0.0368, -0.0124, -0.0165, +0.0899, +0.0250])
ALPHA = 0.05
POWER = 0.80

# Reference effects from the paper
TAU070_HARM = 0.168      # detectable cross-team harm at τ=0.70 (p=0.013)
NAC070_RECOVERY = 0.045  # NAC B recovery at τ=0.70 (p=0.041)


def mde_noncentral_t(sd, n, alpha=ALPHA, power=POWER):
    """Smallest |mean diff| detectable with `power` at level `alpha` (two-sided)
    for a one-sample/paired t-test, via the noncentral-t distribution."""
    df = n - 1
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    se = sd / np.sqrt(n)

    def power_at(delta):
        ncp = delta / se               # noncentrality parameter
        # two-sided power (upper tail dominates for delta>0; add lower tail)
        return (1 - stats.nct.cdf(t_crit, df, ncp)) + stats.nct.cdf(-t_crit, df, ncp)

    lo, hi = 0.0, 10 * sd + 1e-6
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if power_at(mid) < power:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mde_closed_form(sd, n, alpha=ALPHA, power=POWER):
    """(t_{1−α/2,df} + t_{1−β,df}) · s/√n  — standard approximation."""
    df = n - 1
    return (stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * sd / np.sqrt(n)


def power_for(delta, sd, n, alpha=ALPHA):
    df = n - 1
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    se = sd / np.sqrt(n)
    ncp = delta / se
    return float((1 - stats.nct.cdf(t_crit, df, ncp)) + stats.nct.cdf(-t_crit, df, ncp))


def main():
    n = len(DIFFS)
    mean = float(DIFFS.mean())
    sd = float(DIFFS.std(ddof=1))
    se = sd / np.sqrt(n)
    tstat, pval = stats.ttest_1samp(DIFFS, 0.0)

    mde_nct = mde_noncentral_t(sd, n)
    mde_cf = mde_closed_form(sd, n)

    # Power this test would have had IF a harm the magnitude of the τ=0.70
    # effect were present, holding THIS test's variance fixed. Caveat: the
    # actual τ=0.70 and NAC-recovery tests had their own (different, in the
    # recovery case much tighter) variances; we do NOT reuse their SDs here.
    # This is a magnitude comparison against the τ=0.85 test's own noise floor.
    pw_tau070 = power_for(TAU070_HARM, sd, n)
    pw_mde_check = power_for(mde_nct, sd, n)  # should be ~0.80

    # for contrast: question-level design (n=700) MDE, assuming same per-obs sd
    # (illustrative — shows aggregation to n=5 is what limits power)
    mde_q = mde_noncentral_t(sd, 700)

    out = {
        "design": "team-clustered paired t-test, canon@0.85 − orig",
        "n_teams": n,
        "per_team_diffs": DIFFS.round(4).tolist(),
        "observed_mean_dB": round(mean, 4),
        "observed_sd": round(sd, 4),
        "observed_se": round(se, 4),
        "t_stat": round(float(tstat), 3),
        "p_value": round(float(pval), 3),
        "alpha": ALPHA,
        "target_power": POWER,
        "MDE_noncentral_t": round(mde_nct, 4),
        "MDE_closed_form_approx": round(mde_cf, 4),
        "power_check_at_MDE": round(pw_mde_check, 3),
        "reference_effects": {
            "tau070_cross_team_harm": TAU070_HARM,
            "harm_over_MDE_ratio": round(TAU070_HARM / mde_nct, 2),
            "power_at_tau070_magnitude_this_variance": round(pw_tau070, 3),
            "note": "harm_over_MDE_ratio is the magnitude comparison; power_at_* assumes THIS test's variance (the real τ=0.70 test had its own SD). NAC-recovery power deliberately omitted: its paired test had a much tighter variance, so reusing this SD would understate its power.",
        },
        "contrast_question_level": {
            "n": 700,
            "MDE_if_same_per_unit_sd": round(mde_q, 4),
            "note": "illustrative only; the paper's primary test clusters at team level (n=5), which is the conservative choice and the one this MDE characterizes",
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    print("\n─── paste-ready ───")
    print(f"MDE (n=5, α=0.05, 80% power) = {mde_nct:.3f} B-points.")
    print(f"Observed null ΔB=+{mean:.3f} is {mde_nct/abs(mean):.0f}× smaller than the MDE.")
    print(f"τ=0.70 harm magnitude (−{TAU070_HARM}) is {TAU070_HARM/mde_nct:.1f}× the MDE (would not be missed).")


if __name__ == "__main__":
    main()
