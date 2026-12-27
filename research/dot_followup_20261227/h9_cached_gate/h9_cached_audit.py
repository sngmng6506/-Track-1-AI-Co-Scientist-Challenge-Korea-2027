"""Cached-only SRAM tail audit. No model imports, solver calls, or simulation.

Private JSON in -> aggregate JSON out. Input flags are attestations, not proof.
Output is a model-conditioned diagnostic, never a safety/competition certificate.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

CAP = 2000
MODES = ("rm", "wm", "union")
COHORTS = ("global", "boundary")
BANDS = ("1e-9", "1e-8", "1e-7", "1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "other")
FLAGS = (
    "frozen_model_and_preselection",
    "frozen_strata_before_direct_outcomes",
    "pass_moments_independent_of_direct_counts",
    "independent_direct_bernoulli_trials",
    "proposal_frozen_before_is_draws",
    "proposal_support_and_likelihood_ratio_verified",
    "independent_is_draws",
    "complete_nonoverlapping_count_ledger",
)
DIRECT_FLAGS = FLAGS[:4]
IS_FLAGS = FLAGS[4:7]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fields(obj, names, where):
    require(isinstance(obj, dict), f"{where}: expected object")
    require(all(k in obj for k in names), f"{where}: missing required field")


def num(x, where, lo=None, hi=None):
    require(type(x) in (float, int), f"{where}: expected finite number")
    try:
        y = float(x)
    except OverflowError:
        raise ValueError(f"{where}: number too large") from None
    require(math.isfinite(y), f"{where}: expected finite number")
    require(lo is None or y >= lo, f"{where}: below allowed range")
    require(hi is None or y <= hi, f"{where}: above allowed range")
    return y


def count(x, where, lo=0, hi=None):
    require(type(x) is int and x >= lo and (hi is None or x <= hi),
            f"{where}: invalid integer count")
    return x


def boolean(x, where):
    require(type(x) is bool, f"{where}: expected boolean")
    return x


def close_le(a, b):
    # Small relative tolerance only for floating-point sums.
    return a <= b or math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0)


def weighted_pair(obj, n, where):
    fields(obj, ("sum", "sum_sq"), where)
    s = num(obj["sum"], where + ".sum", 0)
    q = num(obj["sum_sq"], where + ".sum_sq", 0)
    require((s == 0) == (q == 0), f"{where}: zero sums inconsistent")
    if s:
        # For nonnegative contributions z: sqrt(q)<=sum(z)<=sqrt(n*q).
        # Avoid evaluating s*s, which can over/underflow.
        require(close_le(math.sqrt(q), s) and
                close_le(s / math.sqrt(n), math.sqrt(q)),
                f"{where}: impossible squared sum")
    return s, q


def validate_disjoint_is_bins(all_weights, pairs, n, where):
    # Four disjoint event categories: both, RM only, WM only, neither.
    # Their reconstructed weight and squared-weight sums must each be possible.
    def difference(terms, scale):
        value = math.fsum(terms)
        if value < 0 and abs(value) <= 1e-9 * scale:
            return 0.0
        return value

    bins = [[], [], [], []]
    for j in (0, 1):
        a, b, u = (pairs[mode][j] for mode in MODES)
        total = all_weights[j]
        scale = max(a, b, u, total)
        for out, terms in zip(bins, ((a, b, -u), (u, -b), (u, -a), (total, -u))):
            out.append(difference(terms, scale))
    min_cardinality = 0
    for s, q in bins:
        s, q = weighted_pair({"sum": s, "sum_sq": q}, n, where)
        if s > 0:
            e = ess(s, q, n)
            # Rounding down near integers is conservative in this necessary check.
            min_cardinality += max(1, math.ceil(e - 1e-9 * max(1.0, e)))
    require(min_cardinality <= n, where + ": impossible disjoint event cardinalities")


def normal_left_tail(mean, sd):
    """P(X<0) under the *Gaussian moment assumption* (point mass at sd=0)."""
    if sd == 0:
        return float(mean < 0)
    return 0.5 * math.erfc((mean / sd) / math.sqrt(2))


def validate_row(row, i, seen, flags):
    w = f"row {i + 1}"
    fields(row, ("design_id", "cohort", "risk_band", "legal_geometry", "moments",
                 "direct", "importance", "other_draws", "prior_draws"), w)
    key = row["design_id"]
    require(isinstance(key, str) and bool(key.strip()) and key == key.strip(),
            w + ": invalid design ID")
    require(key not in seen, w + ": duplicate design ID")
    seen.add(key)
    require(row["cohort"] in COHORTS, w + ": invalid cohort")
    require(row["risk_band"] in BANDS, w + ": invalid frozen risk band")
    legal = boolean(row["legal_geometry"], w + ".legal_geometry")
    m = row["moments"]
    fields(m, ("rm_mean_mv", "rm_sd_mv", "wm_mean_mv", "wm_sd_mv",
               "read_median_ua"), w + ".moments")
    rm_mu = num(m["rm_mean_mv"], w + ".rm_mean_mv")
    rm_sd = num(m["rm_sd_mv"], w + ".rm_sd_mv", 0)
    wm_mu = num(m["wm_mean_mv"], w + ".wm_mean_mv")
    wm_sd = num(m["wm_sd_mv"], w + ".wm_sd_mv", 0)
    read = num(m["read_median_ua"], w + ".read_median_ua", 0)
    modeled_pass = legal and rm_mu >= 6 * rm_sd and wm_mu >= 6 * wm_sd and read >= 30

    d = row["direct"]
    fields(d, ("n", *MODES), w + ".direct")
    nd = count(d["n"], w + ".direct.n", 1)
    dc = {mode: count(d[mode], w + ".direct." + mode, 0, nd) for mode in MODES}
    require(max(dc["rm"], dc["wm"]) <= dc["union"] <= dc["rm"] + dc["wm"],
            w + ": direct failure union inconsistent")

    imp = row["importance"]
    fields(imp, ("n", "all_weights", *MODES), w + ".importance")
    ni = count(imp["n"], w + ".importance.n", 1)
    weights = weighted_pair(imp["all_weights"], ni, w + ".all_weights")
    # Zero total weight indicates no informative IS result; keep descriptive diagnostic.
    is_pairs = {mode: weighted_pair(imp[mode], ni, w + ".importance." + mode)
                for mode in MODES}
    for j in (0, 1):
        a, b, u = (is_pairs[mode][j] for mode in MODES)
        require(close_le(max(a, b), u) and
                (close_le(u, a + b)) and close_le(u, weights[j]),
                w + ": importance failure union inconsistent")
    validate_disjoint_is_bins(weights, is_pairs, ni, w + ": disjoint importance bins")
    prior = row["prior_draws"]
    if prior is not None:
        count(prior, w + ".prior_draws")
    local = nd + ni + count(row["other_draws"], w + ".other_draws")
    budget = (
        "reported_over_cap" if local > CAP or (prior is not None and prior + local > CAP)
        else "reported_within_cap" if prior is not None and flags["complete_nonoverlapping_count_ledger"]
        else "unknown_lifetime"
    )
    rm_g = normal_left_tail(rm_mu, rm_sd)
    wm_g = normal_left_tail(wm_mu, wm_sd)
    return {
        "cohort": row["cohort"], "band": row["risk_band"],
        "pass": modeled_pass, "nd": nd, "dc": dc, "ni": ni,
        "weights": weights, "is_pairs": is_pairs,
        "g": {"rm": rm_g, "wm": wm_g}, "budget": budget,
    }


def count_interval(k, n, alpha, comparisons=1):
    """Chernoff inversion for a fixed independent heterogeneous Bernoulli count.

    This is an interval for its *expected count* (not any individual cell).
    The familywise two-tail error allocation is alpha / comparisons.
    """
    threshold = math.log(2) + math.log(comparisons) - math.log(alpha)
    if k == 0:
        return [0.0, min(float(n), threshold)]

    def divergence(mu):
        if mu <= 0:
            return math.inf
        # log1p is stable near mu=k; k*log(k/mu)+mu-k.
        r = (mu - k) / k
        if r <= -1:
            return math.inf
        return k * (r - math.log1p(r))

    lo, hi = 0.0, float(k)
    for _ in range(100):
        mid = (lo + hi) / 2
        if divergence(mid) > threshold:
            lo = mid
        else:
            hi = mid
    lower = lo  # conservative bracket
    if k == n or divergence(float(n)) <= threshold:
        return [lower, float(n)]
    lo, hi = float(k), float(n)
    for _ in range(100):
        mid = (lo + hi) / 2
        if divergence(mid) > threshold:
            hi = mid
        else:
            lo = mid
    return [lower, hi]


def ess(s, q, n):
    if not s or not q:
        return None
    return min(float(n), (s / math.sqrt(q)) ** 2)


def row_ess_summary(rows, mode):
    values = [ess(*(r["weights"] if mode == "all" else r["is_pairs"][mode]), r["ni"])
              for r in rows]
    known = [e for e in values if e is not None]
    # No cell-level values are emitted. Low ESS is an alert, never a certificate.
    return {"undefined_cells": len(values) - len(known),
            "ess_below_10_cells": sum(e < 10 for e in known),
            "defined_cells": len(known)}


def summarize_group(rows, direct_intervals, is_rse_enabled, alpha, comparisons):
    n = sum(r["nd"] for r in rows)
    out = {
        "cells": len(rows), "direct_draws": n, "importance_draws": sum(r["ni"] for r in rows),
        "reported_lifetime_budget": {key: sum(r["budget"] == key for r in rows)
                                     for key in ("reported_over_cap", "reported_within_cap", "unknown_lifetime")},
        "importance_all_weight_ess": row_ess_summary(rows, "all"),
        "modes": {},
    }
    for mode in MODES:
        k = sum(r["dc"][mode] for r in rows)
        # An IS sample mean uses raw likelihood-ratio weighting, not normalized weights.
        # Draw-weighting reflects the actual direct counts, not equal-cell calibration.
        p_est = [r["is_pairs"][mode][0] / r["ni"] for r in rows]
        predicted = math.fsum(r["nd"] * p for r, p in zip(rows, p_est))
        g_lo = math.fsum(r["nd"] * (r["g"][mode] if mode != "union" else
                                   max(r["g"].values())) for r in rows)
        g_hi = math.fsum(r["nd"] * (r["g"][mode] if mode != "union" else
                                   min(1.0, sum(r["g"].values()))) for r in rows)
        # If n>1 and iid IS is explicitly attested, a large *estimated* RSE is a warning.
        # This is not a confidence interval and small RSE does not verify tail coverage.
        rse_known, rse_high = 0, 0
        if is_rse_enabled:
            for r in rows:
                e = ess(*r["is_pairs"][mode], r["ni"])
                if e is None or r["ni"] <= 1:
                    continue
                relative_se = math.sqrt(max(0.0, (r["ni"] / e - 1) / (r["ni"] - 1)))
                rse_known += 1
                rse_high += relative_se > 0.5
        out["modes"][mode] = {
            "direct_failures": k, "direct_rate": k / n,
            "direct_zero_failure_cells": sum(r["dc"][mode] == 0 for r in rows),
            "is_expected_direct_count_raw": predicted,
            "is_raw_estimate_above_one_cells": sum(p > 1 for p in p_est),
            "direct_over_is": k / predicted if predicted > 0 else None,
            # Without joint dependence information, Gaussian-marginal union
            # is only bounded by Frechet / union bound, not an exact probability.
            "gaussian_expected_count_lower": g_lo,
            "gaussian_expected_count_upper": g_hi,
            "direct_over_gaussian_upper": k / g_hi if g_hi > 0 else None,
            "is_failure_ess": row_ess_summary(rows, mode),
            "iid_is_rse_gt_0_5_cells": rse_high if is_rse_enabled else None,
            "iid_is_rse_defined_cells": rse_known if is_rse_enabled else None,
            "conditional_simultaneous_expected_count_interval":
                count_interval(k, n, alpha, comparisons) if direct_intervals else None,
        }
    return out


def audit(payload, alpha=0.05):
    alpha = num(alpha, "alpha", 0, 1)
    require(0 < alpha < 1, "alpha must be strictly between 0 and 1")
    fields(payload, ("flags", "rows"), "input")
    flags = payload["flags"]
    fields(flags, FLAGS, "flags")
    flags = {f: boolean(flags[f], "flags." + f) for f in FLAGS}
    require(isinstance(payload["rows"], list) and bool(payload["rows"]),
            "input.rows must be nonempty array")
    rows, seen = [], set()
    for i, row in enumerate(payload["rows"]):
        rows.append(validate_row(row, i, seen, flags))
    groups = defaultdict(list)
    for r in rows:
        for condition in ("all", "modeled_pass" if r["pass"] else "modeled_fail"):
            groups[(r["cohort"], r["band"], condition)].append(r)
    direct_intervals = all(flags[k] for k in DIRECT_FLAGS)
    is_rse_enabled = all(flags[k] for k in IS_FLAGS)
    # Simultaneous count intervals over every emitted group and mode; dependence
    # between *overlapping intervals* does not break the Bonferroni allocation.
    comparisons = len(groups) * len(MODES)
    # Reject non-finite aggregates rather than silently writing invalid JSON.
    out = {
        "scope": "MODEL_CONDITIONED_CACHED_DIAGNOSTIC_NOT_CERTIFICATION",
        "privacy": "OWNER_PRIVATE_DERIVED_AGGREGATES_NO_PUBLIC_EXPORT_WITHOUT_AUTHORIZATION",
        "reasoning": {
            "modeled_pass_definition": "supplied legal_geometry flag; RM mean-6SD>=0; WM mean-6SD>=0; median read>=30uA, using supplied frozen moments",
            "reliability_definition": "cached per-draw strict negative read/write margin; union of either failure, not official modeled pass",
            "official_score_or_real_yield": "not inferred",
            "privacy": "small groups/singletons or differencing overlapping groups may reveal design-level aggregates; locally inspect only",
            "population_generalization": "retained cached strata only; no weighting for omitted designs",
            "individual_design_reliability": "not certified, even if zero failures",
            "flags": flags,
            "flags_are_attestations": "not verified by this checker",
            "direct_intervals": ("conditional on stated fixed independent Bernoulli design/tape assumptions; expected pooled count only"
                                 if direct_intervals else "HOLD: no conditional intervals without independent frozen pass/strata and direct draws"),
            "is_rse": ("conditional empirical iid diagnostic, not a confidence guarantee"
                       if is_rse_enabled else "HOLD: no iid IS relative error estimate without frozen supported proposal and independent draws"),
            "budget": "reported counts only; does not adjudicate competition rules or verify full historic ledger",
            "zero_failure_rows": "HOLD for rare-event certification; do not infer probability zero",
            "gaussian_union": "bound from univariate Gaussian moment assumptions; dependence not specified",
        },
        "groups": [{"cohort": c, "risk_band": b, "condition": status,
                    **summarize_group(groups[(c, b, status)], direct_intervals,
                                      is_rse_enabled, alpha, comparisons)}
                   for c, b, status in sorted(groups)],
    }
    # Assert JSON representability even when invoked via API.
    json.dumps(out, allow_nan=False)
    return out


def unique_json_pairs(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, "duplicate JSON object key")
        obj[key] = value
    return obj


def reject_json_constant(value):
    raise ValueError("non-finite JSON constant")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="local private cached JSON receipt")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args(argv)
    try:
        with args.input.open(encoding="utf-8") as f:
            payload = json.load(f, object_pairs_hook=unique_json_pairs, parse_constant=reject_json_constant)
        result = audit(payload, args.alpha)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, TypeError, ArithmeticError, OSError):
        # Never echo input contents, IDs, or local paths into a diagnostic log.
        print("cached audit failed: invalid receipt, numerical range, or inaccessible file", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

