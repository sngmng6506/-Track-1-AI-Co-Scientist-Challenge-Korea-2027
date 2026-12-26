"""Static audit of the public H9 table, no semiconductor data or circuit calls."""
import json
from math import log, exp, sqrt
from scipy.optimize import brentq
from scipy.stats import norm

ROWS = [
    ("space", "1e-6", 16974, 110, 115.9, 38.7),
    ("space", "1e-5", 33711, 2211, 2206.7, 946.6),
    ("space", "1e-4", 11674, 7527, 7547.3, 4071.2),
    ("space", "1e-3", 4752, 29313, 29393.2, 19917.2),
    ("space", "1e-2", 6350, 379418, 379367.7, 341819.9),
    ("boundary", "1e-7", 8318, 8, 5.6, 0.0),
    ("boundary", "1e-6", 16540, 108, 94.2, 0.3),
    ("boundary", "1e-5", 18365, 989, 990.8, 8.2),
    ("boundary", "1e-4", 6450, 2653, 2716.9, 26.0),
]
def run():
    rows = []
    for scope, risk_bin, n, observed, predicted, gaussian in ROWS:
        # Conditional independent Bernoulli counts may have heterogeneous p.
        # Chernoff inversion with Bonferroni over both tails and all nine cells.
        # Does NOT account for estimated IS means or outcome-dependent retention.
        d = log(2*len(ROWS)/.05)
        def f(mu):
            return observed*log(observed/mu)-observed+mu-d
        lo = brentq(f, 1e-15, float(observed))
        hi = brentq(f, float(observed), observed + 10*d + 10*(observed*d)**.5)
        rows.append(dict(scope=scope, risk_bin=risk_bin, cells=n, direct_count=observed,
                         is_expected_count=predicted, gaussian_expected_rounded=gaussian,
                         count_over_is=observed/predicted,
                         count_over_gaussian=observed/gaussian if gaussian else None,
                         conditional_bernoulli_simultaneous_mean95=[float(lo),float(hi)],
                         conditional_bernoulli_mean_over_is95=[float(lo/predicted),float(hi/predicted)]))
    totals={}
    for scope in ("space","boundary"):
        subset=[r for r in rows if r["scope"]==scope]
        totals[scope]={k:sum(r[k] for r in subset) for k in
                       ("cells","direct_count","is_expected_count","gaussian_expected_rounded")}
    assert totals["space"]["cells"]==73461
    assert totals["boundary"]["cells"]+22==49695
    assert 73461+49695==123156
    big=[r["count_over_is"] for r in rows if r["direct_count"]>100]
    return dict(public_source_commit="3e16ac728b5128f9551cfbd7ebd1d987a9e25176",
       rows=rows,totals=totals,observed_over_is_range_counts_gt100=[min(big),max(big)],
       rounded_0p3_gaussian_ratio_range_if_nearest_tenth=[108/.35,108/.25],
       conditional_retained_membership_draw_upper=123156*2000,
       conditional_400_is_each=123156*400,
       conditional_direct_upper_before_finite_diff=123156*(2000-400),
       if_all_boundary_cells_pass_same_moments_upper_gaussian_count={
           r["risk_bin"]: float(r["cells"]*2000*norm.sf(6))
           for r in rows if r["scope"]=="boundary"},
       illustrative_same_shape_laplace_ratio={
           str(z): float(.5*exp(-sqrt(2)*z)/norm.sf(z)) for z in (2,4,5)},
       additional_model_evaluations=0)
if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
