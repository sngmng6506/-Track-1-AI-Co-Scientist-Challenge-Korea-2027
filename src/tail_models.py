"""Generic mathematical surrogate utilities; does not load or evaluate a contest dataset."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta, binom

def component_logsum(z, f0, gradients, hessians=None):
    """Compute log of sum of positive component currents, with optional quadratic log-head."""
    z = np.asarray(z, dtype=float)
    g = np.asarray(gradients, dtype=float)
    f = np.asarray(f0, dtype=float) + z @ g.T
    if hessians is not None:
        f = f + 0.5 * np.einsum("...i,kij,...j->...k",z,np.asarray(hessians),z)
    return logsumexp(f,axis=-1)

def exceedance_upper(k, n, alpha=0.0125):
    """One-sided exact binomial upper limit; probability model assumes independent trials."""
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("Invalid binomial arguments")
    return 1.0 if k == n else float(beta.ppf(1-alpha,k+1,n-k))

def pass_probability(p, n=1000, max_exceed=3):
    """Power of a fixed count-based acceptance rule under assumed true event probability."""
    return float(binom.cdf(max_exceed,n,p))
