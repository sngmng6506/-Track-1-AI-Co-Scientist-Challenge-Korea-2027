"""One SRAM write failure measured with two rulers, on a textbook transistor model.

No contest dataset, formula, coefficient or design is used: the current law is the textbook EKV interpolation and every
number below is a round illustrative value. The point is a property of the measurement, not of any particular cell.

Ruler 1, inside the cell: flip voltage of the opposite inverter minus the voltage of the node being written.
Ruler 2, at the bit line: highest bit-line voltage at which the cell still flips.
Both compare the pass-gate current with the pull-up current at the flip voltage, so they have the same sign in every sample:
the failures are the same. Their mean / standard deviation is not.
"""
import numpy as np

PHI_T = 0.02585


def ekv_current(beta, vt, n, vg, vd, vs=0.0):
    """Textbook EKV drain current (bulk at 0 V); for a pFET pass voltages measured from its supply."""
    pinch = (vg - vt) / n
    f = lambda v: np.logaddexp(0.0, (pinch - v) / (2 * PHI_T)) ** 2
    return 2 * n * beta * PHI_T ** 2 * (f(vs) - f(vd))


def _root(rising, lo, hi, steps=44):
    """Bisection for a function that rises through zero between lo and hi."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        up = rising(mid) > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return 0.5 * (lo + hi)


def write_margins(vt, beta, vdd=0.65, n=1.25):
    """Margin inside the cell and margin at the bit line [V].

    vt, beta: arrays of shape (4, samples) for pass gate, pull-up, opposite pull-down, opposite pull-up."""
    vt, beta = np.asarray(vt, float), np.asarray(beta, float)
    zero, full = np.zeros(vt.shape[1]), np.full(vt.shape[1], float(vdd))
    flip = _root(lambda v: ekv_current(beta[2], vt[2], n, v, v) - ekv_current(beta[3], vt[3], n, vdd - v, vdd - v), zero, full)
    node = _root(lambda v: ekv_current(beta[0], vt[0], n, vdd, v) - ekv_current(beta[1], vt[1], n, vdd, vdd - v), zero, full)
    needed = ekv_current(beta[1], vt[1], n, vdd, vdd - flip)
    bit_line = _root(lambda b: needed - ekv_current(beta[0], vt[0], n, vdd, flip, b), full - 2 * vdd, flip)
    return flip - node, bit_line


def random_cells(samples, seed, vt=(0.35, 0.35, 0.35, 0.35), beta=(2.4, 1.0, 2.0, 1.0), sigma_vt=0.028, sigma_beta=0.05):
    """Independent normal threshold shifts and log-normal current factors for the four transistors."""
    z = np.random.default_rng(seed).standard_normal((2, 4, samples))
    return np.array(vt)[:, None] + sigma_vt * z[0], np.array(beta)[:, None] * np.exp(sigma_beta * z[1])


def sigma_level(margin):
    """What a 'mean - k sigma' rule reads from a sample: the largest k that still passes."""
    margin = np.asarray(margin, float)
    return float(margin.mean() / margin.std())


if __name__ == "__main__":
    from scipy.stats import norm
    for shift in (0.024, 0.028, 0.032):
        inside, bit_line = write_margins(*random_cells(400_000, 1, sigma_vt=shift))
        failed = int((inside < 0).sum())
        print(f"threshold spread {1e3 * shift:.0f} mV: {failed} of {inside.size} cells fail = {-norm.ppf(failed / inside.size):.2f} sigma; "
              f"read inside the cell {sigma_level(inside):.2f}, read at the bit line {sigma_level(bit_line):.2f}")
