"""Signed one-column residual for a frozen compact latent predictor.

This utility changes only a positive threshold voltage in linear volts.
It neither fits a model nor evaluates a circuit. It does not establish
leakage, yield, or other physical guarantees.
"""
import numpy as np


def _real(a, name):
    a = np.asarray(a)
    if a.dtype.kind not in "fiu" or a.dtype.itemsize > 8:
        raise ValueError(f"{name}: expected a real numeric array")
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: nonfinite values")
    return a


def selective_vt0(predictor, x, polarity, *, lo, hi, vt0_bounds,
                  vt0_col=0, fraction=1.0, head=None, omega=None,
                  weight=None, bias=None, cap=None):
    """Return a copy of predictor(X, p)'s N×K floating latent array.

    X: finite nonempty N×8 normalized inputs, within inclusive lo/hi
    (scalar or length 8). p: 'n'/'p' or length N thereof. Predictors
    receive float64 X and length-N Unicode labels. Vt0 column stores
    positive linear volts, never log Vt0.

    Supply either head(X,p)->N finite logits, or omega (M×8, M>=1),
    weight (2×2M), bias (length 2), using phi=[sin(X@omega.T),
    cos(X@omega.T)] and polarity-specific affine logits. Either requires
    a nonnegative scalar/length-2 cap in volts, row order n,p.

    With 0<lower<upper=vt0_bounds and fraction in [0,1], add
        tanh(logit)*min(cap[p], fraction*min(Vt0-lower,upper-Vt0))
    to Vt0 only. Endpoints are inclusive. Float rounding is corrected
    toward the original if necessary. All other columns and output dtype
    are identical. No head arguments means copied identity.
    """
    x = _real(x, "x")
    if x.ndim != 2 or x.shape[1] != 8 or len(x) == 0:
        raise ValueError("x must be nonempty N×8")
    lo, hi = _real(lo, "lo"), _real(hi, "hi")
    if lo.shape not in ((), (8,)) or hi.shape not in ((), (8,)):
        raise ValueError("lo/hi must be scalar or length 8")
    if np.any(lo > hi) or np.any(x < lo) or np.any(x > hi):
        raise ValueError("unordered domain or out-of-domain feature")
    p = np.asarray(polarity, dtype=object)
    if p.ndim == 0:
        p = np.repeat(p, len(x))
    if p.shape != (len(x),) or not all(
            isinstance(q, str) and q in ("n", "p") for q in p):
        raise ValueError("polarity must be 'n'/'p', scalar or length N")
    p = p.astype("U1")
    row = (p == "p").astype(np.intp)
    if isinstance(vt0_col, (bool, np.bool_)) or not isinstance(
            vt0_col, (int, np.integer)) or vt0_col < 0:
        raise ValueError("vt0_col must be a nonnegative integer")
    bounds = _real(vt0_bounds, "vt0_bounds")
    if bounds.shape != (2,) or not 0 < bounds[0] < bounds[1]:
        raise ValueError("vt0_bounds must satisfy 0 < lower < upper")
    f = _real(fraction, "fraction")
    if f.shape != () or not 0 <= f <= 1:
        raise ValueError("fraction must be scalar in [0,1]")

    fourier = [q is not None for q in (omega, weight, bias)]
    if head is not None:
        if not callable(head) or any(fourier):
            raise ValueError("head must be callable and exclusive of Fourier parameters")
    elif any(fourier) and not all(fourier):
        raise ValueError("supply all Fourier parameters or none")
    enabled = head is not None or all(fourier)
    if enabled != (cap is not None):
        raise ValueError("cap is required if and only if a head is supplied")
    if enabled:
        cap = _real(cap, "cap")
        if cap.shape not in ((), (2,)) or np.any(cap < 0):
            raise ValueError("cap must be nonnegative scalar or length 2")
        cap = np.broadcast_to(cap, (2,))[row]
    if all(fourier):
        omega, weight, bias = (_real(q, name) for q, name in zip(
            (omega, weight, bias), ("omega", "weight", "bias")))
        if omega.ndim != 2 or omega.shape[1] != 8 or len(omega) == 0:
            raise ValueError("omega must be nonempty M×8")
        if weight.shape != (2, 2*len(omega)) or bias.shape != (2,):
            raise ValueError("bad weight or bias shape")

    raw = np.asarray(predictor(x.copy(), p.copy()))
    if (raw.dtype.kind != "f" or raw.dtype.itemsize > 8 or
            raw.ndim != 2 or raw.shape[0] != len(x) or
            vt0_col >= raw.shape[1] or not np.isfinite(raw).all()):
        raise ValueError("predictor must return a finite floating N×K array")
    out = raw.copy()
    v = raw[:, vt0_col].astype(np.float64)
    if np.any((v < bounds[0]) | (v > bounds[1])):
        raise ValueError("original Vt0 outside bounds")
    if not enabled:
        return out

    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            if head is not None:
                logits = _real(head(x.copy(), p.copy()), "head logits")
                if logits.shape != (len(x),):
                    raise ValueError("head must return a length-N vector")
            else:
                a = x @ omega.T
                if not np.isfinite(a).all():
                    raise ValueError("nonfinite Fourier phase")
                phi = np.concatenate((np.sin(a), np.cos(a)), axis=1)
                logits = np.sum(phi * weight[row], axis=1) + bias[row]
                if not np.isfinite(logits).all():
                    raise ValueError("nonfinite Fourier logits")
            lower = float(bounds[0])
            upper = min(float(bounds[1]), float(np.finfo(raw.dtype).max))
            limit = np.minimum(cap, f*np.minimum(v-lower, upper-v))
            new = (v + limit*np.tanh(logits)).astype(raw.dtype)
            nv = new.astype(np.float64)
            # Correct representable rounding that crossed a cap or bound.
            bad = (np.abs(nv-v) > limit) | (nv < lower) | (nv > upper)
            new[bad] = np.nextafter(new[bad], raw[bad, vt0_col])
            nv = new.astype(np.float64)
            if (not np.isfinite(new).all() or np.any(nv < lower) or
                    np.any(nv > upper) or np.any(np.abs(nv-v) > limit)):
                raise ValueError("rounded correction violates its domain")
    except FloatingPointError as exc:
        raise ValueError("residual arithmetic overflow") from exc
    out[:, vt0_col] = new
    return out
