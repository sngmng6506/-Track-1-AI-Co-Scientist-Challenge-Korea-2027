"""Synthetic-only reference for correlated prediction-error propagation.

Not a process-variation model, nor a Gaussian-process posterior.
No device data, model parameters or empirical results included.
"""
import numpy as np

def shrink_correlation(residuals, shrinkage=0.5):
    u = np.asarray(residuals, dtype=float)
    if u.ndim != 2 or len(u) < 2 or not np.isfinite(u).all():
        raise ValueError("finite scale-fit residual matrix required")
    if not 0 < shrinkage <= 1:
        raise ValueError("shrinkage in (0,1]")
    v = u - u.mean(axis=0)
    norm = np.linalg.norm(v, axis=0)
    active = norm > 1e-12
    c = np.zeros((u.shape[1], u.shape[1]))
    r = v[:, active] / norm[active]
    c[np.ix_(active, active)] = r.T @ r
    np.fill_diagonal(c, 1)
    return (1-shrinkage)*c + shrinkage*np.eye(u.shape[1])

def propagate(jacobian, scale, correlation):
    j, s, r = map(np.asarray, (jacobian, scale, correlation))
    g = j * s[..., None, :]
    v = np.einsum("...ij,jk,...ik->...i", g, r, g)
    if (v < -1e-12).any():
        raise ValueError("negative variance: invalid covariance")
    return np.sqrt(np.maximum(v, 0))

def test():
    j = np.array([[[1., 1.],[1., -1.]]])
    s = np.ones((1,2))
    for rho, expected in [(0., [2., 2.]), (.9, [3.8, .2]), (-.9, [.2,3.8])]:
        r = np.array([[1.,rho],[rho,1.]])
        assert np.allclose(propagate(j,s,r)**2, [expected])
    rng = np.random.default_rng(97)
    e = rng.normal(size=(120,7))
    e[:,1] += e[:,0]
    e[:,6] = 0. # inactive axis must not invalidate PSD
    r = shrink_correlation(e)
    assert np.allclose(r,r.T) and np.allclose(r.diagonal(),1)
    assert np.linalg.eigvalsh(r).min() >= .5-1e-12
    j = rng.normal(size=(20,3,7)); s = np.exp(rng.normal(size=(20,7)))
    g = j*s[:,None,:]
    assert np.allclose(propagate(j,s,np.eye(7)),np.linalg.norm(g,axis=-1))
    assert np.allclose(propagate(j,s,r)**2,
                       np.array([np.diag(a@r@a.T) for a in g]))
    print("covariance sign, zero-axis, PSD, identity and dense parity PASS")

if __name__ == "__main__":
    test()
