"""Synthetic arithmetic only: role-shared nominal prediction-error envelopes."""
import numpy as np

def union_radius(center, centers, radii):
    """Symmetric full-center envelope of a collection of model-specific boxes."""
    c=np.asarray(center); cs=np.asarray(centers); rs=np.asarray(radii)
    if cs.shape != rs.shape or cs.shape[1:] != c.shape:
        raise ValueError("consistent boxes required")
    if not (np.isfinite(cs).all() and np.isfinite(rs).all() and (rs>=0).all()):
        raise ValueError("finite nonnegative radii required")
    return np.max(np.abs(cs-c)+rs,axis=0)

def shared_linearized_radius(jac, group, radii):
    """Worst linear perturbation over group-wise boxes; not nonlinear certification."""
    j=np.asarray(jac); g=np.asarray(group); r=np.asarray(radii)
    if j.ndim!=3 or g.shape!=(j.shape[1],) or r.shape!=(len(set(g)),j.shape[2]) or set(g)!=set(range(len(r))):
        raise ValueError("objective x role x parameter and one box per group required")
    if not (np.isfinite(j).all() and np.isfinite(r).all() and (r>=0).all()):
        raise ValueError("finite Jacobian and nonnegative radii required")
    total=np.zeros(j.shape[0])
    for k in range(len(r)):
        total+=np.abs(j[:,g==k,:].sum(axis=1))@r[k]
    return total

def test():
    c=np.array([0.,0.])
    cs=np.array([[.1,-.2],[-.3,.4]])
    rs=np.array([[.2,.1],[.05,.15]])
    r=union_radius(c,cs,rs)
    assert np.all(cs-rs>=c-r) and np.all(cs+rs<=c+r)
    j=np.array([[[1.,2.],[-1.,-2.],[3.,1.]],
                [[1.,1.],[1.,1.],[-2.,-1.]]])
    gr=np.array([0,0,1]); rr=np.array([[.5,.5],[.25,.25]])
    width=shared_linearized_radius(j,gr,rr)
    assert np.allclose(width,[1.,2.75])
    # Separate model error for each role would not cancel the first pair;
    # this says nothing about independent manufacturing process perturbations.
    independent=np.sum(np.abs(j)*rr[gr][None,:,:],axis=(1,2))
    assert np.all(width<=independent)
    print("box containment and shared-role linearized support PASS")

if __name__=="__main__":
    test()
