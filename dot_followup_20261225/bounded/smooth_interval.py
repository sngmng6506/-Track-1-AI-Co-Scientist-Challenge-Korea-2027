"""Training-time smooth physical interval reparameterization, not post-fit clipping."""
import numpy as np
TAU=.1
def encode(y,L,H):
    y,L,H=np.broadcast_arrays(np.asarray(y,float),np.asarray(L,float),np.asarray(H,float))
    if not (np.isfinite(y).all() and np.isfinite(L).all() and np.isfinite(H).all() and np.all(L<y) and np.all(y<H)):
        raise ValueError("observed training log Ioff not strictly inside physical bracket")
    a=(y-L)/TAU;b=(H-y)/TAU
    latent=y+TAU*(np.log(-np.expm1(-a))-np.log(-np.expm1(-b)))
    if not np.isfinite(latent).all():raise ValueError("nonfinite latent")
    return latent
def decode_smooth(z,L,H):
    z,L,H=np.broadcast_arrays(np.asarray(z,float),np.asarray(L,float),np.asarray(H,float))
    if not (np.isfinite(z).all() and np.isfinite(L).all() and np.isfinite(H).all() and np.all(L<H)):raise ValueError("invalid interval")
    # Stable forms relative to nearer endpoint, avoiding cancellation in deep tails.
    lo=L+TAU*(np.logaddexp(0,(z-L)/TAU)-np.logaddexp(0,(z-H)/TAU))
    hi=H-TAU*(np.logaddexp(0,(H-z)/TAU)-np.logaddexp(0,(L-z)/TAU))
    y=np.where(z<(L+H)/2,lo,hi)
    if not (np.isfinite(y).all() and np.all(L<y) and np.all(y<H)):raise ValueError("floating-point saturation; no clipping")
    return y
def bounds(cp,ids,VDD):
    d=dict(cp);d['Vt0']=np.full(np.asarray(cp['Vt0']).shape,2.0);il=np.asarray(ids(d,0.,VDD),float)
    d['Vt0']=np.full(np.asarray(cp['Vt0']).shape,1e-9);ih=np.asarray(ids(d,0.,VDD),float)
    if not (np.isfinite(il).all() and np.isfinite(ih).all() and np.all(il>0) and np.all(ih>il)):raise ValueError("invalid physical interval")
    return np.log10(il),np.log10(ih)
