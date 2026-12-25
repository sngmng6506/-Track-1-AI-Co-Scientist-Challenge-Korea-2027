"""Predefined normalized fraction logistic variant. No endpoint clipping."""
import numpy as np
from scipy.special import expit
from smooth_interval import bounds
def encode(y,L,H):
    q=(y-L)/(H-L)
    if not (np.isfinite(q).all() and np.all(L<y) and np.all(y<H) and np.all(q>0) and np.all(q<1)):raise ValueError('invalid train interval')
    return np.log(q)-np.log1p(-q)
def decode_smooth(z,L,H):
    q=expit(z);y=L+q*(H-L)
    if not (np.isfinite(z).all() and np.isfinite(y).all() and np.all(q>0) and np.all(q<1) and np.all(L<y) and np.all(y<H)):raise ValueError('invalid logistic held interval')
    return y
