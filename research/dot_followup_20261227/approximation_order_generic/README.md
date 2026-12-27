# Generic approximation-order and Gaussian-moment diagnostics

These are **synthetic arithmetic fixtures**, not device data or an official
score. The guarded Padé implementation forms a rational approximant from
the same truncated series and rejects ill-conditioned fits, poles or
near-poles on the interval [0, 1]. It falls back to the same-budget Taylor
polynomial. The segment guard cannot certify moments on the whole Gaussian
support.

The second script compares local Taylor moments, a degree-4 Hermite
projection estimated from 17 Gauss–Hermite nodes, and direct 17/33-node
Gauss–Hermite integration. Both smooth and strongly curved bounded synthetic
functions have a known single active Gaussian coordinate. The reference is
adaptive numerical integration with independent GH256 and GH512 confirmation.
The absolute error in mean minus six standard deviations is:

| Generic function | Taylor2 | Taylor4 | PCE4 (17 nodes) | direct GH17 | direct GH33 |
|---|---:|---:|---:|---:|---:|
| Implicit smooth cubic | 0.0036823 | 0.0653021 | 8.6514e-5 | 1.2546e-6 | 5.2248e-9 |
| Bounded rational | 2.1856207 | 4.2924765 | 0.0212711 | 0.0011362 | 9.6780e-6 |

Higher local Taylor degree can worsen a distributional moment. A single
small increment is not a truncation certificate (odd terms can vanish).
A global Hermite projection can improve weighted approximation, but truncating
it may omit variance. Direct quadrature is accurate in these 1D examples,
at a cost of displaced function calls; a tensor rule scales exponentially
with dimension. Do not infer high-dimensional circuit accuracy from this
test. Choosing higher order must consider accuracy, actual preparation and
evaluation time, and the stability of the downstream constraint decision,
not only term count.

Run: `python guarded_pade.py` and `python gaussian_moment_projection.py`.
No private files, model checkpoints, candidate coordinates, raw labels, or
process sampling are required. No new circuit evaluation was performed.

References: NIST DLMF §3.11 (Padé approximation), Xiu and Karniadakis
(2002), DOI 10.1137/S1064827501387826 (Wiener–Askey polynomial chaos).
