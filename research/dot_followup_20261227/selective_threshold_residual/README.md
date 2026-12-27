# Selective bounded residual wrapper

Generic inference-only demonstration inspired by physics-structured latent models. The frozen caller-supplied model emits an N × K matrix with a positive linear-voltage threshold component. Optional caller-supplied residual logits (or a synthetic Fourier affine example) correct that one coordinate via a signed tanh bound, leaving all other columns bitwise identical. The explicit domain and voltage limits are caller decisions and this contract rejects out-of-domain inputs rather than silently clipping them. The wrapper does not fit models, call the competition simulator, generate labels, or imply physical leakage/yield guarantees. It is a generic demonstrator, not the actual private trained network or its log-coordinate implementation.

Tests use only artificial arrays:

```
python -m unittest -v test_selective_vt0
```

No actual device inputs, model coefficients, checkpoints, or derived competition results are included. The actual owner-private experiment uses its corresponding frozen decoder and support-free learned head.
