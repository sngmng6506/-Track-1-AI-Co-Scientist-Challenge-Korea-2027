# WAC proxy validation reproduction
Use authorized local starterkit from the existing project layout. No raw kit, predictions, fitted parameters, or private archives are included. Each script writes its local result; public summaries deliberately omit some cells/weights. To regenerate full internal fingerprints, first run these prior scripts in order:
- wac_depth_hold/wac_depth.py (full depth aggregate)
- wac_endpoint_physical/wac_endpoint_projection.py (full endpoint aggregate)
- wac_restricted/wac_restricted.py (full anchor/restricted aggregate; uses nominal model training)
- wac_secants/wac_secants.py (near-matched pairs; optional output, imported match routine)
Then run:
- wac_component_hold/wac_component.py, followed by wac_aggregate_projection/wac_aggregate_projection.py
- wac_mechanistic/mechanistic.py, wac_separable/wac_separable.py, wac_proxy_attribution/wac_proxy_attribution.py
- wac_proxy_rank/wac_proxy_rank.py, followed by wac_score_head/wac_score_head.py
- wac_ref_sensitivity/wac_ref_sensitivity.py, wac_agreement_gate/wac_agreement_gate.py
Run paths under dot_followup_20261225 with existing project/kit layout documented in its README. Python 3.12, NumPy/SciPy/pandas/scikit-learn; single-thread BLAS fixed in source. Exact local data-dependent aggregate reproduction does not imply identical timings across hosts. None of these scripts obtains actual complementary FO3 truth. A local user with the supplied kit may run them; output with fitted mechanistic coefficients stays private. Do not substitute public summary JSON for an internal full aggregate expected by a downstream source.
