# Reproduce threshold-offset and fixed transfer checks
Use authorized local starterkit and existing folder structure documented under dot_followup_20261225/README.md. Run earlier sources to regenerate required full local aggregates (public compact summaries are not interchangeable), including bounded/smooth_n,p outputs and vth_stress before latent_kernel, latent_kernel and two_axis and spacer before extended offset, and task1_oof before offset OOF. Commands are relative to dot_followup_20261225:
- task1_oof/task1_oof.py and compactnet_oof.py; then task1_vt_offset_oof/vt_offset_oof.py
- latent_kernel_spacer/spacer_boundary.py; task1_vt_offset/vt_offset.py; task1_vt_offset_repro/vt_offset_repro.py
- task1_support_gate/support_gate.py; latent_calibrated_gate/calibrated_gate.py; task1_dual_endpoint/task1_dual_endpoint.py; task1_cgg_anchor/cgg_anchor.py; task1_vt_direct/vt_direct.py; task1_midbias/midbias.py (check actual filename in folder); task1_anisotropic/anisotropic.py then task1_anisotropic/oof.py
- task1_bias_diagnostics/bias_diagnostics.py before task1_leakage_ceiling/leakage_ceiling.py
- task1_vt_offset/offset_adapter_check.py; offset_checkpoint_export.py only for private checkpoint and CSV. No checkpoint/CSV/ZIP in public repo.
- task2_vt_offset/task2_offset_replay.py and tsh_precision_offset.py; vt_offset_task3/vt_offset_task3.py requires prior full latent_kernel_local aggregate.
- vt_offset_transfer/fixed_six.py and offset_proposal_q4096/replay_offset.py require the previous private frozen points/proposal source outputs and locked B/RBF lineage; these are not automatically present in public repo.
- vt_offset_sram/vt_offset_sram.py uses earlier full locked SRAM/hybrid aggregates and original stencil; both AVT modes as specified in its lock.
- wac_offset_transfer/wac_offset_transfer.py requires existing wac_restricted full aggregate.
All reported timing is hardware-dependent; outputs generated privately. Public summaries exclude raw data, row-level predictions, candidate coordinates and fitted weights. No simulator/hidden labels are included or queried.
