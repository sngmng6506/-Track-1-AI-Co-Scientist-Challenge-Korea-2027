#!/usr/bin/env python3
"""Read-only, retrospective slack arithmetic on unchanged authorized Task4/5 receipts.

Usage: python audit.py /path/to/track1_private > aggregate.json
Never fits a model, simulates another tape, changes candidates or selects submissions.
"""
import json
import math
from pathlib import Path
import argparse
import numpy as np

MODELS = ("B_RBF", "offset_RBF")
SEEDS = 4
F1 = 1.13 * 1.08
F2 = 1 / (.87 * .92)
TARGETS = ("2.05", "2.2", "2.3", "2.4", "2.55")
FACTORS = [1., 1.13, F1, F2, 1.25, 1.3, 1.35]
PRIMARY = ("full_geometry_residual", "upper_marginal_nested_bc_p95_scenario")


def read(base, filename):
    with (base / filename).open() as f:
        return json.load(f)


def close(a, b):
    return np.allclose(a, b, rtol=0, atol=1e-9)


def collapse_logic(leak, delay, refs, tape, ref_tape):
    # Arrays indexed by (same tape, fixed candidate, model), refs by (tape, model).
    assert leak.shape == delay.shape == tape.shape
    assert leak.ndim == 3 and leak.shape[0] == SEEDS and leak.shape[2] == 2
    assert np.isfinite(leak).all() and np.isfinite(delay).all()
    assert np.all(leak > 0) and np.all(delay > 0) and np.all(refs > 0)
    assert np.all(ref_tape[:, 0] == ref_tape[:, 1])
    assert len(set(ref_tape[:, 0])) == SEEDS
    assert np.all(tape == ref_tape[:, None, :])
    return leak.max(axis=2), (100 * (1 - delay / refs[:, None, :])).min(axis=2)


def logic_policy(leak, gain):
    # Robust across two model carriers within a tape, best of a fixed policy,
    # then worst across the 4 archived tapes. Not cross-bank pairing.
    factors = []
    for m in FACTORS:
        ok = m * leak <= 3
        valid_tapes = ok.any(axis=1)
        best = np.where(ok, gain, -np.inf).max(axis=1)
        factors.append({
            "leakage_factor": float(m),
            "feasible_tapes": int(valid_tapes.sum()),
            "fixed_candidates_all_four_tapes": int(ok.all(axis=0).sum()),
            "worst_best_gain_pct": float(best.min()) if valid_tapes.all() else None,
            "best_gain_pct_by_tape": [float(b) if bool(v) else None for b, v in zip(best, valid_tapes)]
        })
    return {
        "candidate_count": int(leak.shape[1]),
        "common_leakage_factor_ceiling_any_candidate_each_tape": float((3 / leak).max(axis=1).min()),
        "common_leakage_factor_ceiling_one_fixed_candidate_all_tapes": float((3 / leak).min(axis=0).max()),
        "scenarios": factors
    }


def logic_ladder(root):
    d = root / "logic_p99_headroom_ladder_20261226"
    ref = read(d, "PRIVATE_REFERENCE.json")["mc"]
    refs = np.array([[ref[m][s]["delay"] for m in MODELS] for s in range(SEEDS)])
    ref_tape = np.array([[ref[m][s]["tape"] for m in MODELS] for s in range(SEEDS)])
    out = {}
    for geo in ("priority", "conservative"):
        labels = ("anchor", *TARGETS)
        # Read all frozen arms; don't infer any new portfolio across geometries.
        arms = [read(d, f"PRIVATE_ARM_{geo}_{a}.json") for a in labels]
        leak = np.array([[[z["mc"][m][s]["leak"] for m in MODELS] for z in arms] for s in range(SEEDS)])
        delay = np.array([[[z["mc"][m][s]["delay"] for m in MODELS] for z in arms] for s in range(SEEDS)])
        tape = np.array([[[z["mc"][m][s]["tape"] for m in MODELS] for z in arms] for s in range(SEEDS)])
        L, G = collapse_logic(leak, delay, refs, tape, ref_tape)
        # Verify published per-arm scalar data and helper passes.
        for i, z in enumerate(arms):
            summary = z["summary"]["mc"]
            assert close(L[:, i].max(), summary["p99_leak_nA"]["max"])
            assert close(G[:, i].min(), summary["reference_relative_speed_reduction_pct"]["min"])
            assert np.sum(leak[:, i, :] <= 3) == 8
            assert not z["summary"]["qmc"]["caps"]["stress"]["all_cap_and_speed_and_support"]
            assert int(np.sum(F1 * leak[:, i, :] <= 3)) == summary["caps"]["factor_plus"]["pass_memberships"]
            assert int(np.sum(F2 * leak[:, i, :] <= 3)) == summary["caps"]["factor_underestimate"]["pass_memberships"]
        arm_aggregates = []
        for i, target in enumerate(labels):
            worst_gain = float(G[:, i].min())
            arm_aggregates.append({
                "target_label": target,
                "max_empirical_leak_nA_over_eight": float(L[:, i].max()),
                "leakage_factor_ceiling_all_eight": float(3 / L[:, i].max()),
                "worst_paired_model_gain_pct": worst_gain,
                # If actual candidate/model delay factor divided by actual reference/model delay
                # factor were at most this number for every row, nonnegative gain follows,
                # equality permitting zero gain. This is only algebra, not a calibrated bound.
                "relative_delay_factor_ceiling_for_nonnegative_gain": 1 / (1 - worst_gain / 100),
                "F1_memberships_passing": int(np.sum(F1 * leak[:, i, :] <= 3)),
                "F2_memberships_passing": int(np.sum(F2 * leak[:, i, :] <= 3))
            })
        out[geo] = {
            "fixed_anchor_alone": logic_policy(L[:, :1], G[:, :1]),
            "retrospective_existing_five_target_set": logic_policy(L[:, 1:], G[:, 1:]),
            "arm_aggregates": arm_aggregates
        }
    # Check representative published figures independently.
    assert close(out["priority"]["fixed_anchor_alone"]["scenarios"][0]["worst_best_gain_pct"], 16.16742861274203)
    assert close(out["priority"]["retrospective_existing_five_target_set"]["scenarios"][0]["worst_best_gain_pct"], 18.29381077264006)
    return out, set(ref_tape[:, 0])


def logic_geometry(root):
    d = root / "logic_raw_portfolio_20261226"
    rec = read(d, "PRIVATE_MC_METRICS.json")
    refs = np.array([[rec[m]["refs"][s]["p99_fo3_ps"] for m in MODELS] for s in range(SEEDS)])
    ref_tape = np.array([[rec[m]["refs"][s]["tape_sha256"] for m in MODELS] for s in range(SEEDS)])
    leak = np.array([[[rec[m]["rows"][s][c]["p99_leak_nA"] for m in MODELS] for c in range(5)] for s in range(SEEDS)])
    delay = np.array([[[rec[m]["rows"][s][c]["p99_fo3_ps"] for m in MODELS] for c in range(5)] for s in range(SEEDS)])
    tape = np.array([[[rec[m]["rows"][s][c]["tape_sha256"] for m in MODELS] for c in range(5)] for s in range(SEEDS)])
    L, G = collapse_logic(leak, delay, refs, tape, ref_tape)
    out = logic_policy(L, G)
    assert read(d, "qmc_aggregate.json")["strict_joint_count"] == 0
    assert [out["scenarios"][i]["fixed_candidates_all_four_tapes"] for i in range(5)] == [5, 5, 3, 1, 1]
    assert close(out["scenarios"][0]["worst_best_gain_pct"], 16.361195893707514)
    return out, set(ref_tape[:, 0])


def safe_num(x):
    return float(x) if math.isfinite(x) else None


def sram_policy(values, sizes, expected):
    # Each summary is [mean-minus-6SD read margin mV, write margin mV, median Iread uA].
    # Worst over the two *preferred primary* scenarios per *same tape and candidate*.
    y = values[:2].min(axis=0)
    naive = values[2]
    assert np.isfinite(y).all()
    margin = y[:, :, :2].min(axis=2)
    current = y[:, :, 2]
    shifts = []
    for di in (0., .5, 1., 2.):
        crit = np.where(current >= 30 + di, margin, -np.inf)
        shifts.append({
            "hypothetical_read_current_loss_uA": di,
            "common_margin_loss_ceiling_any_candidate_each_tape_mV": safe_num(crit.max(axis=1).min()),
            "common_margin_loss_ceiling_one_fixed_candidate_all_tapes_mV": safe_num(crit.min(axis=0).max())
        })
    cases = []
    for dm in (0., 1., 2., 4., 8.):
        for di in (0., 1.):
            ok = (margin >= dm) & (current >= 30 + di)
            best = np.where(ok, sizes, 0).max(axis=1)
            cases.append({
                "hypothetical_common_margin_loss_mV": dm,
                "hypothetical_read_current_loss_uA": di,
                "feasible_tapes": int(ok.any(axis=1).sum()),
                "fixed_candidates_all_four_tapes": int(ok.all(axis=0).sum()),
                "passing_counts_by_tape": ok.sum(axis=1).tolist(),
                "best_area_pct_by_tape_no_pass_zero": best.tolist()
            })
    raw = cases[0]
    assert expected["primary_joint_raw"]["passing_counts"] == raw["passing_counts_by_tape"]
    assert close(expected["primary_joint_raw"]["best_area_pct"], raw["best_area_pct_by_tape_no_pass_zero"])
    assert expected["primary_raw_all8"] == raw["fixed_candidates_all_four_tapes"]
    assert not np.any((naive >= [0., 0., 30.]).all(axis=-1))
    assert not np.any((values >= [8., 8., 31.]).all(-1).all((0, 1)) & (sizes >= 2.5))
    return {"summary_error_ceilings": shifts, "scenarios": cases,
            "naive_raw_all_panel_passes": 0, "original_strict_full_guard_count": 0}


def sram_reserve(root):
    d = root / "sram_pg_reserve_policy_20261226"
    rows = read(d, "PRIVATE_panels.json")
    policy = read(d, "PRIVATE_POLICY_LOCK.json")
    summary = read(d, "public_summary.json")
    # Measured 3 modes x 4 shared tapes x 7 fixed shapes/widths (union).
    # No private candidate IDs or geometry in output.
    modes = (*PRIMARY, "kit_area")
    u = len(policy["union"])
    assert u == 7 and len(rows) == 3 * 4 * u
    x = np.full((3, 4, u, 3), np.nan)
    tape = np.empty((3, 4, u), object)
    seen = set()
    for row in rows:
        assert row["valid"]
        ix = modes.index(row["mode"]), row["seed_index"], row["union_slot"]
        assert ix not in seen
        seen.add(ix)
        x[ix] = row["metrics"]
        tape[ix] = row["tape"]
    assert np.isfinite(x).all()
    assert np.all(tape == tape[0, :, 0][None, :, None])
    assert len(set(tape[0, :, 0])) == 4
    out = {}
    for p, ids in policy["memberships"].items():
        assert len(ids) == 5 and len(set(ids)) == 5
        shapes = [policy["union"][i]["cell"] for i in ids]
        assert len(set(shapes)) == 5
        sizes = 100 * np.array([policy["union"][i]["saving"] for i in ids])
        out[p] = sram_policy(x[:, :, ids], sizes, summary["policies"][p])
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private_root", type=Path)
    root = p.parse_args().private_root
    ladder, bank_j = logic_ladder(root)
    fixed, bank_k = logic_geometry(root)
    assert bank_j.isdisjoint(bank_k)
    sram = sram_reserve(root)
    result = {
        "scope": "retrospective arithmetic on existing separate fixed simulator-model banks; no new draws, candidates, fitting, adoption, estimates of hidden score or physical probability",
        "logic": {"H4j": ladder, "H4k": fixed, "tape_banks_disjoint": True},
        "sram": {"H5h": sram},
        "verification": {"original_record_counts_and_primary_raw_results_checked": True,
                         "common_tape_within_bank_checked": True,
                         "old_strict_guard_unchanged": True},
        "experimental_calls": 0
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
