"""Confirm the Task5 slot proposal with the supplied circuit helper. Needs the private workspace.

NOT executed in this repository: it requires the starter kit, the frozen offset_RBF checkpoint and the
frozen SRAM rows. Its logic is covered by tests/test_sram_slot_value.py with a stand-in helper.

Run from the workspace root, after copying this folder below track1_private/:
    python track1_private/sram_slot_value_20261226/confirm_private.py --root track1_private

Each scenario draws one Monte Carlo seed and one (n, p) variation coefficient from its published
bootstrap distribution, and evaluates every row on that same scenario. Finished calls are appended to
PRIVATE_calls.jsonl, so an interrupted run continues with the same plan.
"""
import argparse
import copy
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENARIOS = 64
SEEDS = tuple(range(2026122701, 2026122701 + SCENARIOS))
AVT_SEED = 2026122700
# sram_avt_uncertainty: bias-corrected nested bootstrap of the geometry-residual fit, V*um
AVT = {"n": (1.0149966527838707e-3, 0.027118949104472326e-3), "p": (1.1250525051256204e-3, 0.028903285443754142e-3)}
RAW = np.array([0.0, 0.0, 30.0])            # RM6 mV, WM6 mV, median read uA
MIN_GAIN_PCT = 0.10
BIAS_CHECK_MV = (0.0, 3.0, 5.0, 10.0)
DEV = OLD = ROWS = None


def avt_draws():
    z = np.random.default_rng(AVT_SEED).standard_normal((SCENARIOS, 2))
    return [{p: AVT[p][0] + AVT[p][1] * z[j, i] for i, p in enumerate("np")} for j in range(SCENARIOS)]


def plan(current):
    """Rows (cell, saving, pull-down cut in nm) derived from the frozen current portfolio by rule."""
    def level(saving):
        return [r for r in current if abs(r["saving"] - saving) < 1e-12]

    if len(current) != 5 or [len(level(s)) for s in (0.0125, 0.015, 0.0175, 0.02)] != [1, 2, 1, 1]:
        raise ValueError("frozen portfolio is not 1.25/1.5/1.5/1.75/2.0")
    lead = level(0.02)[0]["cell"]
    if level(0.0125)[0]["cell"] != lead:
        raise ValueError("1.25% and 2.0% rows no longer share the lead geometry; the proposal does not apply")
    keep = max(level(0.015), key=lambda r: (r["minimum_primary_margin_mV"], -r["cell"]))
    row = lambda r: (int(r["cell"]), float(r["saving"]), 0.0)
    policies = {
        "current": [row(r) for r in current],
        "proposal": [row(level(0.0125)[0]), row(keep), row(level(0.02)[0]), (lead, 0.0225, 0.0), (lead, 0.025, 0.0)],
    }
    explore = [(lead, 0.0225, 5.0), (lead, 0.025, 5.0), (lead, 0.0275, 0.0), (lead, 0.0275, 5.0)]
    rows = list(dict.fromkeys(policies["current"] + policies["proposal"] + explore))
    return policies, explore, rows


def widths(dev, row):
    """(W_PU, W_PD, W_PG): the frozen library row, or its area rule extended below the smallest width."""
    cell, saving, cut = row
    archived = [a for a, s in enumerate(dev.SAVINGS) if abs(s - saving) < 1e-12]
    if archived:
        pg, pd, pu = (float(v) for v in dev.W[archived[0], cell][:3])
    else:
        ref, spacing, pu = dev.SPEC["reference_sram"], 1.5 * dev.S_SP, float(dev.W[0, cell][2])
        pg = (ref["W_PU"] + max(ref["W_PD"], ref["W_PG"]) + spacing) * (1 - saving) - pu - spacing
        pd = min(float(dev.W[0, cell][1]), pg)
    return pu, pd - cut, pg


def check_rows(dev, old, rows):
    low, high = old.BOUNDS["W"]
    for row in rows:
        w = widths(dev, row)
        if not all(low <= v <= high for v in w):
            raise ValueError(f"illegal width for saving {row[1]} cut {row[2]}")
        if abs(1 - old.sram_area(*w) / old.A0 - row[1]) > 1e-12:
            raise ValueError("area saving mismatch")


def evaluate(job):
    j, k = job
    cell = ROWS[k][0]
    model = copy.copy(DEV.MODEL)
    model.avt_mode, model.avt = "bootstrap_draw", avt_draws()[j]
    audit = OLD.Audit(model)
    design = dict(zip(OLD.DEV_KEYS, DEV.X["geometry"][cell].tolist()))
    out = OLD.sram_mc(audit, design, *widths(DEV, ROWS[k]), OLD.NMC, np.random.default_rng(SEEDS[j]))
    if audit.n != 5 or not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("invalid helper output")
    metrics = [1e3 * OLD.mean_minus_6sigma(out["rm"]), 1e3 * OLD.mean_minus_6sigma(out["wm"]), 1e6 * np.median(out["iread"])]
    return dict(scenario=j, row=k, metrics=[float(v) for v in metrics], tape=audit.h.hexdigest())


def summarise(metrics, rows, policies, explore, prediction=None):
    """metrics: (scenario, row, [RM6, WM6, read]). Returns only aggregates that are safe to publish."""
    index = {r: i for i, r in enumerate(rows)}
    saving = 100 * np.array([r[1] for r in rows])

    def best(name, loss=0.0):
        members = [index[r] for r in policies[name]]
        ok = (metrics[:, members] - [loss, loss, 0.0] >= RAW).all(axis=2)
        return np.where(ok, saving[members], 0.0).max(axis=1)

    now, new = best("current"), best("proposal")
    change = new - now
    error = float(change.std(ddof=1) / np.sqrt(len(change)))
    rate = (metrics >= RAW).all(axis=2).mean(axis=0)
    adopt = change.mean() >= MIN_GAIN_PCT and change.mean() > 2 * error and (new == 0).sum() <= (now == 0).sum() + 1
    out = dict(
        scenarios=len(metrics),
        mean_best_pct=dict(current=float(now.mean()), proposal=float(new.mean())),
        paired_gain_pct_points=float(change.mean()), paired_gain_standard_error=error,
        scenarios_without_a_pass=dict(current=int((now == 0).sum()), proposal=int((new == 0).sum())),
        gain_if_margins_are_lower={f"{b:g}mV": float((best("proposal", b) - best("current", b)).mean()) for b in BIAS_CHECK_MV},
        pass_rate_current_rows=[[float(saving[index[r]]), float(rate[index[r]])] for r in policies["current"]],
        pass_rate_new_rows=[[float(saving[index[r]]), float(rate[index[r]])] for r in policies["proposal"] if r not in policies["current"]],
        use_proposal=bool(adopt),
    )
    if prediction:
        top = next(r for r in policies["proposal"] if abs(r[1] - 0.025) < 1e-12)
        expected, seen = prediction["G1@2.50"], float(rate[index[top]])
        spread = float(np.sqrt(expected * (1 - expected) / len(metrics)))
        out["reconstruction_check"] = dict(predicted=expected, observed=seen, z=(seen - expected) / spread, holds=bool(abs(seen - expected) <= 3 * spread))
    lever = {}
    for r in explore:
        base = (r[0], r[1], 0.0)
        entry = dict(pass_rate=float(rate[index[r]]))
        if r[2] and base in index:
            entry["change_RM6_WM6_read"] = [float(v) for v in (metrics[:, index[r]] - metrics[:, index[base]]).mean(axis=0)]
        lever[f"saving {100 * r[1]:g}%" + (f", pull-down -{r[2]:g}nm" if r[2] else "")] = entry
    out["exploratory_design_lever"] = lever
    return out


def main():
    global DEV, OLD, ROWS
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "sram_pg_reserve_policy_20261226"))
    import reserve_policy as rp                      # frozen loader chain used by the earlier banks
    DEV, OLD = rp.dev, rp.dev.old
    used = set(rp.SEEDS) | set(DEV.SEEDS) | set(OLD.SEEDS) | set(rp.port.SEEDS)
    if used & set(SEEDS):
        raise ValueError("seed already used")
    DEV.initialize()
    frozen = json.loads((root / "sram_reviewer_mixed_portfolio_20261226" / "PRIVATE_POLICY_LOCK.json").read_text())
    policies, explore, ROWS = plan(frozen["policies"]["mixed"])
    check_rows(DEV, OLD, ROWS)

    log = HERE / "PRIVATE_calls.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            record = json.loads(line)
            done[record["scenario"], record["row"]] = record
    jobs = [(j, k) for j in range(SCENARIOS) for k in range(len(ROWS)) if (j, k) not in done]
    print(f"{len(ROWS)} rows x {SCENARIOS} scenarios, {len(jobs)} calls left", flush=True)
    with log.open("a") as stream, ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for record in pool.map(evaluate, jobs):
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            done[record["scenario"], record["row"]] = record
    metrics = np.array([[done[j, k]["metrics"] for k in range(len(ROWS))] for j in range(SCENARIOS)])
    for j in range(SCENARIOS):
        if len({done[j, k]["tape"] for k in range(len(ROWS))}) != 1:
            raise ValueError("rows of one scenario did not share the same random draws")
    prediction = json.loads((HERE / "aggregate.json").read_text())["confirmation_prediction"]
    summary = summarise(metrics, ROWS, policies, explore, prediction)
    (HERE / "confirmation_public_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
