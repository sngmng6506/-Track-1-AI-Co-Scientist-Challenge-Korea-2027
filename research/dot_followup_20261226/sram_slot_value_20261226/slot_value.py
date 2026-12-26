"""Task5: rebuild write margins from published aggregates, then price the five slots.

Reads only aggregate JSON files that are already public in this repository. No kit data, candidate
coordinates, model weights or circuit evaluations are used. G1..G5 are anonymous labels for the five
base geometries of the 30-row library (5 geometries x 6 area savings).

WM6 (write margin, mean - 6 SD) is the only binding specification in every published bank: RM6 stays
above 40 mV and the median read current above 38 uA for the two preferred variation modes.

Run from anywhere: python slot_value.py [--out aggregate.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.portfolio_value import expected_best, select_portfolio, slot_worth  # noqa: E402

OLD = "dot_followup_20261225/"
NEW = "research/dot_followup_20261226/"
AREAS = (1.25, 1.5, 1.75, 2.0, 2.25, 2.5)
AREA_KEY = ("0.0125", "0.015", "0.0175", "0.02", "0.0225", "0.025")
MODES = {"point": "full_geometry_residual", "p95": "upper_marginal_nested_bc_p95_scenario", "kit": "kit_area"}
G1, G2, G3, G4, G5 = range(5)
# (geometry, area index). Which geometry fills which slot follows from the published read-current
# slack: the 1.25% and 2.00% rows share one geometry (22.7 / 22.2 uA in both banks).
POLICIES = {
    "max_area": ((G3, 1), (G4, 2), (G5, 2), (G1, 3), (G2, 3)),
    "reserve": ((G1, 0), (G2, 1), (G3, 1), (G4, 2), (G5, 2)),
    "current": ((G1, 0), (G2, 1), (G3, 1), (G4, 2), (G1, 3)),
}
KEEP = ((G1, 0), (G2, 1), (G1, 3))          # current slots kept by the proposal
AVT_P95_PCT, AVT_KIT_PCT = 4.36, 18.5       # coefficient above the point estimate, mean of n and p
SCENARIOS = {
    "surrogate_right": {},
    "mismatch_3mV": dict(common_sd=3.0, geometry_sd=2.0),
    "mismatch_6mV": dict(common_sd=6.0, geometry_sd=4.0),
    "biased_minus5mV": dict(shift=-5.0, common_sd=5.0, geometry_sd=3.0),
    "biased_minus10mV": dict(shift=-10.0, common_sd=5.0, geometry_sd=3.0),
    "avt_at_p95": dict(avt_sd_pct=0.0, shift="p95"),
    "seed_spread_x1.4": dict(seed_scale=1.4),
}


def load(path):
    return json.loads((ROOT / path).read_text())


class Margins:
    """WM6[geometry, area] = lead margin b (one number per seed) + geometry offset + area curve."""

    def __init__(self):
        dev = load(OLD + "sram_pg_intermediate_area_20261226/public_summary.json")["conditions"]
        self.dev = {(i, m): dev[k]["modes"][name] for i, k in enumerate(AREA_KEY) for m, name in MODES.items()}
        self.curve = {m: np.array([self.dev[i, m]["metrics"]["WM6_mV"]["mean"] for i in range(6)]) for m in MODES}
        slack = load(NEW + "integrated_final_review/sram_reviewer_mixed_margin_review_20261226/aggregate_public_safe.json")
        self.slack = {bank: slack[bank]["joint_min_slack"] for bank in ("archive", "fresh")}
        drop = self.curve["p95"][0] - self.curve["p95"][3]
        lead = np.mean([self._worst(b, "mixed", 0)[0] - self._worst(b, "mixed", 3)[0] for b in self.slack])
        self.slope = np.array([lead / drop] + [(5 - lead / drop) / 4] * 4)
        by_bank = np.array([self._offsets(b) for b in self.slack])
        self.offset = by_bank.mean(axis=0)
        self.offset_gap = np.abs(np.diff(by_bank, axis=0))[0]
        self.lead_drop = lead

    def _worst(self, bank, policy, area):
        level = self.slack[bank][policy]["area_levels"][str(AREAS[area])]["worst_across_modes_tapes_margin_mV"]
        return level["min"], level["max"]

    def _offsets(self, bank):
        b = self._worst(bank, "mixed", 3)[0]
        low, high = self._worst(bank, "mixed", 1)
        seen = {G2: (high, 1), G3: (low, 1), G4: (self._worst(bank, "mixed", 2)[0], 2), G5: (self._worst(bank, "reserve", 2)[0], 2)}
        return [0.0] + [seen[g][0] - b - self.relative("p95", seen[g][1], self.slope[g]) for g in (G2, G3, G4, G5)]

    def relative(self, mode, area, slope):
        """Margin relative to the p95-mode margin of the same geometry at 2.0% saving."""
        p95 = self.curve["p95"]
        return slope * (p95[area] - p95[3]) + self.curve[mode][area] - p95[area]

    def table(self, mode):
        return np.array([[self.offset[g] + self.relative(mode, a, self.slope[g]) for a in range(6)] for g in range(5)])


def count(margins, policy, mode, b, threshold):
    table = margins.table(mode)
    return sum(b + table[g, a] >= threshold for g, a in POLICIES[policy])


def seed_banks(m):
    """Lead margin b for each published seed: exact numbers where a margin is published, else intervals."""
    exact, interval, checks = [], [], []
    grid = np.arange(-12.0, 14.0, 0.01)

    # 1. Development bank: four numbers fitted to 36 published minima, means and maxima.
    target = np.array([[m.dev[i, k]["metrics"]["WM6_mV"][s] for s in ("min", "mean", "max")] for i in range(6) for k in ("point", "p95")])

    def rebuilt(b):
        cells = [m.table(k)[:, i][None, :] + b[:, None] for i in range(6) for k in ("point", "p95")]
        return np.array([[c.min(), c.mean(), c.max()] for c in cells])

    centre = m.curve["p95"][3] - m.table("p95")[:, 3].mean()
    loss = lambda b: float(((rebuilt(b) - target) ** 2 * [1, 4, 1]).sum())
    fits = [minimize(loss, centre + s * np.array([-1.0, -0.3, 0.3, 1.0]), method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-6, fatol=1e-9)) for s in (0.4, 0.8, 1.2)]
    dev = np.sort(min(fits, key=lambda f: f.fun).x)
    dev_rms = float(np.sqrt(((rebuilt(dev) - target) ** 2).mean()))
    exact += dev.tolist()
    for i in range(6):
        for k in MODES:
            cell = m.table(k)[:, i][None, :] + dev[:, None]
            for name, threshold in (("raw_calls", 0), ("strict_circuit_calls", 8)):
                checks.append(("development", int(m.dev[i, k][name]), int((cell >= threshold).sum())))

    # 2. Max-area confirmation: only pass counts are public, so each seed gives an interval.
    bank = load(OLD + "sram_avt_guard_policy_audit_20261226/portfolio_public_safe.json")["mode_results"]
    rules = [("max_area", k, t, bank[MODES[k]][n]["pass_counts"]) for k in ("point", "p95") for n, t in (("raw", 0), ("strict_circuit", 8))]
    for seed in range(4):
        wrong = np.array([sum(count(m, p, k, b, t) != c[seed] for p, k, t, c in rules) for b in grid])
        fit = grid[wrong == wrong.min()]
        interval.append((float(fit.min()), float(fit.max())))
        checks += [("max_area_confirmation", int(c[seed]), int(count(m, p, k, float(np.median(fit)), t))) for p, k, t, c in rules]

    # 3-4. Reserve and current-portfolio banks: the 1.25% lead row gives b directly.
    reserve = load(OLD + "sram_avt_guard_policy_audit_20261226/reserve_public_safe.json")["policies"]
    current = load(NEW + "score_facing_reviewer/sram_reviewer_mixed_portfolio_20261226/public_summary.json")["policies"]
    for name, source, policies in (("archive", reserve, {"max_area": "max_area", "reserve": "reserve"}), ("fresh", current, {"reserve": "reserve", "current": "mixed"})):
        lead = m.slack[name]["mixed"]["margin_capacity_at_read_loss_uA"]["0.0"]["per_tape_max_joint_margin_mV_among_read_eligible_rows"]
        for seed, margin in enumerate(lead):
            b = margin - m.lead_drop
            exact.append(b)
            for policy, key in policies.items():
                for k in ("point", "p95"):
                    for n, t in (("raw", 0), ("strict_circuit", 8)):
                        checks.append((name, int(source[key]["by_model"][MODES[k]][n]["passing_counts"][seed]), int(count(m, policy, k, b, t))))

    # 5. Held-out check: the five 2.5% designs on four other seeds. Not used for offsets or slopes.
    held = load(OLD + "sram_nonlinear_mc/public_compact.json")["arm_results"]
    errors = []
    for seed, summary in held[MODES["point"]]["seed_counts"].items():
        b = summary["margin_summary"]["WM6_mV"]["max"] - m.table("point")[G1, 5]
        exact.append(b)
        for k in ("point", "p95"):
            row, published = b + m.table(k)[:, 5], held[MODES[k]]["seed_counts"][seed]
            stats = dict(min=row.min(), median=np.median(row), mean=row.mean(), max=row.max())
            errors += [stats[s] - published["margin_summary"]["WM6_mV"][s] for s in stats if (k, s) != ("point", "max")]
            checks += [("held_out_2.5pct", published[n], int((row >= t).sum())) for n, t in (("raw", 0), ("strict", 8))]
    held_rms = float(np.sqrt(np.mean(np.square(errors))))

    # 6. Last bank: only the pass pattern of the current portfolio is public.
    last = load(NEW + "aggressive_score/sram_high_area_unsupported_minimal_diag_20261226/aggregate_public_safe.json")
    for passing in last["incumbent_fresh"]["passing_counts"]:
        fit = grid[[count(m, "current", "p95", b, 0) == passing for b in grid]]
        interval.append((float(fit.min()), np.inf if passing == 5 else float(fit.max())))
    return exact, interval, checks, dict(development_rms_mV=dev_rms, held_out_rms_mV=held_rms, held_out_numbers=len(errors))


def seed_spread(exact, interval):
    """Normal fit to the lead margin over all seeds, with interval-censored seeds."""
    def loss(p):
        mean, sd = p[0], np.exp(p[1])
        value = norm.logpdf(exact, mean, sd).sum()
        for low, high in interval:
            value += np.log(max(norm.cdf(high, mean, sd) - norm.cdf(low, mean, sd), 1e-300))
        return -value
    fit = minimize(loss, [np.mean(exact), np.log(np.std(exact))], method="Nelder-Mead")
    return float(fit.x[0]), float(np.exp(fit.x[1]))


def draw(m, mean, sd, size, seed, avt_sd_pct=2.6, shift=0.0, common_sd=0.0, geometry_sd=0.0, seed_scale=1.0, noise=1.0):
    """Sample WM6[scenario, geometry, area] for a hidden evaluator that differs from the surrogate."""
    rng = np.random.default_rng(seed)
    per_pct = np.mean([(m.curve["point"][3] - m.curve["p95"][3]) / AVT_P95_PCT, (m.curve["point"][3] - m.curve["kit"][3]) / AVT_KIT_PCT])
    if shift == "p95":
        shift = m.curve["p95"][3] - m.curve["point"][3]
    common = rng.normal(mean, sd * seed_scale, size) - per_pct * rng.normal(0, avt_sd_pct, size) + rng.normal(shift, common_sd, size)
    geometry = rng.normal(0, np.hypot(geometry_sd, noise), (size, 5))
    return common[:, None, None] + geometry[:, :, None] + m.table("point")[None], per_pct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("aggregate.json"))
    parser.add_argument("--size", type=int, default=200000)
    args = parser.parse_args()

    m = Margins()
    exact, interval, checks, quality = seed_banks(m)
    mean, sd = seed_spread(exact, interval)
    library = [(g, a) for g in range(5) for a in range(6)]
    column = {row: i for i, row in enumerate(library)}
    saving = np.array([AREAS[a] for _, a in library])
    label = lambda i: f"G{library[i][0] + 1}@{saving[i]:.2f}"

    def passes(size, seed, **scenario):
        margin, _ = draw(m, mean, sd, size, seed, **scenario)
        return np.stack([margin[:, g, a] >= 0 for g, a in library], axis=1)

    # The proposal keeps three current slots and lets an exact search fill the other two.
    kept = [column[r] for r in KEEP]
    chosen = {name: select_portfolio(saving, passes(20000, 50 + i, **s), 5, required=kept)[0] for i, (name, s) in enumerate(SCENARIOS.items())}
    proposal = chosen["surrogate_right"]
    sets = {name: [column[r] for r in rows] for name, rows in POLICIES.items() if name != "max_area"}
    sets["proposal"] = proposal

    table = {}
    for i, (name, scenario) in enumerate(SCENARIOS.items()):
        grid = passes(args.size, 900 + i, **scenario)
        table[name] = {k: dict(zip(("expected_best_pct", "any_pass"), expected_best(saving, grid, v))) for k, v in sets.items()}
        table[name]["gain_pct_points"] = table[name]["proposal"]["expected_best_pct"] - table[name]["current"]["expected_best_pct"]
        table[name]["same_two_slots_chosen"] = chosen[name] == proposal
    base = passes(args.size, 1)
    free, free_value = select_portfolio(saving, base[:20000], 5)

    # What if the lead geometry itself is wrong and every G1 design fails?
    lost = base.copy()
    lost[:, [column[G1, a] for a in range(6)]] = False
    gain = expected_best(saving, base, proposal)[0] - expected_best(saving, base, sets["current"])[0]
    cost = expected_best(saving, lost, sets["current"])[0] - expected_best(saving, lost, proposal)[0]

    # Seeds with a known lead margin, counted directly instead of through the fitted normal.
    known = {}
    for mode in ("point", "p95"):
        margin = np.array(exact)[:, None, None] + m.table(mode)[None]
        grid = np.stack([margin[:, g, a] >= 0 for g, a in library], axis=1)
        known[mode] = {k: dict(mean_best_pct=expected_best(saving, grid, v)[0], worst_best_pct=float(np.where(grid[:, v], saving[v], 0).max(1).min())) for k, v in sets.items()}
        known[mode]["lead_pass_seeds"] = {str(a): int(grid[:, column[G1, i]].sum()) for i, a in enumerate(AREAS)}

    # Seed by seed, both variation modes: is the proposal ever worse? Interval seeds are scanned.
    def best(b, mode, rows):
        table = m.table(mode)
        return max([AREAS[library[i][1]] for i in rows if b + table[library[i]] >= 0], default=0.0)

    differences = []
    for low, high in [(b, b) for b in exact] + interval:
        scan = np.arange(low, min(high, 12.0) + 1e-9, 0.05)
        for mode in ("point", "p95"):
            change = [best(b, mode, proposal) - best(b, mode, sets["current"]) for b in scan]
            differences.append((min(change), max(change)))
    seed_by_seed = dict(
        seed_and_mode_cases=len(differences),
        proposal_worse=sum(low < 0 for low, _ in differences),
        proposal_better_throughout=sum(low > 0 for low, _ in differences),
    )

    # Design lever: read margin is unused, so trade it for write margin (published -1 nm pull-down trial).
    lever = load(NEW + "fresh_score_mechanisms/sram_pd_only_reserve_H5i_20261226/public_summary.json")["modes"][MODES["point"]]["paired_metric_change_mean"]
    step = np.diff(m.curve["point"])
    next_area = m.table("point")[:, 5] + m.slope * (step[-1] + np.diff(step).mean())
    ladder = {}
    for extra in (0.0, 2.5):
        margin, _ = draw(m, mean, sd, args.size, 5)
        rows = [margin[:, g, a] + (extra if g == G1 else 0.0) >= 0 for g, a in (KEEP[0], KEEP[1], KEEP[2], (G1, 5))]
        rows.append(margin[:, G1, 5] + next_area[G1] - m.table("point")[G1, 5] + extra >= 0)
        ladder[f"plus_{extra}mV"] = expected_best([1.25, 1.5, 2.0, 2.5, 2.75], np.stack(rows, 1))[0]

    good = sum(p == r for _, p, r in checks)
    result = dict(
        scope="retrospective arithmetic on published aggregates; no circuit evaluation, official score, candidate coordinate or adoption",
        reconstruction=dict(
            published_counts=len(checks), reproduced_exactly=good, largest_count_error=max(abs(p - r) for _, p, r in checks),
            by_bank={b: [sum(p == r for n, p, r in checks if n == b), sum(n == b for n, _, _ in checks)] for b in dict.fromkeys(c[0] for c in checks)},
            geometry_offset_mV={f"G{g + 1}": m.offset[g] for g in range(5)}, offset_gap_between_banks_mV=m.offset_gap[1:].tolist(),
            seeds=len(exact) + len(interval), seeds_with_exact_margin=len(exact), lead_margin_mean_mV=mean, lead_margin_seed_sd_mV=sd,
            wm6_change_mV_per_pct_avt=-draw(m, mean, sd, 1, 0)[1], **quality),
        portfolios={k: [label(i) for i in v] for k, v in sets.items()},
        scenarios=table,
        slot_worth_pct_points={k: {label(i): w for i, w in slot_worth(saving, base, v).items()} for k, v in sets.items()},
        unrestricted_best=dict(members=[label(i) for i in free], expected_best_pct=expected_best(saving, base, free)[0]),
        lead_geometry_fails=dict(gain_if_lead_holds=gain, cost_if_lead_fails=cost, break_even_probability=gain / (gain + cost)),
        known_seeds=known,
        seed_by_seed=seed_by_seed,
        confirmation_prediction={label(i): float(base[:, i].mean()) for i in sorted(set(sets["current"]) | set(proposal))},
        design_lever=dict(pull_down_minus_1nm=dict(zip(("RM6_mV", "WM6_mV", "read_uA"), lever)), expected_best_with_2p75_slot_pct=ladder),
    )
    clean = lambda o: {k: clean(v) for k, v in o.items()} if isinstance(o, dict) else [clean(v) for v in o] if isinstance(o, (list, tuple)) else round(float(o), 4) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o
    result = clean(result)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("reconstruction", "portfolios", "unrestricted_best", "lead_geometry_fails", "slot_worth_pct_points", "seed_by_seed")}, indent=2))
    for name, row in result["scenarios"].items():
        print(f"{name:18s} current {row['current']['expected_best_pct']:.3f}  proposal {row['proposal']['expected_best_pct']:.3f}  gain {row['gain_pct_points']:+.3f}  any pass {row['current']['any_pass']:.3f}/{row['proposal']['any_pass']:.3f}  same slots {row['same_two_slots_chosen']}")


if __name__ == "__main__":
    main()
