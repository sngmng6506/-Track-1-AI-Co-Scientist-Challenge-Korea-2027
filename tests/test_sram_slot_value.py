import hashlib
import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "research/dot_followup_20261226/sram_slot_value_20261226"


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestReconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sv = load("slot_value")
        cls.margins = cls.sv.Margins()
        cls.exact, cls.interval, cls.checks, cls.quality = cls.sv.seed_banks(cls.margins)
        cls.saved = json.loads((HERE / "aggregate.json").read_text())

    def test_published_counts_are_reproduced(self):
        exact = sum(p == r for _, p, r in self.checks)
        self.assertEqual((exact, len(self.checks)), (self.saved["reconstruction"]["reproduced_exactly"], 132))
        self.assertGreaterEqual(exact, 120)
        self.assertLessEqual(max(abs(p - r) for _, p, r in self.checks), 2)
        self.assertLess(self.quality["held_out_rms_mV"], 1.5)

    def test_saved_gain_is_reproduced_with_other_draws(self):
        sv, m = self.sv, self.margins
        mean, sd = sv.seed_spread(self.exact, self.interval)
        library = [(g, a) for g in range(5) for a in range(6)]
        saving = np.array([sv.AREAS[a] for _, a in library])
        labels = [f"G{g + 1}@{sv.AREAS[a]:.2f}" for g, a in library]
        for name, scenario in sv.SCENARIOS.items():
            margin, _ = sv.draw(m, mean, sd, 60000, 4242, **scenario)
            passes = np.stack([margin[:, g, a] >= 0 for g, a in library], axis=1)
            value = {k: sv.expected_best(saving, passes, [labels.index(x) for x in self.saved["portfolios"][k]])[0] for k in ("current", "proposal")}
            self.assertAlmostEqual(value["proposal"] - value["current"], self.saved["scenarios"][name]["gain_pct_points"], delta=0.01)
            self.assertGreater(value["proposal"], value["current"])


class Audit:
    def __init__(self, model):
        self.m, self.n, self.h = model, 0, hashlib.sha256()


class TestConfirmationRun(unittest.TestCase):
    """The private runner with a stand-in helper: no kit, checkpoint or real candidate is involved."""

    def setUp(self):
        self.run = load("confirm_private")
        savings = (0.025, 0.0125, 0.015, 0.0175, 0.02, 0.0225)
        reference = dict(W_PU=17.0, W_PD=20.0, W_PG=22.0)
        area = lambda pu, pd, pg: 90 * (2 * max(pd, pg) + 2 * pu + 84) * 1e-6
        width = np.empty((6, 5, 5))
        for a, s in enumerate(savings):
            width[a] = [(39.0 + 42.0) * (1 - s) - 15 - 42, 21.975, 15, 21.975, 15]
        self.dev = SimpleNamespace(W=width, SAVINGS=savings, S_SP=28.0, SPEC=dict(reference_sram=reference), MODEL=SimpleNamespace(avt=None), X=dict(geometry=np.arange(35.0).reshape(5, 7)))
        def helper(audit, design, pu, pd, pg, n, rng):
            z = rng.standard_normal((5, n))
            for part in z:
                audit.n += 1
                audit.h.update(part.tobytes())
            write = 0.150 + 0.012 * (pg - 21.975) + 0.0005 * (21.975 - pd) + 0.0245 * audit.m.avt["p"] / 1.125e-3 * z[0]
            return dict(wm=write, rm=0.3 + 0.02 * z[1], iread=4e-5 + 1e-7 * z[2])

        self.old = SimpleNamespace(NMC=2000, Audit=Audit, DEV_KEYS=list("abcdefg"), BOUNDS=dict(W=(15, 25)), sram_area=area, A0=area(17, 20, 22), sram_mc=helper, mean_minus_6sigma=lambda x: x.mean() - 6 * x.std())
        cells = {0.0125: [(2, 9.0)], 0.015: [(0, 3.0), (4, 5.0)], 0.0175: [(1, 2.0)], 0.02: [(2, 1.0)]}
        self.current = [dict(area_index=savings.index(s), cell=c, saving=s, minimum_primary_margin_mV=v) for s, items in cells.items() for c, v in items]

    def evaluate(self):
        policies, explore, rows = self.run.plan(self.current)
        self.run.check_rows(self.dev, self.old, rows)
        self.run.DEV, self.run.OLD, self.run.ROWS = self.dev, self.old, rows
        records = [[self.run.evaluate((j, k)) for k in range(len(rows))] for j in range(self.run.SCENARIOS)]
        for scenario in records:
            self.assertEqual(len({r["tape"] for r in scenario}), 1)
        metrics = np.array([[r["metrics"] for r in scenario] for scenario in records])
        return policies, explore, rows, metrics

    def test_plan_follows_the_rule(self):
        policies, explore, rows = self.run.plan(self.current)
        self.assertEqual(policies["proposal"], [(2, 0.0125, 0.0), (4, 0.015, 0.0), (2, 0.02, 0.0), (2, 0.0225, 0.0), (2, 0.025, 0.0)])
        self.assertEqual(len(rows), 11)
        np.testing.assert_allclose(self.run.widths(self.dev, (2, 0.025, 5.0)), (15.0, 16.975, 21.975), rtol=0, atol=1e-12)
        pu, pd, pg = self.run.widths(self.dev, (2, 0.0275, 0.0))
        self.assertEqual(pd, pg)
        self.assertAlmostEqual(pg, 21.7725)
        with self.assertRaises(ValueError):
            self.run.plan(self.current[:4])

    def test_run_prefers_the_proposal_when_margins_allow(self):
        policies, explore, rows, metrics = self.evaluate()
        summary = self.run.summarise(metrics, rows, policies, explore, dict([("G1@2.50", 0.7)]))
        self.assertTrue(summary["use_proposal"])
        self.assertGreater(summary["paired_gain_pct_points"], 0.1)
        self.assertGreaterEqual(summary["gain_if_margins_are_lower"]["0mV"], summary["paired_gain_pct_points"] - 1e-12)
        change = summary["exploratory_design_lever"]["saving 2.5%, pull-down -5nm"]["change_RM6_WM6_read"]
        self.assertAlmostEqual(change[1], 2.5, places=6)
        json.dumps(summary, allow_nan=False)

    def test_run_keeps_the_current_set_when_new_rows_fail(self):
        policies, explore, rows, metrics = self.evaluate()
        metrics[:, [rows.index((2, 0.0225, 0.0)), rows.index((2, 0.025, 0.0))], 1] = -1.0
        summary = self.run.summarise(metrics, rows, policies, explore)
        self.assertLessEqual(summary["paired_gain_pct_points"], 0.0)
        self.assertFalse(summary["use_proposal"])


if __name__ == "__main__":
    unittest.main()
