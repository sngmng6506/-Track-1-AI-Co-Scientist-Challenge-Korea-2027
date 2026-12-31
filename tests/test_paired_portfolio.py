"""Bookkeeping-only fixtures; no device data, sampling, or simulator calls."""
import unittest
from dataclasses import replace
from math import sqrt
from src.paired_portfolio import Observation, compare_portfolios, validate_call_draws

ARMS = {"base": ("a", "b"), "new": ("c", "d")}


def fixture():
    # Handwritten numerical scores; these are not experiment results.
    data = {"base": [(3, 1), (None, None), (2, 3)],
            "new": [(4, 2), (1, None), (4, 3)]}
    return [Observation(arm, seed, candidate, 2000, value is not None, value, f"tape-{seed}")
            for arm, vals in data.items()
            for seed, scores in enumerate(vals)
            for candidate, value in zip(ARMS[arm], scores)]


def compare(rows, **kwargs):
    return compare_portfolios(rows, ARMS, reference="base", expected_k=2, **kwargs)


class TestPairedPortfolio(unittest.TestCase):
    def test_paired_best_and_zero_for_no_feasible(self):
        result = compare(fixture(), require_tape=True)
        self.assertEqual(result["seed_count"], 3)
        self.assertEqual(result["per_seed_best"][1], {"base": 0, "new": 1})
        new = result["summary"]["new"]
        self.assertEqual(new["mean_best"], 3)
        self.assertEqual(new["mean_paired_delta"], 1)
        self.assertEqual(new["se_paired_delta"], 0)
        self.assertEqual((new["wins"], new["ties"], new["losses"]), (3, 0, 0))
        self.assertAlmostEqual(result["summary"]["base"]["any_feasible_rate"], 2/3)

    def test_se_uses_paired_differences(self):
        rows = fixture()
        rows = [replace(r, score=5) if r.arm == "new" and r.seed == 0 and r.candidate == "c"
                else r for r in rows]
        result = compare(rows)
        # Paired differences are 2, 1, 1, so sample SE is 1/3.
        self.assertAlmostEqual(result["summary"]["new"]["se_paired_delta"], 1/3)

    def test_per_call_not_cumulative(self):
        for _ in range(10):
            self.assertEqual(validate_call_draws(2000, official_size=True), 2000)
        for n in (0, 2001, True, 2.5, "2000"):
            with self.assertRaises(ValueError):
                validate_call_draws(n)
        with self.assertRaises(ValueError):
            validate_call_draws(1999, official_size=True)
        self.assertEqual(validate_call_draws(1999), 1999)

    def test_missing_duplicate_and_unexpected_rows(self):
        rows = fixture()
        for bad in (rows[:-1], rows + [rows[0]], rows + [replace(rows[0], arm="other")],
                    rows + [replace(rows[0], seed=9)]):
            with self.assertRaises(ValueError):
                compare(bad)

    def test_invalid_scores_not_silently_infeasible(self):
        rows = fixture()
        for bad in (replace(rows[0], score=float("nan")), replace(rows[0], score=-1),
                    replace(rows[0], score=None), replace(rows[0], feasible=1),
                    replace(rows[0], draws=1000), replace(rows[0], seed=True)):
            with self.assertRaises(ValueError):
                compare([bad] + rows[1:])

    def test_tape_metadata_is_not_implicitly_verified(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            compare([replace(rows[0], tape_id="different")] + rows[1:])
        no_tape = [replace(r, tape_id=None) for r in rows]
        self.assertFalse(compare(no_tape)["tape_metadata_complete"])
        with self.assertRaises(ValueError):
            compare(no_tape, require_tape=True)

    def test_frozen_seed_plan_catches_globally_missing_seed(self):
        rows = [r for r in fixture() if r.seed != 2]
        with self.assertRaises(ValueError):
            compare(rows, expected_seeds=[0, 1, 2])
        with self.assertRaises(ValueError):
            compare(fixture(), expected_seeds=[0, 1, 2, 2])
        self.assertEqual(compare(fixture(), expected_seeds=[2, 0, 1])["seed_count"], 3)

    def test_five_candidates(self):
        arms = {"base": tuple("abcde"), "new": tuple("fghij")}
        rows = [Observation(a, 0, c, 2000, True, float(i))
                for a, cs in arms.items() for i, c in enumerate(cs)]
        out = compare_portfolios(rows, arms, reference="base")
        self.assertEqual(out["per_seed_best"][0], {"base": 4, "new": 4})

    def test_frozen_k_and_single_seed(self):
        with self.assertRaises(ValueError):
            compare_portfolios(fixture(), {"base": ("a", "a"), "new": ("c", "d")},
                               reference="base", expected_k=2)
        out = compare([r for r in fixture() if r.seed == 0])
        self.assertIsNone(out["summary"]["new"]["se_paired_delta"])


if __name__ == "__main__":
    unittest.main()
