import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from h9_cached_audit import audit, count_interval, normal_left_tail, FLAGS, ess


def row(id="only-for-local-test"):
    return {
        "design_id": id, "cohort": "boundary", "risk_band": "1e-5",
        "legal_geometry": True,
        "moments": {"rm_mean_mv": 6, "rm_sd_mv": 1, "wm_mean_mv": 6,
                    "wm_sd_mv": 1, "read_median_ua": 30},
        "direct": {"n":100, "rm":1, "wm":2, "union":3},
        "importance": {"n":10, "all_weights":{"sum":10, "sum_sq":10},
                       "rm":{"sum":1,"sum_sq":1}, "wm":{"sum":2,"sum_sq":2},
                       "union":{"sum":3,"sum_sq":3}},
        "other_draws":90, "prior_draws":1800,
    }


def receipt(*rows, **flags):
    return {"flags": {**dict.fromkeys(FLAGS, True), **flags}, "rows": list(rows)}


def group(result, condition):
    return next(g for g in result["groups"] if g["condition"] == condition)


class TestAudit(unittest.TestCase):
    def test_pass_split_aggregate_and_no_ids(self):
        a, b = row(), row("second-private-test-id")
        b["moments"]["wm_mean_mv"] = 5.999
        result = audit(receipt(a, b))
        g = group(result, "all")
        self.assertEqual(g["direct_draws"], 200)
        self.assertEqual(g["modes"]["union"]["direct_failures"], 6)
        self.assertEqual(group(result, "modeled_pass")["cells"], 1)
        self.assertEqual(group(result, "modeled_fail")["cells"], 1)
        self.assertNotIn(a["design_id"], json.dumps(result))
        self.assertNotIn(b["design_id"], json.dumps(result))
        self.assertEqual(g["reported_lifetime_budget"]["reported_within_cap"], 2)
        self.assertEqual(result["scope"], "MODEL_CONDITIONED_CACHED_DIAGNOSTIC_NOT_CERTIFICATION")

    def test_official_modeled_pass_differs_from_tail_failure(self):
        r = audit(receipt(row()))
        g = group(r, "modeled_pass")
        self.assertEqual(g["modes"]["wm"]["direct_failures"], 2)
        self.assertGreater(g["modes"]["wm"]["direct_rate"], 0)
        gauss = normal_left_tail(6, 1)
        self.assertAlmostEqual(g["modes"]["wm"]["gaussian_expected_count_upper"],
                               100 * gauss)
        self.assertAlmostEqual(g["modes"]["union"]["gaussian_expected_count_upper"],
                               200 * gauss)

    def test_constraints_checked_separately(self):
        for path, value in [(("legal_geometry",), False), (("moments","read_median_ua"),29.999),
                            (("moments","rm_mean_mv"),5.999)]:
            a = row()
            parent = a if len(path)==1 else a[path[0]]
            parent[path[-1]] = value
            self.assertEqual(group(audit(receipt(a)), "modeled_fail")["cells"], 1)

    def test_budget_unknown_over_and_count_attestation(self):
        a,b,c = row("a"), row("b"), row("c")
        a["prior_draws"] = None
        b["prior_draws"] = 1801
        c["prior_draws"] = 0
        g = group(audit(receipt(a,b,c,complete_nonoverlapping_count_ledger=False)), "all")
        self.assertEqual(g["reported_lifetime_budget"],
                         {"reported_over_cap":1, "reported_within_cap":0,"unknown_lifetime":2})
        d=row()
        d["direct"]["n"]=2001
        d["prior_draws"]=None
        self.assertEqual(group(audit(receipt(d)), "all")["reported_lifetime_budget"]["reported_over_cap"],1)

    def test_independence_flags_gate_intervals_and_rse(self):
        a = row()
        result=audit(receipt(a,pass_moments_independent_of_direct_counts=False,
                             proposal_frozen_before_is_draws=False))
        m=group(result,"all")["modes"]["union"]
        self.assertIsNone(m["conditional_simultaneous_expected_count_interval"])
        self.assertIsNone(m["iid_is_rse_gt_0_5_cells"])
        self.assertIn("HOLD",result["reasoning"]["direct_intervals"])
        m=group(audit(receipt(a)),"all")["modes"]["union"]
        lo,hi=m["conditional_simultaneous_expected_count_interval"]
        self.assertLess(lo,3)
        self.assertGreater(hi,3)
        self.assertEqual(m["iid_is_rse_defined_cells"],1)
        self.assertEqual(m["iid_is_rse_gt_0_5_cells"],1)
        self.assertAlmostEqual(ess(3,3,10),3)
    
    def test_zero_failures_not_certified(self):
        a=row()
        for mode in ["rm","wm","union"]:
            a["direct"][mode]=0
            a["importance"][mode]={"sum":0,"sum_sq":0}
        result=audit(receipt(a))
        m=group(result,"modeled_pass")["modes"]["union"]
        self.assertEqual(m["direct_over_is"],None)
        self.assertEqual(m["is_failure_ess"]["undefined_cells"],1)
        self.assertEqual(m["iid_is_rse_defined_cells"],0)
        self.assertGreater(m["conditional_simultaneous_expected_count_interval"][1],0)
        self.assertIn("not certified",result["reasoning"]["individual_design_reliability"])
        self.assertIn("HOLD",result["reasoning"]["zero_failure_rows"])

    def test_direct_and_is_denominator_and_union_validation(self):
        variants = [
            ("direct", "union", 101), ("direct","union", 0),
            ("direct","union", 4),
            ("importance","union", {"sum":2.5,"sum_sq":1}),
            ("importance","union", {"sum":4,"sum_sq":4}),
            ("importance","union", {"sum":3,"sum_sq":0}),
            ("importance","rm", {"sum":1,"sum_sq":2}),
            ("importance","wm", {"sum":float("nan"),"sum_sq":2}),
            ("importance","n", 0), ("direct","n", True)
        ]
        for p,k,v in variants:
            with self.subTest(p=p,k=k,v=v):
                a=row()
                a[p][k]=v
                with self.assertRaises(ValueError):
                    audit(receipt(a))

    def test_inconsistent_disjoint_is_event_bins(self):
        # Reviewer counterexample: intersection with positive sum, zero squared sum.
        a = row()
        a["importance"] = {"n":2, "all_weights":{"sum":2,"sum_sq":4},
                           "rm":{"sum":2,"sum_sq":2}, "wm":{"sum":2,"sum_sq":2},
                           "union":{"sum":2,"sum_sq":4}}
        with self.assertRaises(ValueError):
            audit(receipt(a))
        # All pairwise moments individually feasible, but three disjoint nonzero
        # categories require at least three samples, not two.
        a["importance"] = {"n":2, "all_weights":{"sum":12,"sum_sq":102},
                           "rm":{"sum":1,"sum_sq":1}, "wm":{"sum":1,"sum_sq":1},
                           "union":{"sum":2,"sum_sq":2}}
        with self.assertRaises(ValueError):
            audit(receipt(a))
        a["importance"] = {"n":3, "all_weights":{"sum":103,"sum_sq":10003},
                           "rm":{"sum":101,"sum_sq":10001}, "wm":{"sum":101,"sum_sq":10001},
                           "union":{"sum":102,"sum_sq":10002}}
        with self.assertRaises(ValueError):
            audit(receipt(a))

    def test_disjoint_is_valid_weighted_overlap(self):
        a = row()
        # Four draws: both weight 1, RM-only weight 2, WM-only weight 3,
        # neither weight 4.
        a["importance"] = {"n":4, "all_weights":{"sum":10,"sum_sq":30},
                           "rm":{"sum":3,"sum_sq":5}, "wm":{"sum":4,"sum_sq":10},
                           "union":{"sum":6,"sum_sq":14}}
        result=audit(receipt(a))
        self.assertEqual(group(result,"all")["modes"]["union"]["is_expected_direct_count_raw"],150)
        self.assertIn("OWNER_PRIVATE",result["privacy"])

    def test_tiny_alpha_no_underflow(self):
        result = audit(receipt(row()), alpha=5e-324)
        self.assertIsNotNone(group(result,"all")["modes"]["union"]["conditional_simultaneous_expected_count_interval"])

    def test_invalid_provenance_and_duplicates(self):
        a,b=row(),row()
        with self.assertRaises(ValueError): audit(receipt(a,b))
        with self.assertRaises(ValueError): audit(receipt(a, independent_is_draws=1))
        a["risk_band"] = "arbitrary-data-would-leak"
        with self.assertRaises(ValueError): audit(receipt(a))
        a=row();a["prior_draws"]=-1
        with self.assertRaises(ValueError): audit(receipt(a))

    def test_is_raw_above_one_flag_not_clipped(self):
        a=row()
        # ten samples of weight 2, all events in union; raw mean is 2.
        a["importance"]["all_weights"]={"sum":20,"sum_sq":40}
        a["importance"]["rm"]={"sum":20,"sum_sq":40}
        a["importance"]["wm"]={"sum":0,"sum_sq":0}
        a["importance"]["union"]={"sum":20,"sum_sq":40}
        m=group(audit(receipt(a)), "all")["modes"]["union"]
        self.assertEqual(m["is_expected_direct_count_raw"],200)
        self.assertEqual(m["is_raw_estimate_above_one_cells"],1)

    def test_count_interval_edges(self):
        self.assertEqual(count_interval(0, 1, .05), [0,1])
        low, hi = count_interval(10,10,.05)
        self.assertLess(low,10)
        self.assertEqual(hi,10)
        lo,hi=count_interval(989,2_000*18_365,.05/9)
        self.assertLess(lo,989)
        self.assertGreater(hi,989)
        self.assertAlmostEqual(lo,884.986,places=2)
        self.assertAlmostEqual(hi,1100.861,places=2)

    def test_cli_valid_and_invalid(self):
        script=Path(__file__).with_name("h9_cached_audit.py")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"synthetic.json"
            p.write_text(json.dumps(receipt(row())),encoding="utf8")
            r=subprocess.run([sys.executable,str(script),str(p)],capture_output=True,text=True)
            self.assertEqual(r.returncode,0)
            self.assertNotIn("only-for-local-test",r.stdout)
            self.assertEqual(len(json.loads(r.stdout)["groups"]),2)
            p.write_text(json.dumps({"rows":[{"design_id":"only-for-local-test"}]}),encoding="utf8")
            r=subprocess.run([sys.executable,str(script),str(p)],capture_output=True,text=True)
            self.assertEqual(r.returncode,2)
            self.assertNotIn("only-for-local-test",r.stderr)
            self.assertEqual(r.stdout, "")
            p.write_text('{"flags":{},"flags":{},"rows":[]}',encoding="utf8")
            r=subprocess.run([sys.executable,str(script),str(p)],capture_output=True,text=True)
            self.assertEqual(r.returncode,2)
            self.assertEqual(r.stdout, "")

if __name__ == "__main__":
    unittest.main()

