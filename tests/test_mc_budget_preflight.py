"""Synthetic accounting-only fixtures. No model, simulation, private inputs."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from src.mc_budget_guard import BudgetLedger, canonical_design
from src.mc_budget_preflight import (InputRow, PreflightError, legacy_schedule,
    prior_snapshot, summarize, read_report_bound, main, sha)

def logic(**kwargs):
    d=dict(Lg=1,Tsh=2,Tis=3,Tsp=4,ksp=5,logN=6,Vth0=.3,Wn=7,Wp=8)
    d.update(kwargs)
    return InputRow("logic",d)
def sram():
    d=dict(logic().fields)
    d.pop("Wn");d.pop("Wp")
    return InputRow("sram",dict(d,W_PU=7,W_PD=8,W_PG=9))

MOCK_SOURCE='''raise RuntimeError("must never execute source!")
def main():
    models=[Carrier(ds,z,j) for j in (False,True)]
    for m in models:
        for seed in (101,102):
            y=[logic_mc(m,*d,2000,make_rng(seed)) for d in d4]
        for seed in (103,104):
            y=[sram_mc(m,*d,2000,make_rng(seed)) for d in d5]
'''
class TestPreflight(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.legacy=self.root/"runner.py"
        self.legacy.write_text(MOCK_SOURCE)
        self.alloc={"logic":[500,1500],"sram":[500,1500]}
        self.lower={"logic":0,"sram":0}
    def tearDown(self):
        self.tmp.cleanup()
    def test_ast_only(self):
        self.assertEqual(legacy_schedule(self.legacy),
                         {"logic":[2000]*4,"sram":[2000]*4})
    def test_ast_changed_count_fails(self):
        self.legacy.write_text(MOCK_SOURCE.replace("2000","2001"))
        with self.assertRaises(PreflightError): legacy_schedule(self.legacy)
    def test_unknown_blocks(self):
        with prior_snapshot(None) as h:
            r=summarize([logic(),sram()],self.alloc,h,self.lower)
        self.assertEqual(r["admission_counts"],{"HOLD_EXACT_PRIOR_UNKNOWN":2})
        self.assertEqual(r["snapshot_admissible"],0)
    def test_reported_bound_above_limit_without_exact_history(self):
        r=summarize([logic(),sram()],self.alloc,lambda _:None,{"logic":3000,"sram":3001})
        self.assertEqual(r["admission_counts"],{"HOLD_REPORTED_PRIOR_MIN_EXCEEDS_LIMIT":2})
        self.assertEqual(r["exact_prior_unknown"],2)
    def test_known_ledger_contradiction(self):
        r=summarize([logic()],self.alloc,lambda _:0,{"logic":1,"sram":0})
        self.assertEqual(r["admission_counts"],{"HOLD_LEDGER_BELOW_REPORTED_PRIOR_MIN":1})
    def test_alias_grouped_before_admission(self):
        r=summarize([logic(),logic(Vth0=.1+.2)],{"logic":[1100],"sram":[100]},
                    lambda _:0,self.lower)
        self.assertEqual(r["canonical_designs"],1)
        self.assertEqual(r["admission_counts"],{"HOLD_REQUEST_EXCEEDS_LIMIT":1})
    def test_alias_history_lower_bounds_not_double_counted(self):
        # Two input aliases, shared historical receipt; requests sum, history
        # lower evidence remains max absent explicit disjoint provenance.
        r=summarize([logic(),logic(Vth0=.1+.2)],{"logic":[100],"sram":[100]},
                    lambda _:None,{"logic":1100,"sram":0})
        self.assertEqual(r["canonical_designs"],1)
        self.assertEqual(r["report_bound_above_limit"],0)
        self.assertEqual(r["admission_counts"],{"HOLD_EXACT_PRIOR_UNKNOWN":1})
    def test_known_prior_boundary_and_reservations_read_only(self):
        path=self.root/"ledger.sqlite"
        l=BudgetLedger.create(path);row=logic()
        l.register(row.kind,row.fields,prior_draws=200,history_sha256="a"*64)
        l.reserve(row.kind,row.fields,receipt="already",draws=300,phase="explore",
                  method="native",call_sha256="b"*64)
        before=sha(path)
        with prior_snapshot(path) as h:
            a=summarize([row,sram()],{"logic":[1500],"sram":[1]},h,self.lower)
            b=summarize([row],{"logic":[1501],"sram":[1]},h,self.lower)
        self.assertEqual(sha(path),before)
        self.assertEqual(a["admission_counts"],{"SNAPSHOT_ADMISSIBLE_NOT_RESERVED":1,"HOLD_EXACT_PRIOR_UNKNOWN":1})
        self.assertEqual(b["admission_counts"],{"HOLD_CUMULATIVE_LIMIT":1})
        self.assertFalse(a["entire_plan_admissible_on_snapshot"])
        self.assertEqual(l.status("logic",row.fields)["used"],500)
    def test_no_ledger_created_on_missing(self):
        path=self.root/"missing"
        with self.assertRaises(FileNotFoundError):
            with prior_snapshot(path):
                self.fail("unexpected entry")
        self.assertFalse(path.exists())
    def test_no_keys_or_coordinates_in_output(self):
        row=logic()
        r=summarize([row],self.alloc,lambda _:None,self.lower)
        s=json.dumps(r)
        self.assertNotIn(canonical_design(row.kind,row.fields)[0],s)
        for key in row.fields:self.assertNotIn('"'+key+'"',s)
        self.assertFalse(r["ledger_mutated"])
        self.assertEqual(r["actual_mc_calls"],0)
    def test_report_bound_binding(self):
        pack=self.root/"pack";pack.mkdir(); (pack/"MANIFEST.sha256").write_text("test token")
        kit=self.root/"kit"; (kit/"data").mkdir(parents=True);(kit/"data/spec.json").write_text("{}")
        report=self.root/"report.md";report.write_text("synthetic receipt")
        manifest=self.root/"bound.json"
        m=dict(schema="ask-track1-report-bound-v1",scope="reported_lower_bound_exact_lifetime_unknown",
               reported_complete_replays=1,runner_sha256=sha(self.legacy),
               pack_manifest_sha256=sha(pack/"MANIFEST.sha256"),spec_sha256=sha(kit/"data/spec.json"),
               evidence_report_sha256=sha(report))
        manifest.write_text(json.dumps(m));manifest.chmod(0o600)
        self.assertEqual(read_report_bound(manifest,report,pack,kit,self.legacy,legacy_schedule(self.legacy)),
                         {"logic":8000,"sram":8000})
        m["reported_complete_replays"]=0
        manifest.write_text(json.dumps(m))
        with self.assertRaises(PreflightError):
            read_report_bound(manifest,report,pack,kit,self.legacy,legacy_schedule(self.legacy))
        m["reported_complete_replays"]=1
        manifest.write_text(json.dumps(m))
        report.write_text("tampered")
        with self.assertRaises(PreflightError):
            read_report_bound(manifest,report,pack,kit,self.legacy,legacy_schedule(self.legacy))
    def test_bad_allocations(self):
        for bad in ([True],[0],[-1],[1.2],[]):
            with self.subTest(bad=bad), self.assertRaises(PreflightError):
                summarize([logic()],{"logic":bad,"sram":[1]},lambda _:0,self.lower)
if __name__=="__main__": unittest.main()
