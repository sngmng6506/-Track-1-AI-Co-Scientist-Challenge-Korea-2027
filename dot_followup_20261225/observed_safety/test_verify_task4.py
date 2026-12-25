"""Deterministic fabricated fixtures test the gate; no simulator or actual designs."""
import csv,hashlib,json,tempfile,unittest
from pathlib import Path
from verify_task4 import verify,attest_plan

class TestGate(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.p=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def fixture(self,counts,kind="independent_true_evaluator_attested",mutate=None):
        cs=[{"id":str(i),"draw_ids":[str(j) for j in range(2000)]} for i in range(len(counts))]
        plan=dict(version=1,evidence_class=kind,sampling_contract="fixed_candidates_fixed_iid_draws_before_observing_outcomes",
                  metric="leak_A",cap_A=3e-9,target=.01,family_alpha=.05,
                  evaluator_provenance="SYNTHETIC UNIT TEST ONLY",candidates=cs)
        p=self.p/"plan.json";p.write_text(json.dumps(plan));sha=hashlib.sha256(p.read_bytes()).hexdigest()
        rows=[[str(i),str(j),4e-9 if j<k else 3e-9] for i,k in enumerate(counts) for j in range(2000)]
        if mutate:mutate(rows)
        f=self.p/"out.csv"
        with f.open("w",newline="")as h:
            wr=csv.writer(h);wr.writerow(["candidate_id","draw_id","leak_A"]);wr.writerows(rows)
        return p,f,sha
    def test_single_cutoff(self):
        for k,ok in [(12,True),(13,False)]:
            o=verify(*self.fixture([k]))["candidates"]["0"];self.assertEqual(o["decision"].startswith("PASS"),ok)
            self.assertEqual(o["upper_one_sided"]<=.01,ok)
    def test_family_cutoff(self):
        o=verify(*self.fixture([9,10,0,2000,20]))["candidates"]
        self.assertEqual([v["decision"].startswith("PASS")for v in o.values()],[True,False,True,False,False])
    def test_proxy_rejected(self):
        with self.assertRaisesRegex(ValueError,"proxy"):verify(*self.fixture([0],kind="model_proxy"))
    def test_missing(self):
        with self.assertRaisesRegex(ValueError,"missing"):verify(*self.fixture([0],mutate=lambda rows:rows.pop()))
    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,"repeated"):verify(*self.fixture([0],mutate=lambda rows:rows.append(rows[0])))
    def test_unknown(self):
        with self.assertRaisesRegex(ValueError,"unregistered"):verify(*self.fixture([0],mutate=lambda rows:rows.append(["x","0",0.])))
    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError,"invalid leakage"):verify(*self.fixture([0],mutate=lambda rows:rows[0].__setitem__(2,"NaN")))
    def test_digest(self):
        p,f,_=self.fixture([0])
        with self.assertRaisesRegex(ValueError,"precommit"):verify(p,f,"0"*64)
if __name__=="__main__":unittest.main()
