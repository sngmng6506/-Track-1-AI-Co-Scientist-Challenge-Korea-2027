"""Synthetic-only tests: fake deterministic helper, no supplied training or candidates."""
import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
from nominal_compare import compare, load_candidates, root_same_leak, Nominal, SCORE_SCOPE


class FakeKit:
    DEV_KEYS = ["Lg","Tsh","Tis","Tsp","ksp","logN","Vth0"]
    CP_KEYS = ["Vt0","dibl","n","K","Rc","Rv","Rx","Cint","Cgc","Cfr","Cis"]
    BOUNDS = {**{k:(1.,3.) for k in DEV_KEYS if k!="Vth0"}, "Vth0":(.25,.5),"W":(10.,30.)}
    SPEC = {
        "reference_device": {**{k:2. for k in DEV_KEYS if k!="Vth0"},"Vth0":.375},
        "reference_logic":{"Vth0":.375,"Wn":20.,"Wp":20.},
        "reference_sram":{"W_PU":20.,"W_PD":20.,"W_PG":20.},
        "knob_steps":[{"knob":k,"step":(.001 if k=="Vth0" else .1),"label":k}
                      for k in ("Lg","Tsh","Tis","Tsp","ksp","logN","W")]
    }
    VDD=.65
    VG_GRID=np.linspace(0,VDD,14)
    VD_GRID=np.linspace(0,VDD,8)
    def process_ok(self,d): return d["Lg"]+d["Tsp"]<5.5
    def finalize(self,v,W):
        return {**v,"Rs":v["Rc"]+v["Rv"]+v["Rx"],
                "Cside":v["Cgc"]+v["Cfr"]+v["Cis"],"Cj":W*1e-18}
    def logic_metrics(self,n,p):
        return {"tpd":1e-12*(n["Vt0"]+p["Vt0"])/(n["K"]+p["K"]),
                "leak":1e-8*(math.exp(-10*n["Vt0"])+math.exp(-10*p["Vt0"]))}
    def extract(self,n):
        return {"Ieff":n["K"]*1e-6,"Ioff":1e-8*math.exp(-10*n["Vt0"])}
    def cgg(self,n,vg): return 1e-16*(1+vg)
    def idvg(self,n,vd): return np.exp(self.VG_GRID)*vd*1e-8
    def idvd(self,n,vg): return np.exp(vg)*self.VD_GRID*1e-8
    def cvg(self,n): return (1+self.VG_GRID)*1e-16
    def sram_metrics(self,pg,pd,pu,pd2,pu2):
        assert pd is pd2 and pu is pu2
        return dict(rm=.1+pg["Vt0"]*.1,wm=.02-pu["Vt0"]*.1,iread=pd["K"]*1e-5)
    def sram_area(self,wpu,wpd,wpg): return wpu+max(wpd,wpg)
    def logic_mc(self,*args): raise AssertionError("MC invoked")
    def sram_mc(self,*args): raise AssertionError("MC invoked")


class FakeCarrier:
    def __init__(self, kshift=0, offset=0, invalid_total=False):
        self.kshift,self.offset,self.invalid_total=kshift,offset,invalid_total
        self.calls=0
    def __call__(self,d,p,var=None):
        assert var is None
        self.calls+=1
        r={k:1.0 for k in FakeKit.CP_KEYS}
        r.update(Vt0=d["Vth0"]+.001*(d["Lg"]-2.)+.0001*(d["W"]-20.)+self.offset,
                 n=1.5,K=1+self.kshift+.01*d["W"])
        if self.invalid_total:
            r["Rs"]=5
        return r


def candidates():
    row=FakeKit.SPEC["reference_device"]
    return {"Task4":[dict(row,rank=i,Wn=20.+i*.1,Wp=20.+i*.1) for i in range(1,6)],
            "Task5":[dict(row,rank=i,W_PU=20.,W_PD=20.,W_PG=20.+i*.1) for i in range(1,6)]}


class CompareTest(unittest.TestCase):
    def test_nominal_comparison_and_all_roots(self):
        a,b=FakeCarrier(),FakeCarrier(.1,.005)
        result=compare(a,b,candidates(),FakeKit())
        self.assertEqual(result["scope"],SCORE_SCOPE)
        self.assertEqual(result["direct_evaluator_mc_draws"],0)
        for label,carrier in (("first",a),("second",b)):
            arm=result[label]
            self.assertEqual(arm["Task2"]["matched_roots"],7)
            self.assertEqual(arm["Task4"]["nominal_completed"],5)
            self.assertEqual(arm["Task5"]["nominal_completed"],5)
            self.assertEqual(arm["runtime"]["shape_violations"],0)
            self.assertEqual(arm["runtime"]["nominal_cp_calls"],carrier.calls)
            self.assertEqual(arm["runtime"]["direct_evaluator_mc_calls"],0)
        self.assertEqual(result["paired"]["Task2"]["common_root_pair_rank_agreement"]["pairs"],21)
        self.assertEqual(result["paired"]["Task5"]["area_um2"]["max_abs"],0)
        self.assertGreater(result["paired"]["Task4"]["delay_ps"]["max_abs"],0)
        self.assertNotIn("physical_candidate_coordinates",json.dumps(result))

    def test_outside_geometry_and_duplicate_detection(self):
        p=candidates()
        p["Task4"][0]["Wn"]=99
        p["Task5"][1]=dict(p["Task5"][0],rank=2)
        z=compare(FakeCarrier(),FakeCarrier(),p,FakeKit())
        self.assertEqual(z["first"]["Task4"]["rows"][0]["status"],"HOLD_ILLEGAL_GEOMETRY")
        self.assertEqual(z["first"]["Task4"]["nominal_completed"],4)
        self.assertEqual(z["exact_candidate_input_duplicates"]["Task5"],1)

    def test_unbracketed_hold_not_false_result(self):
        ev=Nominal(FakeCarrier(), FakeKit(), shape_checks=False)
        v=root_same_leak(ev, FakeKit.SPEC["reference_device"],20,1.,allow_outside_nominal=False)
        self.assertEqual(v["status"],"HOLD_NOT_BRACKETED")

    def test_inconsistent_totals_reject_reference(self):
        z=compare(FakeCarrier(invalid_total=True),FakeCarrier(),candidates(),FakeKit())
        self.assertEqual(z["first"]["Task2"]["status"],"HOLD_INVALID_REFERENCE_OR_CARRIER")
        self.assertEqual(z["first"]["Task4"]["status"],"HOLD_INVALID_REFERENCE_OR_CARRIER")
        self.assertEqual(z["first"]["Task5"]["nominal_completed"],0)

    def test_csv_fixed_manifest_ignore_stored_predictions(self):
        p=candidates()
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            manifests=[]
            for task,name in (("Task4","task4_stdcell.csv"),("Task5","task5_sram.csv")):
                path=folder/name
                with path.open("w",newline="") as fp:
                    w=csv.DictWriter(fp, fieldnames=list(p[task][0])+["private_old_prediction"])
                    w.writeheader()
                    w.writerows(dict(row,private_old_prediction="DO_NOT_PROCESS") for row in p[task])
                manifests.append(hashlib.sha256(path.read_bytes()).hexdigest()+"  "+name)
            (folder/"MANIFEST.sha256").write_text("\n".join(manifests)+"\n")
            r=load_candidates(folder,FakeKit())
            self.assertEqual(r,p)
            (folder/"task4_stdcell.csv").write_text("tampered")
            with self.assertRaises(ValueError):load_candidates(folder,FakeKit())

if __name__=="__main__":
    unittest.main()

