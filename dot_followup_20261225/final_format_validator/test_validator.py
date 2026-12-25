"""Fixtures are transient, intentionally synthetic and not candidate predictions."""
import copy
import os
import csv
import json
import pathlib
import tempfile
import unittest
from validator import audit,FILES,SHAPES,read_csv,read_ids

def kit_path():
    if os.environ.get('ASK_TRACK1_KIT'):
        return pathlib.Path(os.environ['ASK_TRACK1_KIT'])
    for root in pathlib.Path(__file__).resolve().parents:
        candidate=root/'track1_in/extracted'
        if candidate.is_dir():
            kits=[p for p in candidate.iterdir() if (p/'data/spec.json').is_file()]
            if len(kits)==1:return kits[0]
    raise RuntimeError('Set ASK_TRACK1_KIT to authorized extracted starterkit path')
KIT=kit_path()
SPEC=json.loads((KIT/'data/spec.json').read_text())
def fixtures(tmp):
    paths={}
    for task,name in FILES.items():
        h,_=read_csv(KIT/'submission_templates'/name)
        if task in (1,3):
            ids=read_ids(KIT,'device_test' if task==1 else 'mc_test')
            rs=[{**dict.fromkeys(h,1),'design_id':d,'type':typ} for d,typ in ids]
        elif task==2:
            rs=[{**dict.fromkeys(h,1),'rank':i,'knob':s['label']} for i,s in enumerate(SPEC['knob_steps'],1)]
        elif task in (4,5):
            # Synthetic same-row placeholders suffice for structural fixture,
            # deliberately no physics/safety or unique-design certification.
            rs=[{**dict.fromkeys(h,20),**SPEC['reference_device'],'rank':i} for i in range(1,6)]
        else:
            rs=[dict(case=c['case'],W=w,best_depth=0.5,delay_change_pct=0)
                for c in SPEC['wac_cases'] for w in SPEC['wac_widths_nm']]
        p=tmp/name
        with p.open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=h)
            writer.writeheader();writer.writerows(rs)
        paths[task]=p
    return paths

class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.dir=pathlib.Path(self.temp.name)
        self.paths=fixtures(self.dir)
    def tearDown(self): self.temp.cleanup()
    def alter(self,task,mutator):
        p=self.paths[task]
        h,rs=read_csv(p);h,rs=mutator(h,rs)
        with p.open('w',newline='',encoding='utf-8') as o:
            w=csv.writer(o);w.writerow(h);w.writerows(rs)
    def result(self): return audit(KIT,self.paths)
    def assertTask(self,t,status,key=None):
        r=self.result()['tasks'][str(t)]
        self.assertEqual(r['status'],status)
        if key: self.assertIn(key,r['structural_errors'])
    def test_pass_only_structure_not_adoption(self):
        r=self.result();self.assertEqual(r['status'],'SIX_CSV_STRUCTURAL_CHECK_ONLY')
        for k in ('official_score_verified','submission_ready','adopted'):self.assertFalse(r[k])
        self.assertIn('actual_hidden_mc_unverified',r['tasks']['4']['diagnostics'])
        self.assertIn('read_current_missing_from_csv_and_not_certified',r['tasks']['5']['diagnostics'])
    def test_real_empty_templates_rejected(self):
        r=audit(KIT,{i:KIT/'submission_templates'/name for i,name in FILES.items()})
        for result in r['tasks'].values():
            self.assertEqual(result['status'],'REJECT_LOCAL')
            self.assertIn('row_count_mismatch',result['structural_errors'])
    def test_missing_task(self):
        del self.paths[6]
        self.assertTask(6,'MISSING');self.assertEqual(self.result()['status'],'INCOMPLETE_OR_STRUCTURAL_FAILURE')
    def test_wrong_header(self):
        self.alter(1,lambda h,r:([*h[:-1],'wrong'],r))
        self.assertTask(1,'REJECT_LOCAL','header_not_exact_template_order')
    def test_id_duplicate(self):
        def bad(h,r):r[-1][:2]=r[0][:2];return h,r
        self.alter(1,bad);self.assertTask(1,'REJECT_LOCAL','duplicate_id_type')
    def test_id_unexpected(self):
        def bad(h,r):r[-1][0]='SYNTHETIC_UNEXPECTED_ID';return h,r
        self.alter(3,bad);self.assertTask(3,'REJECT_LOCAL','unexpected_id_type')
    def test_nonfinite(self):
        def bad(h,r):r[0][2]='inf';return h,r
        self.alter(3,bad);self.assertTask(3,'REJECT_LOCAL','nonfinite_or_missing_numeric_field')
    def test_negative_sigma(self):
        def bad(h,r):r[0][2]='-1';return h,r
        self.alter(3,bad);self.assertTask(3,'REJECT_LOCAL','negative_scored_standard_deviation')
    def test_invalid_knob(self):
        def bad(h,r):r[0][1]='NOT_SPECIFIED';return h,r
        self.alter(2,bad);self.assertTask(2,'REJECT_LOCAL','unknown_knob')
    def test_rank_duplicates(self):
        def bad(h,r):r[0][0]=r[-1][0];return h,r
        self.alter(2,bad);self.assertTask(2,'REJECT_LOCAL','rank_not_1_to_n_permutation')
    def test_invalid_width(self):
        def bad(h,r):r[0][h.index('W_PD')]='26';return h,r
        self.alter(5,bad);self.assertTask(5,'REJECT_LOCAL','nominal_design_bound_violation')
    def test_contact(self):
        def bad(h,r):r[0][h.index('Lg')]='16';r[0][h.index('Tsp')]='9';return h,r
        # Contact min at this documented nominal corner =9nm, still independent individual bounds.
        self.alter(4,bad);self.assertTask(4,'REJECT_LOCAL','nominal_contact_length_violation_rows')
    def test_depth(self):
        def bad(h,r):r[0][h.index('best_depth')]='1.001';return h,r
        self.alter(6,bad);self.assertTask(6,'REJECT_LOCAL','wac_depth_outside_0_to_1')
    def test_wac_duplicate(self):
        def bad(h,r):r[0][:2]=r[-1][:2];return h,r
        self.alter(6,bad);self.assertTask(6,'REJECT_LOCAL','duplicate_wac_context')
    def test_ragged(self):
        self.alter(1,lambda h,r:(h,[*r[:-1],r[-1][:-1]]))
        self.assertTask(1,'REJECT_LOCAL','unreadable_or_ragged_csv')
    def test_predictions_not_safety(self):
        def bad(h,r):r[0][h.index('pred_leak_p99_nA')]='3.1';return h,r
        self.alter(4,bad)
        r=self.result()['tasks']['4'];self.assertEqual(r['status'],'STRUCTURALLY_READABLE_NOT_ADOPTED')
        self.assertIn('model_column_raw_leak_above_spec_rows',r['diagnostics'])

if __name__=='__main__':unittest.main(verbosity=2)
