"""Synthetic only: repeated IDs deliberately test deduplication, not actual H11 evidence."""
import copy,json,unittest
from decimal import Decimal as D
import h11_shelf as H
MH='a'*64;SH='b'*64;LH='c'*64

def fixture():
    ids=[f'synthetic-{i:03}'for i in range(200)];m={'schema':H.MF,'original_source_receipt_id':'synthetic-source','original_source_sha256':'d'*64,'groups':[{'group_id':f'g{i:03}','design_ids':ids.copy()}for i in range(220)]}
    s={'schema':H.SF,'manifest_sha256':MH,'judge_id':'j','failure_event_id':'wm','reference_area':100,'flags':dict.fromkeys(H.SELECT_FLAGS,True),'designs':[]}
    for j,i in enumerate(ids):s['designs'].append({'design_id':i,'area':D('96.13')if j==0 else D('96.30')if j==1 else 99,'legal':True,'rm_mean_mv':6,'rm_sd_mv':1,'wm_mean_mv':6,'wm_sd_mv':1,'read_median_ua':30,'bitline_mean_mv':D('4.5')if j==0 else D('5.1'),'bitline_sd_mv':1,'selection_receipt_id':f's{j}','selection_tape_id':'selection-A','selection_draws':50})
    return m,s

def held(s,lock):
    used={x[k]for x in lock['choices']for k in ('incumbent','proposal')};h={'schema':H.HF,'selection_lock_sha256':LH,'judge_id':'j','failure_event_id':'wm','proposal_protocol_id':'is-proto','uncertainty_protocol_id':'simultaneous-proto','simultaneous_confidence_level':D('.95'),'flags':dict.fromkeys(H.HELD_FLAGS,True),'risk_receipts':[],'ledger':[]}
    for j,r in enumerate(s['designs']):
        i=r['design_id'];ok=i in used;ri=f'held{j}'if ok else None
        if ok:h['risk_receipts'].append({'design_id':i,'phase':'held','risk_receipt_id':ri,'tape_ids':['held-B'],'draws':100,'judge_id':'j','failure_event_id':'wm','proposal_protocol_id':'is-proto','uncertainty_protocol_id':'simultaneous-proto','estimate':D('2e-5')if j==0 else D('2e-7'),'lower':D('1e-5')if j==0 else D('1e-7'),'upper':D('3e-5')if j==0 else D('4e-7')})
        h['ledger'].append({'design_id':i,'selection_receipt_id':r['selection_receipt_id'],'held_risk_receipt_id':ri,'prior_draws':0,'selection_draws':50,'held_draws':100 if ok else 0,'other_draws':0,'total_draws':150 if ok else 50})
    return h

class TestH11(unittest.TestCase):
    def setUp(self):self.m,self.s=fixture()
    def frozen(self):return H.freeze_selection(self.m,MH,self.s,SH)[0]
    def evaluate(self,l,h):return H.evaluate(self.m,MH,self.s,SH,l,LH,lambda:h)
    def test_full_220x200_reused_ids_and_paired_bounds(self):
        l=self.frozen();self.assertTrue(l['summary']['ready_for_held']);self.assertEqual(l['summary']['memberships'],44000);self.assertEqual(l['summary']['unique_designs'],200);self.assertTrue(all(x['incumbent']=='synthetic-000'and x['proposal']=='synthetic-001'for x in l['choices']))
        o=self.evaluate(l,held(self.s,l));p=o['paired'];self.assertEqual(o['held_receipt_designs'],2);self.assertEqual(p['mean_area_loss_pp'],.17);self.assertEqual(p['incumbent_to_proposal_mean_risk_point_ratio'],100);self.assertEqual(p['conservative_mean_ratio_lower'],25);self.assertTrue(p['paired_mean_point_target']);self.assertTrue(p['paired_mean_simultaneous_interval_supported_target']);self.assertEqual(p['group_joint_interval_supported_count'],220);self.assertEqual(p['per_group_area_loss_pp_quantiles'],{'p10':.17,'median':.17,'p90':.17});self.assertEqual(p['positive_per_group_point_risk_ratio_quantiles'],{'p10':100.,'median':100.,'p90':100.});self.assertEqual(p['positive_per_group_point_risk_ratio_count'],220);self.assertEqual(p['zero_or_undefined_per_group_point_ratio_excluded_count'],0);self.assertTrue(o['absolute_single_frontier_diagnostic'].startswith('NOT_EVALUATED'));self.assertNotIn('synthetic-',json.dumps(o))
    def test_no_eligible_counts_and_never_load_held(self):
        for r in self.s['designs']:r['bitline_mean_mv']=D('5.099999999')
        l=self.frozen();self.assertEqual(l['summary']['missing_eligible_groups'],220);o=H.evaluate(self.m,MH,self.s,SH,l,LH,lambda: self.fail('held read before fixed eligible lock'));self.assertEqual(o['status'],'HOLD_SELECTION');self.assertIsNone(o['paired'])
    def test_ineligible_original_membership_holds_not_discard(self):
        self.s['designs'][199]['read_median_ua']=D('29.9999');l=self.frozen();self.assertEqual(l['summary']['original_nonpassing_memberships'],220);self.assertFalse(l['summary']['ready_for_held'])
    def test_area_tie_lexicographic_no_risk(self):
        self.s['designs'][2]['area']=D('96.30');l=self.frozen();self.assertEqual(l['summary']['proposal_area_tie_groups'],220);self.assertEqual(l['choices'][0]['proposal'],'synthetic-001')
    def test_exact_threshold_and_zero_sd_rejected(self):
        self.s['designs'][1]['bitline_mean_mv']=D('5.0999999999');l=self.frozen();self.assertEqual(l['choices'][0]['proposal'],'synthetic-002');self.s['designs'][0]['rm_sd_mv']=0
        with self.assertRaises(H.ContractError):self.frozen()
    def test_manifest_coverage(self):
        self.m['groups'].pop()
        with self.assertRaises(H.ContractError):self.frozen()
    def test_group_duplicate(self):
        self.m['groups'][0]['design_ids'][1]=self.m['groups'][0]['design_ids'][0]
        with self.assertRaises(H.ContractError):self.frozen()
    def test_unknown_design_and_hidden_held_fields(self):
        self.s['designs'][0]['risk']=D('.1')
        with self.assertRaises(H.ContractError):self.frozen()
        self.s['designs'][0].pop('risk');self.s['designs'].pop()
        with self.assertRaises(H.ContractError):self.frozen()
    def test_lock_mutation_before_held(self):
        l=self.frozen();l['choices'][0]['proposal']='synthetic-003'
        with self.assertRaises(H.ContractError):H.evaluate(self.m,MH,self.s,SH,l,LH,lambda:self.fail('held read despite changed lock'))
    def test_missing_held_receipt(self):
        l=self.frozen();h=held(self.s,l);h['risk_receipts'].pop()
        with self.assertRaises(H.ContractError):self.evaluate(l,h)
    def test_held_overlap_or_event_or_proposal(self):
        l=self.frozen()
        for key,v in [('tape_ids',['selection-A']),('failure_event_id','wrong'),('proposal_protocol_id','other')]:
            h=held(self.s,l);h['risk_receipts'][0][key]=v
            with self.assertRaises(H.ContractError):self.evaluate(l,h)
    def test_lifetime_unknown_and_over_cap_fail(self):
        l=self.frozen();h=held(self.s,l);h['ledger'][0]['prior_draws']=None;h['ledger'][0]['total_draws']=None;self.assertEqual(self.evaluate(l,h)['status'],'HOLD_RECEIPTS_OR_BUDGET');h=held(self.s,l);h['ledger'][199]['prior_draws']=2000;h['ledger'][199]['total_draws']=2050;self.assertEqual(self.evaluate(l,h)['status'],'HOLD_RECEIPTS_OR_BUDGET')
    def test_missing_ledger_or_charge_mismatch(self):
        l=self.frozen();h=held(self.s,l);h['ledger'].pop()
        with self.assertRaises(H.ContractError):self.evaluate(l,h)
        h=held(self.s,l);h['ledger'][0]['held_draws']=0
        with self.assertRaises(H.ContractError):self.evaluate(l,h)
    def test_point_not_interval_supported(self):
        l=self.frozen();h=held(self.s,l);h['risk_receipts'][0]['lower']=D('1e-7');o=self.evaluate(l,h);self.assertTrue(o['paired']['paired_mean_point_target']);self.assertFalse(o['paired']['paired_mean_simultaneous_interval_supported_target']);h['flags']['simultaneous_bounds_valid_for_all_selected_verified']=False;self.assertIsNone(self.evaluate(l,h)['paired'])
    def test_zero_point_never_infinite_and_zero_upper_rejected(self):
        l=self.frozen();h=held(self.s,l);r=h['risk_receipts'][1];r['estimate']=r['lower']=0;o=self.evaluate(l,h);self.assertIsNone(o['paired']['incumbent_to_proposal_mean_risk_point_ratio']);self.assertFalse(o['paired']['paired_mean_point_target']);self.assertEqual(o['paired']['group_zero_risk_point_count'],220);self.assertIsNone(o['paired']['positive_per_group_point_risk_ratio_quantiles']);self.assertEqual(o['paired']['zero_or_undefined_per_group_point_ratio_excluded_count'],220);r['upper']=0
        with self.assertRaises(H.ContractError):self.evaluate(l,h)
    def test_bad_json_duplicate_nan(self):
        for raw in ('{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises(H.ContractError):H.decode(raw)
    def test_false_selection_provenance_no_held(self):
        self.s['flags']['original_manifest_verified']=False;l=self.frozen();self.assertFalse(l['summary']['ready_for_held']);self.assertEqual(H.evaluate(self.m,MH,self.s,SH,l,LH,lambda:self.fail('unexpected held access'))['status'],'HOLD_SELECTION')
if __name__=='__main__':unittest.main(verbosity=2)
