import copy,math
from cached_decision_audit import decision_audit,bitline_audit,FLAGS,H
def expect_fail(fun):
    try:fun()
    except ValueError:return
    raise AssertionError('expected ValueError')
def fixture(task=4):
    tapes=['s','h1','h2'];gains={'a':3,'b':2,'c':1,'d':1,'e':1,'f':4,'r':0};rows=[]
    for key,g in gains.items():
        ev=[]
        for t in tapes:
            m={'delay_p99_ps':100-g,'leak_p99_na':2.9 if key!='r'else 3.0}if task==4 else {'rm_mean_mv':7,'rm_sd_mv':1,'wm_mean_mv':7,'wm_sd_mv':1,'read_median_ua':35,'bitline_z':5.5}
            ev.append({'tape':t,'judge':'J','draws':400 if t=='s'else 700,'legal':True,'metrics':m})
        r={'design_id':key,'family':key,'prior_draws':0,'other_draws':0,'evals':ev,'area':100-g}
        if task==5:r['risk_receipts']=[{'phase':'held','tape':'risk','draws':200,'estimate':1e-7 if key=='f'else 2e-6}]
        rows.append(r)
    return {'task':task,'judge':'J','flags':dict.fromkeys(FLAGS,True),'selection_tapes':['s'],'held_tapes':['h1','h2'],'rows':rows,'policies':{'incumbent':['a','b','c','d','e'],'proposal':['a','b','c','d','f']},'reference_id':'r','reference_area':100}
def bl_fixture():
    base={'cohort':'boundary','risk_band':'1e-3','legal_geometry':True,'moments':{'rm_mean_mv':7,'rm_sd_mv':1,'wm_mean_mv':6,'wm_sd_mv':1,'read_median_ua':35},'direct':{'n':1000,'rm':0,'wm':1,'union':1},'importance':{'n':100,'all_weights':{'sum':99.1,'sum_sq':99.01},'rm':{'sum':0,'sum_sq':0},'wm':{'sum':.1,'sum_sq':.01},'union':{'sum':.1,'sum_sq':.01}},'other_draws':900,'prior_draws':0,'bitline':{'mean_mv':3.390232306167813,'sd_mv':1,'sign_checks':1000,'sign_mismatches':0}}
    return {'flags':dict.fromkeys(H.FLAGS,True),'bitline_flags':dict.fromkeys(('correction_frozen_disjoint','same_event_sign_checks_complete','bitline_moments_independent_direct'),True),'calibration_receipt_id':'cal','held_receipt_id':'held','rows':[dict(copy.deepcopy(base),design_id=f'syn{i}')for i in range(200)]}
def main():
    r=decision_audit(fixture());assert r['score_gain_gate'] and all(math.isclose(x,1,abs_tol=1e-12)for x in r['paired_proposal_minus_incumbent'])
    x=fixture();x['held_tapes'].append('s');expect_fail(lambda:decision_audit(x))
    x=fixture();x['rows'][0]['prior_draws']=300;assert not decision_audit(x)['score_gain_gate']
    x=fixture();x['rows'][0]['prior_draws']=None;assert not decision_audit(x)['robust_gate_prerequisites_attested']
    x=fixture();x['rows'][0]['evals'][1]['judge']='other';expect_fail(lambda:decision_audit(x))
    x=fixture();x['rows'][0]['evals'].pop();expect_fail(lambda:decision_audit(x))
    x=fixture();x['policies']['proposal'][-1]='a';expect_fail(lambda:decision_audit(x))
    x=fixture();x['rows'][5]['evals'][1]['metrics']['leak_p99_na']=3.0000000001;r=decision_audit(x);assert not r['score_gain_gate'] and math.isclose(r['paired_proposal_minus_incumbent'][0],0,abs_tol=1e-12)
    x=fixture();x['rows'][0]['evals'][1]['draws']=699;expect_fail(lambda:decision_audit(x))
    r=decision_audit(fixture(5));assert r['score_gain_gate'] and r['reserve_availability_gate'] and r['reserve_decision_impact_gate'] and r['risk_tradeoff_point_estimate_gate']
    x=fixture(5);x['rows'][5]['risk_receipts'][0]['tape']='h1';expect_fail(lambda:decision_audit(x))
    x=fixture(5);x['flags']['independent_risk_receipts']=False;r=decision_audit(x);assert r['score_gain_gate'] and not r['reserve_availability_gate'] and not r['risk_tradeoff_point_estimate_gate']
    x=fixture(5);x['rows'][5]['area']=98.5;r=decision_audit(x);assert r['reserve_availability_gate'] and not r['reserve_decision_impact_gate'] and not r['risk_tradeoff_point_estimate_gate']
    b=bitline_audit(bl_fixture());assert b['gate'] and math.isclose(b['groups'][0]['bitline_corrected_expected'],200,rel_tol=1e-12)
    x=bl_fixture();x['rows'][0]['bitline']['sign_mismatches']=1;assert not bitline_audit(x)['gate']
    x=bl_fixture();x['bitline_flags']['correction_frozen_disjoint']=False;assert not bitline_audit(x)['gate']
    x=bl_fixture();x['rows']=x['rows'][:10];assert not bitline_audit(x)['gate']
    x=bl_fixture();x['rows'][0]['prior_draws']=1;assert not bitline_audit(x)['gate']
    x=bl_fixture();x['calibration_receipt_id']='held';expect_fail(lambda:bitline_audit(x))
    x=fixture(5);x['rows'][0]['evals'][0]['draws']=350;x['rows'][0]['risk_receipts'][0]['tape']='h_a';x['rows'][0]['risk_receipts'].append({'phase':'selection','tape':'risk','draws':50,'estimate':2e-6});expect_fail(lambda:decision_audit(x))
    x=fixture(5)
    for r in x['rows']:r['family']='P' if r['design_id'] in x['policies']['proposal'] else 'E'
    assert not decision_audit(x)['risk_tradeoff_point_estimate_gate']
    x=fixture(5)
    for r in x['rows']:
        if r['design_id'] in ('a','b','f'):
            r['area']=97
            r['risk_receipts'][0]['estimate']={'a':2e-6,'b':1e-7,'f':2e-7}[r['design_id']]
    x['policies']['proposal']=['b','c','d','e','f'];z=decision_audit(x);assert math.isclose(z['ratio_incumbent_to_proposal_mean_winner_risk_point_estimate'],.5);assert not z['reserve_decision_impact_gate'] and not z['risk_tradeoff_point_estimate_gate']
    x=fixture(5);x['rows'][5]['risk_receipts'][0]['estimate']=0;assert not decision_audit(x)['reserve_availability_gate']
    x=fixture(5);x['rows'][5]['risk_receipts'][0]['estimate']=1e-320;z=decision_audit(x);assert z['ratio_incumbent_to_proposal_mean_winner_risk_point_estimate'] is None and not z['risk_tradeoff_point_estimate_gate']
    x=bl_fixture()
    for k in H.IS_FLAGS:x['flags'][k]=False
    z=bitline_audit(x);assert z['gate'] and all(g['IS_expected'] is None and g['IS_expected_raw']>0 for g in z['groups'])
    print('SYNTHETIC CHECKS PASS 25 cases; no simulation')
if __name__=='__main__':main()
