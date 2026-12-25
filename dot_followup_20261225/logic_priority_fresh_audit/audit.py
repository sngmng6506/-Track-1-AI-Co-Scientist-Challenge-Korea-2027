"""Independent fresh-seed metric arithmetic and fixed-one conditional binomial limits."""
from pathlib import Path
import hashlib,json,subprocess
import numpy as np
from scipy.stats import beta
HERE=Path(__file__).resolve().parent;P=HERE.parent;R=P/'logic_priority_candidate'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(x):
    a=np.asarray(x,float);return {'min':float(a.min()),'mean':float(a.mean()),'median':float(np.median(a)),'max':float(a.max())}
def cp_upper(k,n,alpha):return 1. if k==n else float(beta.ppf(1-alpha,k+1,n-k))
def cp_lower(k,n,alpha):return 0. if k==0 else float(beta.ppf(alpha,k,n-k+1))
maxerr=0;num=0
def eq(x,y):
    global maxerr,num
    if isinstance(x,dict):assert set(x)==set(y);[eq(x[k],y[k])for k in x]
    elif isinstance(x,list):assert len(x)==len(y);[eq(a,b)for a,b in zip(x,y)]
    elif isinstance(x,(int,float))and not isinstance(x,bool):
        e=abs(x-y);assert e<1e-10,(x,y);maxerr=max(e,maxerr);num+=1
    else:assert x==y,(x,y)
def main():
    subprocess.run(['sha256sum','-c',str(R/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    z=read(R/'PRIVATE_FRESH_MC_METRICS.json');pub=read(R/'public_summary.json')
    assert sha(R/'freeze_and_validate.py')==pub['source_sha256'] and sha(R/'LOCK.md')==pub['lock_sha256']
    modes=('B_RBF','offset_RBF');seeds=list(range(271280,271288));assert pub['fresh_seeds']==seeds
    old=read(P/'logic_fixed_speed_first_mc/PRIVATE_MC_METRICS.json');oldcaps=np.array([r['speed_cap_ps']for r in read(P/'latent_proposal_q4096/q4096_aggregate.json')['results']])
    OD=np.array([[[w['p99_fo3_ps']for w in t]for t in old[m]['rows']]for m in modes]);OL=np.array([[[w['p99_leak_nA']for w in t]for t in old[m]['rows']]for m in modes]);OC=np.array([[[w['counts']for w in t]for t in old[m]['rows']]for m in modes]);OR=np.array([[w['p99_fo3_ps']for w in old[m]['refs']]for m in modes])
    qualify=((OL<=3)&(OD<=oldcaps)).all((0,1));assert qualify.sum()==1
    cap=float(oldcaps[qualify][0]);oldhash={w['tape_sha256']for m in modes for w in old[m]['refs']}
    hashes={};D=[];L=[];C=[];G=[];comparison={};bounds={};N=16000
    for j,m in enumerate(modes):
        d=z[m];assert len(d['rows'])==len(d['refs'])==len(seeds)==8
        for s,c,r in zip(seeds,d['rows'],d['refs']):
            assert c['tape_sha256']==r['tape_sha256'] and c['tape_sha256']not in oldhash
            hashes.setdefault(s,c['tape_sha256']);assert hashes[s]==c['tape_sha256']
            for w in (c,r):
                assert np.isfinite(w['p99_fo3_ps']) and w['p99_fo3_ps']>0 and np.isfinite(w['p99_leak_nA']) and w['p99_leak_nA']>0
                assert 0<=w['counts'][1]<=w['counts'][2]<=w['counts'][0]<=2000
                for p in 'np':
                    a=w['device_checks'][p];assert a['valid_cp_rows']==2000 and 0<=a['nominal_geometry_box_exit_count']<=2000 and 0<=a['sample_process_rule_violation_count']<=2000
        l=np.array([w['p99_leak_nA']for w in d['rows']]);v=np.array([w['p99_fo3_ps']for w in d['rows']]);rf=np.array([w['p99_fo3_ps']for w in d['refs']]);cnt=np.array([w['counts']for w in d['rows']]);gain=100*(1-v/rf)
        raw=l<=3;speed=v<=cap;sc=l<=2.645;st=cnt[:,0]<=2
        k=cnt.sum(0)
        exp={'raw_p99_pass_count':int(raw.sum()),'speed_pass_count':int(speed.sum()),'raw_speed_pass_count':int((raw&speed).sum()),'scenario_2p645_p99_speed_pass':int((sc&speed).sum()),'empirical_stress_speed_pass':int((st&speed).sum()),'candidate_leak_p99_nA':stat(l),'candidate_delay_p99_ps':stat(v),'reference_delay_p99_ps':stat(rf),'relative_delay_reduction_pct':stat(gain),'counts_raw':stat(cnt[:,1]),'counts_stress':stat(cnt[:,0]),'counts_scenario':stat(cnt[:,2]),'pooled_model_raw_probability_estimate_pct':float(k[1]/N*100),'mode_conditional_iid_raw_CP_upper95_pct':100*cp_upper(k[1],N,.05),'mode_conditional_iid_stress_CP_upper95_pct':100*cp_upper(k[0],N,.05)}
        eq(exp,pub['by_model'][m]);D.append(v);L.append(l);C.append(cnt);G.append(gain)
        # New bank fixed one, no candidate selection here. Four-proportion two-sided simultaneous CP (8 sides) additionally assesses stress violation.
        lim={}
        for name,i,p0 in [('raw',1,.01),('stress',0,.001090908)]:
            x=int(k[i]);lim[name]={'counts':x,'draws':N,'estimate_pct':100*x/N,'target_pct':100*p0,
                                  'marginal_upper95_pct':100*cp_upper(x,N,.05),
                                  'simultaneous_one_sided_upper95_four_endpoints_pct':100*cp_upper(x,N,.05/4),
                                  'simultaneous_two_sided_interval95_four_endpoints_pct':[100*cp_lower(x,N,.05/8),100*cp_upper(x,N,.05/8)]}
        bounds[m]=lim
        oldcount=OC[j,:,qualify,:].reshape(4,3).sum(0);og=100*(1-OD[j,:,qualify].ravel()/OR[j])
        comparison[m]={'old_model_draws':8000,'fresh_model_draws':N,'old_stress_raw_scenario_rates_pct':(100*oldcount/8000).tolist(),'fresh_stress_raw_scenario_rates_pct':(100*k/N).tolist(),
                       'old_worst_ref_relative_gain_pct':float(og.min()),'fresh_worst_ref_relative_gain_pct':float(gain.min()),
                       'old_max_delay_p99_ps':float(OD[j,:,qualify].max()),'fresh_max_delay_p99_ps':float(v.max()),
                       'old_max_raw_leak_p99_nA':float(OL[j,:,qualify].max()),'fresh_max_raw_leak_p99_nA':float(l.max())}
    D,L,C,G=map(np.array,(D,L,C,G));rawspeed=(L<=3)&(D<=cap)
    eq(int(rawspeed.all(0).sum()),pub['raw_speed_both_seed_count']);eq(bool(rawspeed.all()),pub['raw_speed_both_all8'])
    eq(int(((C[:,:,0]<=2)&(D<=cap)).all(0).sum()),pub['empirical_stress_speed_both_seed_count'])
    eq(int(((L<=2.645)&(D<=cap)).all(0).sum()),pub['both_model_scenario_speed_count'])
    eq(float(G.min()),pub['worst_relative_delay_improvement_pct'])
    eq(int(D.size),pub['candidate_calls']);eq(int(D.size*2000),pub['candidate_draw_memberships']);eq(len(set(hashes.values())),pub['seed_hash_distinct_count'])
    assert D.size==pub['reference_calls']==16 and len(set(hashes.values()))==8 and not pub['original_conditional_stress_gate_pass']
    out={'status':'PASS','scope':'Independent stored per-call aggregate arithmetic, previously frozen selected single candidate; model conditional IID only, no actual quantile reconstruction, no speed exceedance count UCB or physical score','number_numeric_fields_reconciled':num,'max_abs_arithmetic_diff':maxerr,'fresh_distinct_tapes_none_equal_old':True,
         'reference_and_candidate_paired_in_each_mode_seed':True,'candidate_calls':int(D.size),'draw_memberships':int(D.size*2000),'references':int(D.size),'joint_raw_speed_all_8_both':bool(rawspeed.all()),'joint_empirical_stress_speed_count':int(((C[:,:,0]<=2)&(D<=cap)).all(0).sum()),
         'worst_fresh_reference_relative_reduction_pct':float(G.min()),'both_model_fresh_relative_gain_range_pct':stat(G.ravel()),'pointwise_paired_model_p99_delay_difference_ps':stat((D[1]-D[0])),'pointwise_paired_model_p99_raw_leak_difference_nA':stat((L[1]-L[0])),
         'old_vs_fresh':comparison,'binomial_limits':bounds,'no_speed_cp_bound_without_exceedance_count':True}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
