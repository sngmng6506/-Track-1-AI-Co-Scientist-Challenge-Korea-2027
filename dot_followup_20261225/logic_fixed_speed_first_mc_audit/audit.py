"""Independent aggregate arithmetic, archive class caps, no model or circuit rerun."""
from pathlib import Path
import json, numpy as np, hashlib, subprocess, math
HERE=Path(__file__).resolve().parent;P=HERE.parent;R=P/'logic_fixed_speed_first_mc'
def read(p):return json.loads(Path(p).read_text())
def stat(z):
    z=np.asarray(z,float);return {'min':float(z.min()),'mean':float(z.mean()),'median':float(np.median(z)),'max':float(z.max())}
verify=0;count=0
def eq(x,y):
    global verify,count
    if isinstance(x,dict):assert set(x)==set(y);[eq(x[k],y[k])for k in x]
    elif isinstance(x,list):assert len(x)==len(y);[eq(a,b)for a,b in zip(x,y)]
    elif isinstance(x,(int,float))and not isinstance(x,bool):
        e=abs(x-y);assert e<1e-10,(x,y);verify=max(verify,e);count+=1
    else:assert x==y,(x,y)
def main():
    subprocess.run(['sha256sum','-c',str(R/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    # This archive and current root reconstruct() code consume the exact same prior proposal_transfer ordering.
    q=read(P/'latent_proposal_q4096/q4096_aggregate.json')['results']
    legacy=read(P/'latent_proposal_transfer/proposal_transfer_aggregate.json')['private_point_agnostic_comparison']
    assert len(q)==len(legacy)==5
    for z,p in zip(q,legacy):
        assert z['class']==p['polarity_class'] and z['knob']==p['knob'] and z['speed_cap_ps']==p['speed_cap'] and p['support_pass']
    caps=np.array([z['speed_cap_ps']for z in q]);assert np.isin(caps,[6.6,6.85]).all()
    a=read(R/'PRIVATE_MC_METRICS.json');pub=read(R/'public_summary.json')
    assert hashlib.sha256((R/'old5_mc.py').read_bytes()).hexdigest()==pub['source_sha256'] and hashlib.sha256((R/'LOCK.md').read_bytes()).hexdigest()==pub['lock_sha256']
    ref=read(P/'official_reference_mc/aggregate.json');old=read(P/'offset_proposal_q4096/aggregate.json');con=read(P/'logic_fixed_shortlist_mc/public_summary.json')
    assert old['offset']['q4096']['stress_leq_target']==old['B_RBF']['q4096']['stress_leq_target']==0
    seeds=[271230,271231,271232,271233];modes=['B_RBF','offset_RBF'];N=2000
    T={};D=[];L=[];C=[];E=[];F=[];dref=0;model={}
    for m in modes:
        z=a[m];assert len(z['refs'])==len(z['rows'])==4 and all(len(v)==5 for v in z['rows'])
        rp=[]
        for i,s in enumerate(seeds):
            u=z['refs'][i];v=next(t for t in ref['model_arms'][m]['seeds']if t['seed']==s)
            dref=max(dref,abs(u['p99_leak_nA']-v['p99_leak_nA']),abs(u['p99_fo3_ps']-v['p99_fo3_ps']))
            assert u['counts'][1]==v['leak_gt_3nA_count'] and u['device_checks']==v['device_checks']
            h=u['tape_sha256'];T.setdefault(s,h);assert h==T[s]
            for w in [u]+z['rows'][i]:
                assert w['tape_sha256']==T[s] and 0<w['p99_leak_nA'] and 0<w['p99_fo3_ps'] and np.isfinite(w['p99_leak_nA']) and np.isfinite(w['p99_fo3_ps'])
                assert 0<=w['counts'][1]<=w['counts'][2]<=w['counts'][0]<=N
                for p in 'np':assert w['device_checks'][p]['valid_cp_rows']==N and 0<=w['device_checks'][p]['nominal_geometry_box_exit_count']<=N and 0<=w['device_checks'][p]['sample_process_rule_violation_count']<=N
            rp.append(u['p99_fo3_ps'])
        d=np.array([[w['p99_fo3_ps']for w in r]for r in z['rows']]);l=np.array([[w['p99_leak_nA']for w in r]for r in z['rows']]);c=np.array([[w['counts']for w in r]for r in z['rows']]);g=100*(1-d/np.array(rp)[:,None]);s=d<=caps;r=l<=3;e=c[:,:,0]/N<=.001090908
        best=lambda mask:[float(v[m].max())if m.any()else None for v,m in zip(g,mask)]
        p={'raw_pass_seed_counts':r.sum(1).tolist(),'raw_speed_seed_counts':(r&s).sum(1).tolist(),'empirical_stress_speed_seed_counts':(e&s).sum(1).tolist(),'raw_all_seeds':int(r.all(0).sum()),'raw_speed_all_seeds':int((r&s).all(0).sum()),'empirical_stress_all_seeds':int(e.all(0).sum()),'all_seed_relative_gain_pct':stat(g.min(0)),'best_raw_feasible_relative_gain_pct_by_seed':best(r),'best_raw_speed_relative_gain_pct_by_seed':best(r&s),'raw_empirical_exceedance_fraction_mean':float(c[:,:,1].mean()/N),'stress_empirical_exceedance_fraction_mean':float(c[:,:,0].mean()/N),'p99_leak_nA':stat(l.ravel()),'p99_delay_ps':stat(d.ravel())}
        eq(p,pub['models'][m])
        D.append(d);L.append(l);C.append(c);F.append(g)
    D,L,C,F=map(np.array,(D,L,C,F));Rr=L<=3;S=D<=caps;E=C[:,:,:,0]/N<=.001090908;worst=F.min(0)
    r=Rr.all(0);rs=(Rr&S).all(0);es=(E&S).all(0)
    best=lambda mask:[float(v[m].max())if m.any()else None for v,m in zip(worst,mask)]
    j={'both_raw_by_seed':r.sum(1).tolist(),'both_raw_speed_by_seed':rs.sum(1).tolist(),'both_empirical_stress_speed_by_seed':es.sum(1).tolist(),'both_raw_all_seeds':int(r.all(0).sum()),'both_raw_speed_all_seeds':int(rs.all(0).sum()),'both_empirical_stress_speed_all_seeds':int(es.all(0).sum()),'each_seed_any_both_raw_speed':bool(rs.any(1).all()),'retrospective_best_both_raw_feasible_gain_pct_by_seed':best(r),'retrospective_best_both_raw_speed_gain_pct_by_seed':best(rs),'best_worst_seed_both_raw_gain_pct':float(worst[:,r.all(0)].min(0).max())}
    eq(j,pub['joint']);eq(dref,pub['exact_reference_parity_max_abs']);assert len(set(T.values()))==pub['both_model_tape_hash_distinct_count']==4
    eq(con['joint']['A']['both_models_all_seeds_raw_support'],pub['prior_risk_first_16_joint_raw_all_seeds'])
    eq(con['joint']['A']['both_models_all_seeds_raw_and_speed'],pub['prior_risk_first_16_joint_raw_speed_all_seeds'])
    msk=rs.all(0);assert msk.sum()==r.all(0).sum()==1
    # Supplemental scenario gate from private stored values: count criterion and empirical p99 reported distinctly.
    scen_count=C[:,:,:,2]<=20;scen_quantile=L<=2.645
    def extra(mask):
        b=mask.all(0);bs=(mask&S).all(0)
        return {'both_by_seed':b.sum(1).tolist(),'both_speed_by_seed':bs.sum(1).tolist(),'all4_both':int(b.all(0).sum()),'all4_both_speed':int(bs.all(0).sum())}
    ex={'scenario_exceedance_count_le_20':extra(scen_count),'scenario_p99_le_2p645':extra(scen_quantile),'empirical_stress':extra(E)}
    # Aggregate only: no row identity, class of the single cell, geometry, per-seed cell data etc.
    out={'status':'PASS','scope':'Independent private stored metric aggregation; original class caps from two ordered archived results, no reconstruction or simulator rerun','public_numeric_fields_reconciled':count,'max_abs_error':verify,'reference_parity_max_abs':dref,'seed_hashes_distinct':len(set(T.values())),'candidate_calls':int(D.size),'draw_memberships':int(D.size*N),
         'class_histogram':{'A':int((caps==6.6).sum()),'B':int((caps==6.85).sum())},'same_fixed_cell_raw_speed_both_all4_count':int(msk.sum()),'same_fixed_cell_best_worst_seed_gain_pct':float(F[:,:,msk].min((0,1)).max()),'retrospective_best_both_raw_speed_gain_min_pct':float(min(best(rs))),
         'retrospective_best_is_different_than_fixed_cell':bool(min(best(rs))>F[:,:,msk].min()),'supplemental_scenario_and_stress':ex}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
