"""Eight fixed nested scrambles on five prior proposals, no new optimizer or MC."""
import hashlib,time,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';PREV=HERE.parent/'latent_proposal_q4096'
sys.path[:0]=[str(PREV),str(P),str(HERE.parent/'latent_kernel')]
from replay_q4096 import reconstruct,close,need
from hybrid_circuit_model import fit_model as fit_hybrid
import smooth_leakage_circuit_model as sm
from fast_intrinsic_inverse import intrinsic_inverse
SEEDS=tuple(range(271220,271228))

def main():
    t0=time.monotonic();q,prev=reconstruct();ns=q['ns'];x=q['x'];v=q['v'];classes=q['classes'];desc=q['descriptions'];sup=q['sup']
    h=fit_hybrid('kit_area');ns['model']=h
    legacy=json.loads((PREV/'q4096_aggregate.json').read_text())
    delta=ns['delta'];need(delta==.001090908 and ns['leakcap']==3e-9/1.35,'locked cap')
    dlim=np.asarray([6.6 if a=='A' else 6.85 for a in classes]);slim=np.asarray([.75 if a=='A' else .35 for a in classes])
    orig=sm.invert_cp;sm.invert_cp=intrinsic_inverse
    def evaluate(Z):
        ns['leakcap']=3e-9/1.35;s=ns['risk'](x,v,Z)
        ns['leakcap']=3e-9
        try:r=ns['risk'](x,v,Z)
        finally:ns['leakcap']=3e-9/1.35
        need(np.isfinite(s).all() and np.isfinite(r).all(),'finite risk')
        return np.stack([r,s])
    try:
        speed=ns['delay'](x,v);close(speed,[z['B_RBF_fast_speed_ps']for z in legacy['results']],'legacy speed')
        ok=(speed<=dlim)&(sup<=slim);need(ok.all(),'legacy proposal speed/support changed')
        expected=np.array([[[z[k][cap]['fast'] for z in legacy['results']]for cap in ('raw','stress')]for k in ('q1024','q4096')])
        old=np.stack([evaluate(ns['q1024']),evaluate(ns['norm_sob'](12,271208))])
        close(old,expected,'legacy risks')
        vals=[];timing=[]
        for seed in SEEDS:
            t=time.monotonic();Z=ns['norm_sob'](12,seed);need(np.array_equal(Z[:1024],ns['norm_sob'](10,seed)),'nested node fingerprint')
            val=np.stack([evaluate(Z[:1024]),evaluate(Z)]);vals.append(val);timing.append(time.monotonic()-t)
            print('SEED',seed,'counts raw/stress at q1024/q4096',np.sum(val<=np.array([.01,delta])[None,:,None],axis=2).tolist(),flush=True)
    finally:sm.invert_cp=orig;ns['leakcap']=3e-9/1.35
    a=np.stack(vals);thr=np.array([.01,delta])[None,None,:,None];passed=a<=thr
    prior=old<=thr[0]
    rows=[]
    for j,seed in enumerate(SEEDS):
        z={'seed':seed,'wall_s':timing[j]}
        for k,n in enumerate(('q1024','q4096')):
            z[n]={'raw_pass':int(passed[j,k,0].sum()),'stress_pass':int(passed[j,k,1].sum()),
                  'min_raw_headroom':float(np.min(.01-a[j,k,0])),
                  'min_stress_excess':float(np.min(a[j,k,1]-delta)),
                  'classification_disagreement_vs_legacy':int(np.sum(passed[j,k]!=prior[k]))}
        rows.append(z)
    stats={}
    for k,n in enumerate(('q1024','q4096')):
        stats[n]={}
        for ci,cap in enumerate(('raw','stress')):
            qv=a[:,k,ci,:];ran=np.ptp(qv,axis=0);legacyval=old[k,ci]
            stats[n][cap]={'min':float(qv.min()),'max':float(qv.max()),
                           'max_per_point_range':float(ran.max()),'median_per_point_range':float(np.median(ran)),
                           'per_point_range':ran.tolist(),
                           'classification_disagreement_vs_legacy':int(np.sum(passed[:,k,ci,:]!=prior[k,ci])),
                           'max_abs_difference_vs_legacy':float(np.max(np.abs(qv-legacyval))),
                           'pass_count_over_40':int(passed[:,k,ci].sum())}
    nested={cap:{'max_abs_paired_delta':float(np.max(np.abs(a[:,0,i]-a[:,1,i]))),
                 'mean_abs_paired_delta':float(np.mean(np.abs(a[:,0,i]-a[:,1,i]))),
                 'classification_disagreement':int(np.sum(passed[:,0,i]!=passed[:,1,i]))}
            for i,cap in enumerate(('raw','stress'))}
    out={'status':'COMPLETE','points':5,'seeds':list(SEEDS),'legacy_all_matched':True,
         'speed_support_pass_points':int(ok.sum()),'per_seed':rows,'aggregate':stats,'nested':nested,
         'near_threshold_margins':{'raw_min_headroom_all':float(np.min(.01-a[:,:,0])),
                                   'stress_min_excess_all':float(np.min(a[:,:,1]-delta)),
                                   'stress_min_over_target_all':float(np.min(a[:,:,1])/delta),
                                   'raw_max_over_target_all':float(np.max(a[:,:,0])/.01)},
         'wall_s':time.monotonic()-t0,
         'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),HERE/'LOCK.md',PREV/'replay_q4096.py',P/'conditional_logic.py',P/'fast_intrinsic_inverse.py',HERE.parent/'latent_kernel/hybrid_circuit_model.py']}}
    (HERE/'rqmc_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('SUMMARY',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
