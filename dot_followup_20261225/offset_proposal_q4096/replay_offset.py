"""Five immutable B-derived proposals: original B_RBF and direct offset only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,time,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'latent_proposal_q4096'
H=HERE.parent/'latent_kernel'
O=HERE.parent/'task1_vt_offset'
sys.path[:0]=[str(PREV),str(H),str(O)]
import replay_q4096 as replay
from hybrid_circuit_model import fit_model as fit_hybrid
from offset_circuit_model import fit_model as fit_offset

def need(x,msg):
    if not bool(x):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(x,y,label):need(np.allclose(x,y,rtol=1e-10,atol=1e-12),label+' fingerprint mismatch')
def check_cp(ns,h,o,x,v):
    # Same nominal points and four unchanged nodes at fixed indices in q1024.
    # No additional full risk evaluation; check the unchanged non-Vt0 CP path.
    subset=ns['q1024'][[0,1,1022,1023]]
    vr={k:subset[:,j][None,:] for j,k in enumerate(['dLg','dTsh','dW','dTis','dVt'])}
    counts=0;dmax=0.
    for p in 'np':
        for d,z in ((ns['shape_dict'](x,v,'Wn' if p=='n' else 'Wp',False),None),
                    (ns['shape_dict'](x,v,'Wn' if p=='n' else 'Wp'),vr if p=='n' else {k:a for k,a in vr.items() if k!='dVt'})):
            a=h(d,p,z);b=o(d,p,z)
            need(set(a)==set(b),'CP schema mismatch')
            need(all(np.array_equal(a[k],b[k]) for k in a if k!='Vt0'),'non-Vt0 CP mismatch')
            need(all(np.isfinite(b[k]).all() for k in b),'nonfinite CP')
            counts+=int(np.size(b['Vt0']));dmax=max(dmax,float(np.max(abs(a['Vt0']-b['Vt0']))))
    return {'rows_checked':counts,'non_Vt0_bitwise_equal':True,'max_abs_Vt0_difference_V_descriptive':dmax}
def agg_arm(a,sup,dlim,slim,delta,nodes):
    speed=a['speed_ps'];guard=(speed<=dlim)&(sup<=slim)
    out={'speed_pass':int((speed<=dlim).sum()),'support_pass':int((sup<=slim).sum()),
         'speed_range_ps':[float(speed.min()),float(speed.max())],'speed_wall_s':float(a['speed_wall'])}
    for k in nodes:
        r=a[k]['raw'];s=a[k]['stress']
        out[k]={'raw_leq_1pct':int((r<=.01).sum()),'stress_leq_target':int((s<=delta).sum()),
                 'raw_speed_support_joint':int(((r<=.01)&guard).sum()),
                 'strict_joint':int(((s<=delta)&guard).sum()),
                 'min_stress_over_target':float(s.min()/delta),'max_stress_over_target':float(s.max()/delta),
                 'min_raw_over_1pct':float(r.min()/.01),'max_raw_over_1pct':float(r.max()/.01),
                 'raw_mean':float(r.mean()),'stress_mean':float(s.mean()),
                 'risk_wall_s':{k:float(v) for k,v in a[k]['risk_wall'].items()}}
    return out
def paired(a,b,threshold):
    a=np.asarray(a);b=np.asarray(b);diff=b-a
    return {'lower':int((diff<0).sum()),'equal':int((diff==0).sum()),'higher':int((diff>0).sum()),
            'mean_delta':float(diff.mean()),'max_abs_delta':float(np.max(abs(diff))),
            'relative_delta_min_max_pct':[float(100*np.min(diff/a)),float(100*np.max(diff/a))],
            'pass_to_fail':int(((a<=threshold)&(b>threshold)).sum()),
            'fail_to_pass':int(((a>threshold)&(b<=threshold)).sum())}
def main():
    t0=time.monotonic()
    old=json.loads((PREV/'q4096_aggregate.json').read_text());need(old['status']=='complete' and old['points']==5,'prior summary not complete')
    need(sha(PREV/'replay_q4096.py')==old['sha256']['replay_q4096.py'],'prior replay source changed')
    need(sha(H/'hybrid_circuit_model.py')==old['sha256']['hybrid_circuit_model.py'],'prior hybrid source changed')
    need(sha(HERE.parent/'practical'/'conditional_logic.py')==old['sha256']['conditional_logic.py'],'solver source changed')
    q,prev=replay.reconstruct();recon_seconds=time.monotonic()-t0
    ns=q['ns'];x=q['x'];v=q['v'];classes=q['classes'];desc=q['descriptions'];sup=q['sup']
    need(len(x)==5 and len(v)==5 and len(sup)==5 and len(classes)==5,'immutable points count')
    dlim=np.asarray([6.6 if a=='A' else 6.85 for a in classes]);slim=np.asarray([.75 if a=='A' else .35 for a in classes]);delta=ns['delta']
    nodes={'q1024':ns['q1024'],'q4096':ns['norm_sob'](12,271208)}
    t=time.monotonic();h=fit_hybrid('kit_area');fit_h=time.monotonic()-t
    t=time.monotonic();o=fit_offset('kit_area');fit_o=time.monotonic()-t
    a,_=replay.evaluate(ns,h,x,v,nodes)
    records=old['results']
    need(len(records)==5,'prior results count')
    need(all(r['class']==c and r['knob']==d for r,c,d in zip(records,classes,desc)),'class/descriptions mismatch')
    close(a['speed_ps'],[r['B_RBF_exact_speed_ps'] for r in records],'hybrid exact speed')
    for k in nodes:
        for cap in ('raw','stress'):
            close(a[k][cap],[r[k][cap]['exact'] for r in records],'hybrid exact '+k+' '+cap)
    ah=agg_arm(a,sup,dlim,slim,delta,nodes)
    # Explicit old classification parity, not inferred from tolerance alone.
    for name in nodes:
        for k in ('raw_leq_1pct','stress_leq_target','raw_speed_support_joint','strict_joint'):
            need(ah[name][k]==old['exact'][name][k],'old class count mismatch')
    out={'scope':'fixed five prior engineering proposals, no new design or actual MC or score/adoption',
         'points':5,'prior_B_reconstruction_fingerprints':'matched','prior_hybrid_exact_q1024_q4096_speed_fingerprints':'matched',
         'B_RBF':ah,'fit_wall_s':{'B_RBF':fit_h,'offset':fit_o},'reconstruction_wall_s':recon_seconds}
    try:
        cp=check_cp(ns,h,o,x,v)
        b,_=replay.evaluate(ns,o,x,v,nodes)
        out['offset']=agg_arm(b,sup,dlim,slim,delta,nodes)
        out['paired_offset_minus_hybrid']={'speed':paired(a['speed_ps'],b['speed_ps'],dlim),
                                           **{k:{cap:paired(a[k][cap],b[k][cap],delta if cap=='stress' else .01)for cap in ('stress','raw')}for k in nodes}}
        out['speedup_exact_over_offset']={'delay':float(a['speed_wall']/b['speed_wall']),
                                          **{k:{cap:float(a[k]['risk_wall'][cap]/b[k]['risk_wall'][cap])for cap in ('raw','stress')}for k in nodes}}
        out['non_Vt0_cp_preflight']=cp
        out['status']='HOLD_NO_ADOPTION'
    except ValueError as e:
        out['status']='HOLD_OFFSET_DOMAIN_FAILURE';out['offset_error']=str(e)
    out['total_wall_s']=time.monotonic()-t0
    out['sha256']={p.name:sha(p)for p in [HERE/'LOCK.md',Path(__file__),PREV/'replay_q4096.py',H/'hybrid_circuit_model.py',O/'offset_circuit_model.py',HERE.parent/'practical'/'conditional_logic.py']}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
