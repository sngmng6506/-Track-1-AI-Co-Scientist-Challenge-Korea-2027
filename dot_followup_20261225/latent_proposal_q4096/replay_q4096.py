"""Same five frozen B proposals, exact B_RBF and numerical intrinsic replay."""
import hashlib,time,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';L=HERE.parent/'local_direction';PREV=HERE.parent/'latent_proposal_transfer'
sys.path[:0]=[str(HERE.parent/'latent_kernel'),str(P)]
import smooth_leakage_circuit_model as sm
from fast_intrinsic_inverse import intrinsic_inverse

def need(x,msg):
    if not bool(x):raise ValueError(msg)
def close(x,y,label):
    need(np.allclose(x,y,rtol=1e-10,atol=1e-12),label+' fingerprint mismatch')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def reconstruct():
    # Exact prior source audited and hash-checked. Execute only the prefix of
    # main up through successful prior B fingerprint checks, not its writer.
    p=PREV/'proposal_transfer.py'
    previous=json.loads((PREV/'proposal_transfer_aggregate.json').read_text())
    need(sha(p)==previous['sha256'][p.name],'previous source changed')
    src=p.read_text();marker="    hybrid=fit_hybrid('kit_area');hs,hr,hd=eval_arm(hybrid)"
    need(src.count(marker)==1,'prior replay split marker mismatch')
    ns={'__file__':str(p),'__name__':'reconstruct_five'}
    exec(compile(src[:src.index(marker)]+'    return locals()\n',str(p),'exec'),ns)
    q=ns['main']()
    need(len(q['x'])==5 and len(q['v'])==5,'five reconstruction')
    return q,previous

def evaluate(ns,model,x,v,nodes,inv=None):
    # Preserve same conditional solver and capture only volatile in-memory VT.
    orig=sm.invert_cp;captures=[];closures=[]
    if inv is not None:
        def checked(cp,y):
            vt,e=inv(cp,y);captures.append(vt.copy());closures.append(float(e));return vt,e
        sm.invert_cp=checked
    ns['model']=model;risk=ns['risk'];delay=ns['delay'];out={}
    try:
        for named,Z in nodes.items():
            times={};ns['leakcap']=3e-9/1.35;t=time.perf_counter();s=risk(x,v,Z);times['stress']=time.perf_counter()-t
            ns['leakcap']=3e-9;t=time.perf_counter();r=risk(x,v,Z);times['raw']=time.perf_counter()-t
            ns['leakcap']=3e-9/1.35
            need(np.isfinite(r).all() and np.isfinite(s).all(),'nonfinite risk')
            out[named]={'stress':s,'raw':r,'risk_wall':times}
        t=time.perf_counter();d=delay(x,v);out['speed_ps']=d;out['speed_wall']=time.perf_counter()-t
        out['closure_max']=max(closures) if closures else None
        return out,captures
    finally:sm.invert_cp=orig;ns['leakcap']=3e-9/1.35

def main():
    start=time.monotonic()
    q,prev=reconstruct();ns=q['ns'];x=q['x'];v=q['v'];classes=q['classes'];desc=q['descriptions'];sup=q['sup']
    b=q['B'];hybrid=q['g']['sm'] # not used; load exact same frozen adapter class
    from hybrid_circuit_model import fit_model as fit_hybrid
    h=fit_hybrid('kit_area')
    nodes={'q1024':ns['q1024'],'q4096':ns['norm_sob'](12,271208)}
    A,_=evaluate(ns,b,x,v,{'q4096':nodes['q4096']})
    cap=q['oldcap'];comb=q['oldcomb']['exact_finalists'][0];raw=q['oldraw']
    Bst=[p['stressed']['q4096_base_proposal'][1] for p in cap['results']]+[comb['exact_risk_proposal'][2]]
    Brw=[p['raw_diagnostic']['q4096_base_proposal'][1] for p in cap['results']]+[raw['independent_Q1024_and_Q4096']['proposal'][1]]
    close(A['q4096']['stress'],Bst,'B q4096 stress');close(A['q4096']['raw'],Brw,'B q4096 raw')
    exact,c0=evaluate(ns,h,x,v,nodes,sm.invert_cp)
    old=prev['private_point_agnostic_comparison']
    close(exact['q1024']['stress'],[a['stress_RBF'] for a in old],'hybrid q1024 stress')
    close(exact['q1024']['raw'],[a['raw_RBF'] for a in old],'hybrid q1024 raw')
    close(exact['speed_ps'],[a['speed_RBF'] for a in old],'hybrid speed')
    fast,c1=evaluate(ns,h,x,v,nodes,intrinsic_inverse)
    need(len(c0)==len(c1) and all(a.shape==b.shape for a,b in zip(c0,c1)),'VT capture mismatch')
    dif=float(max(np.max(np.abs(a-b)) for a,b in zip(c0,c1)));count=sum(a.size for a in c0)
    dlim=np.asarray([6.6 if a=='A' else 6.85 for a in classes]);slim=np.asarray([.75 if a=='A' else .35 for a in classes]);delta=ns['delta']
    def summarize(a):
        return {k:{'raw_leq_1pct':int((a[k]['raw']<=.01).sum()),'stress_leq_target':int((a[k]['stress']<=delta).sum()),
                   'raw_speed_support_joint':int(((a[k]['raw']<=.01)&(a['speed_ps']<=dlim)&(sup<=slim)).sum()),
                   'strict_joint':int(((a[k]['stress']<=delta)&(a['speed_ps']<=dlim)&(sup<=slim)).sum()),
                   'min_stress_over_target':float(a[k]['stress'].min()/delta),
                   'min_raw_over_1pct':float(a[k]['raw'].min()/.01),'max_raw_over_1pct':float(a[k]['raw'].max()/.01)}
                for k in nodes}
    numerical={}
    for k in nodes:
        numerical[k]={}
        for cap in ('stress','raw'):
            threshold=delta if cap=='stress' else .01
            a=exact[k][cap];b=fast[k][cap]
            numerical[k][cap]={'max_abs_risk_difference':float(np.max(np.abs(a-b))),
                              'classes_equal':bool(np.array_equal(a<=threshold,b<=threshold)),
                              'exact_time_s':exact[k]['risk_wall'][cap],'fast_time_s':fast[k]['risk_wall'][cap],
                              'exact_over_fast':exact[k]['risk_wall'][cap]/fast[k]['risk_wall'][cap]}
    records=[]
    for i,(cls,knob) in enumerate(zip(classes,desc)):
        z={'class':cls,'knob':knob,
           'B_q4096_stress':float(A['q4096']['stress'][i]),'B_q4096_raw':float(A['q4096']['raw'][i]),
           'B_RBF_exact_speed_ps':float(exact['speed_ps'][i]),'B_RBF_fast_speed_ps':float(fast['speed_ps'][i]),'speed_cap_ps':float(dlim[i])}
        for k in nodes:
            z[k]={cap:{'exact':float(exact[k][cap][i]),'fast':float(fast[k][cap][i])} for cap in ('stress','raw')}
        records.append(z)
    out={'status':'complete','points':5,'old_B_q1024_B_and_hybrid_q1024_B_RBF_fingerprints':'matched',
         'old_B_q4096_fingerprints':'matched','exact':summarize(exact),'fast':summarize(fast),
         'numerical':numerical,'inversions_captured':count,'vt_max_abs_difference_V':dif,
         'exact_closure_max_abs_decades':exact['closure_max'],'fast_closure_max_abs_decades':fast['closure_max'],
         'speed_max_abs_difference_ps':float(np.max(np.abs(exact['speed_ps']-fast['speed_ps']))),
         'speed_classes_equal':bool(np.array_equal(exact['speed_ps']<=dlim,fast['speed_ps']<=dlim)),
         'results':records,'total_wall_s':time.monotonic()-start,
         'sha256':{f.name:sha(f) for f in [Path(__file__),HERE/'LOCK.md',PREV/'proposal_transfer.py',P/'fast_intrinsic_inverse.py',P/'conditional_logic.py',HERE.parent/'latent_kernel/hybrid_circuit_model.py']}}
    (HERE/'q4096_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('Q4096',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
