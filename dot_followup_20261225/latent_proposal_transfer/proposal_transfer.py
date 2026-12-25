"""Five immutable former B proposals, frozen-Vth q1024 B_RBF transfer only."""
import sys,hashlib,json,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';L=HERE.parent/'local_direction'
sys.path[:0]=[str(HERE.parent/'latent_kernel'),str(P)]
from hybrid_circuit_model import fit_model as fit_hybrid

def need(x,msg):
    if not bool(x):raise ValueError(msg)
def close(x,y,label):
    need(np.allclose(x,y,rtol=1e-10,atol=1e-12),label+' fingerprint mismatch')
def main():
    t0=time.monotonic()
    oldcap=json.loads((L/'capacitance_transfer_aggregate.json').read_text())
    oldcomb=json.loads((L/'local_descent_aggregate.json').read_text())
    oldraw=json.loads((L/'local_raw_cap_aggregate.json').read_text())
    # Recreate previously frozen combined pair using exact old recipe only,
    # never alter its source/sink, and compare all retained risk fingerprints.
    src=(P/'local_speed_descent.py').read_text()
    sink="(P.parent/'local_direction'/'local_descent_aggregate.json').write_text(json.dumps(results,allow_nan=False,indent=2))"
    need(src.strip().endswith(sink) and src.count(sink)==1,'old source sink')
    g={'__file__':str(P/'local_speed_descent.py'),'__name__':'frozen_prior_combined'}
    exec(compile(src[:src.rindex(sink)],str(P/'local_speed_descent.py'),'exec'),g)
    now=g['results'];need(now['status']=='COMPLETE' and now['selected_count']==oldcomb['selected_count']==1,'combined reconstruction')
    now=now['exact_finalists'][0];ref=oldcomb['exact_finalists'][0]
    need(now['class']==ref['class']=='B' and now['step']==ref['step']==.06,'combined class/step parity')
    for label in ('exact_risk_base','exact_risk_proposal','exact_delay_ps'):
        close(now[label],ref[label],label)
    ns=g['ns'];keys=ns['keys'];c=ns['c'];delta=ns['delta'];need(delta==.001090908 and ns['leakcap']==3e-9/1.35,'conditional solver contract')
    # Same fixed single-knob shapes and old saved Vth restoration differences.
    changes={0:('ksp',-.3),1:('ksp',-.3),3:('Tis',+.4),4:('ksp',-.3)}
    need(len(oldcap['results'])==4 and set(q['opaque'] for q in oldcap['results'])==set(changes),'old cap proposals')
    points=g['points'];shape=g['shape']
    xx=[];vv=[];classes=[];descriptions=[];expect_s=[];expect_r=[];expect_d=[];expect_sup=[]
    for q in oldcap['results']:
        i=q['opaque'];k,step=changes[i];need(q['status']=='TRANSFER_COMPLETE' and q['knob']==k and q['base_frozen_Vth_abs_difference_V']==0 and q['base_frozen_Vth_match'],'cap old complete')
        x=shape[points[i]['index']].copy();x[keys.index(k)]+=step
        # Gain reported in mV is exact native binary-grid difference times 1000.
        v=points[i]['Vth0']+q['Vth0_restored_gain_mV']/1000
        xx.append(x);vv.append(v);classes.append(q['class']);descriptions.append(k)
        expect_s.append(q['stressed']['q1024_base_proposal'][1]);expect_r.append(q['raw_diagnostic']['q1024_base_proposal'][1])
        expect_d.append(q['speed_ps'][1]);expect_sup.append(q['support_prob'][1])
    # Single combined proposal was recreated by old algorithm, not changed.
    xx.append(g['bx'][1].copy());vv.append(g['bv'][1]);classes.append('B');descriptions.append('combined')
    expect_s.append(ref['exact_risk_proposal'][1]);expect_r.append(oldraw['independent_Q1024_and_Q4096']['proposal'][0]);expect_d.append(ref['exact_delay_ps'][1]);expect_sup.append(float(ns['support'](np.asarray(xx[-1])[None,:])[0]))
    x=np.stack(xx);v=np.asarray(vv);bounds=ns['bounds']
    need(x.shape==(5,len(keys)) and v.shape==(5,) and ((x>=bounds[:,0])&(x<=bounds[:,1])).all() and np.all((v>=.25)&(v<=.5)),'five nominal geometries')
    need(c.process_ok({k:x[:,i] for i,k in enumerate(keys) if k not in ('Wn','Wp')}).all(),'process legal')
    sup=ns['support'](x);close(sup,expect_sup,'support')
    B=g['adapter'];risk=ns['risk'];delay=ns['delay']
    def eval_arm(m):
        ns['model']=m
        ns['leakcap']=3e-9/1.35
        s=risk(x,v,ns['q1024']);d=delay(x,v)
        ns['leakcap']=3e-9
        try:r=risk(x,v,ns['q1024'])
        finally:ns['leakcap']=3e-9/1.35
        need(np.isfinite(s).all() and np.isfinite(r).all() and np.isfinite(d).all(),'finite risk/delay')
        return s,r,d
    s,r,d=eval_arm(B)
    close(s,expect_s,'B stress');close(r,expect_r,'B raw');close(d,expect_d,'B delay')
    hybrid=fit_hybrid('kit_area');hs,hr,hd=eval_arm(hybrid)
    dlim=np.asarray([6.60 if a=='A' else 6.85 for a in classes]);slim=np.asarray([.75 if a=='A' else .35 for a in classes])
    def summary(ss,rr,dd):
        return dict(speed_pass=int((dd<=dlim).sum()),support_pass=int((sup<=slim).sum()),
                    raw_pass=int((rr<=.01).sum()),stress_pass=int((ss<=delta).sum()),
                    raw_and_speed_support_pass=int(((rr<=.01)&(dd<=dlim)&(sup<=slim)).sum()),
                    strict_joint_pass=int(((ss<=delta)&(dd<=dlim)&(sup<=slim)).sum()))
    out={'status':'COMPLETE','points':5,'B_fingerprints':'all matched rtol1e-10 atol1e-12','B':summary(s,r,d),'B_RBF':summary(hs,hr,hd),
         'paired_counts':{'raw_lower':int((hr<r).sum()),'stress_lower':int((hs<s).sum()),'delay_lower':int((hd<d).sum())},
         'private_point_agnostic_comparison':[dict(polarity_class=cls,knob=desc,speed_B=float(d[i]),speed_RBF=float(hd[i]),speed_cap=float(dlim[i]),raw_B=float(r[i]),raw_RBF=float(hr[i]),stress_B=float(s[i]),stress_RBF=float(hs[i]),support_pass=bool(sup[i]<=slim[i])) for i,(cls,desc) in enumerate(zip(classes,descriptions))],
         'wall_s':time.monotonic()-t0,
         'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),HERE/'LOCK.md',P/'local_speed_descent.py',P/'conditional_logic.py',P/'smooth_leakage_circuit_model.py',HERE.parent/'latent_kernel/hybrid_circuit_model.py']}}
    (HERE/'proposal_transfer_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('FIVE_PROPOSALS',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
