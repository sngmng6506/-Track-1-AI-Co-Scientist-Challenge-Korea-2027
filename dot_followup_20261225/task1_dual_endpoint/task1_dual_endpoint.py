"""Fixed Task1 log-Ion + retained-log-Ioff physical projection; TRAIN held only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('latent_kernel','wac_endpoint_physical')]
import latent_kernel as l,wac_endpoint_projection as w
r=l.r
VIEWS=l.VIEWS
PARENTS=('B','B_RBF'); DUALS=('B_dual','B_RBF_dual'); ARMS=(*PARENTS,*DUALS)

def need(x,msg):
    if not bool(x):raise RuntimeError(msg)
def ion_head(tr,te,col):
    s=StandardScaler().fit(r.feature_raw(tr));x=s.transform(r.feature_raw(tr));xh=s.transform(r.feature_raw(te))
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    y=tr[col].to_numpy(float)[:,None];sy=StandardScaler().fit(y);reg=Ridge(alpha=.1).fit(X,sy.transform(y));pred=sy.inverse_transform(reg.predict(Xh).reshape(-1,1)).ravel()
    need(pred.shape==(len(te),) and np.isfinite(pred).all(),'head invalid');return pred

def metrics(tr,te,cols,f):
    m,q=l.summarize(tr,te,cols,f);y=te[cols].to_numpy(float);e=np.abs(f-y)
    m.update(IdVg_log_MAE=float(e[:,:28].mean()),IdVd_MARE=float((e[:,r.IVD]/y[:,r.IVD]).mean()),Ion_log_MAE=float(e[:,27].mean()),Ion_log_p95=float(np.quantile(e[:,27],.95)))
    return m,q

def dual(base,f,head,W,shares):
    t=np.column_stack([f[:,14],head]);cp=r.decode(base,W,shares)
    out,dg=w.project(cp,t)
    if out is None:return None,dg
    z=base.copy();z[:,0]=np.log(out['Vt0']);z[:,3]=np.log(out['K'])
    keep=[1,2,4,5,6];dg['other_five_encoded_bitwise']=bool(np.array_equal(z[:,keep],base[:,keep]))
    f2=r.forward(z,W,shares);closure=np.abs(f2[:,[14,27]]-t)
    dg['curve_endpoint_closure_max_abs']=float(closure.max());dg['leakage_anchor_drift_max_decades']=float(closure[:,0].max())
    if not (dg['other_five_encoded_bitwise'] and (closure<1e-5).all()):return None,dg
    return f2,dg

def own_gates(m,b,dg):
    old=l.gates(m,b)
    old['p95_Ioff_retained']=m['p95_Ioff']<=b['p95_Ioff']+1e-7
    old['p95_Ioff_optimism_retained']=m['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-7
    old['Ion_log_MAE_improvement']=m['Ion_log_MAE']<=.95*b['Ion_log_MAE']
    old['other_five_encoded_bitwise']=dg['other_five_encoded_bitwise']
    old['strict_endpoint_closure']=dg['curve_endpoint_closure_max_abs']<1e-5
    del old['p95_Ioff'];del old['p95_Ioff_optimism']
    return {k:bool(v) for k,v in old.items()}

def main():
    ref=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text());cells={};qq={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00' and cols[27]=='logId_vd0.65_vg0.65','dataset schema')
        mask={v:r.split(d,v) for v in VIEWS[:3]};mask.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for v,h in mask.items():
            label=f'{p}_{v}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'held leak')
            base,dg,err=l.fit(tr,te,cols);rec=dict(train=len(tr),held=len(te),models={},projection={},errors=err,parents_fingerprint={},strict_vs_B={},own_parent={})
            head=ion_head(tr,te,cols[27]);sh=r.shares(tr);W=te.W.to_numpy()
            for parent,dname in zip(PARENTS,DUALS):
                need(parent in base,'parent HOLD unexpected')
                z,f=base[parent];m,q=metrics(tr,te,cols,f);rec['models'][parent]=m;qq[(label,parent)]=q
                prev=ref['cells'][label]['models'][parent];diff=max(abs(m[k]-prev[k]) for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism'));need(diff<=1e-10,'parent fingerprint failed');rec['parents_fingerprint'][parent]=diff
                f2,dp=dual(z,f,head,W,sh);rec['projection'][dname]=dp
                if f2 is None:rec['errors'][dname]='projection HOLD';continue
                try:
                    cand,q2=metrics(tr,te,cols,f2);rec['models'][dname]=cand;qq[(label,dname)]=q2
                    rec['strict_vs_B'][dname]=l.gates(cand,rec['models']['B']);rec['own_parent'][dname]=own_gates(cand,m,dp)
                except ValueError as ex:rec['errors'][dname]=str(ex)
            cells[label]=rec
            print(label,json.dumps(dict(errors=rec['errors'],metrics={k:{j:t[j] for j in ('IV','CV','composite','Ion_log_MAE','p95_Ioff')} for k,t in rec['models'].items()},own=rec['own_parent'],strict=rec['strict_vs_B']),allow_nan=False),flush=True)
    agg={};keys=list(cells)
    for arm in ARMS:
        if all(arm in c['models'] for c in cells.values()):
            g=l.pooled(cells,keys,qq,arm);g['equal_view_curve'].update({k:float(np.mean([c['models'][arm][k] for c in cells.values()])) for k in ('Ion_log_MAE','Ion_log_p95','IdVg_log_MAE','IdVd_MARE')});agg[arm]=g
    decision={}
    for par,du in zip(PARENTS,DUALS):
        if du not in agg:continue
        decision[du]={}
        for mode in ('grid','continuum'):
            a,b=agg[du][mode],agg[par][mode];decision[du][mode+'_safe_optimal_non_decrease']=bool(a['safe_optimal']+1e-12>=b['safe_optimal']);decision[du][mode+'_conditional_regret_nonincrease']=bool(a['conditional_regret'] is not None and b['conditional_regret'] is not None and a['conditional_regret']<=b['conditional_regret']+1e-12)
    out=dict(scope='Task1 frozen B/B_RBF retained predicted Ioff plus direct cubic Ion physical projection, TRAIN development views only; no adoption or true circuit validation',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),lock_sha256=hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),cells=cells,aggregate=agg,own_pooled_decision_gates=decision)
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('AGGREGATE',json.dumps(agg,allow_nan=False),flush=True)
if __name__=='__main__':main()
