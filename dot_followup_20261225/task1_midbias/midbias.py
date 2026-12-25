"""Task1 fixed mid-bias current/Vt0 anchor transfer (provided TRAIN data only)."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import pdist,cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
import latent_kernel as l
r=l.r
MODELS=('B','B_RBF','M','M_BLEND')
MIDX=32

def fingerprint(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def target_head(tr,te,cols):
    assert cols[MIDX]=='Id_vg0.325_vd0.371'
    s=StandardScaler().fit(r.feature_raw(tr));x=s.transform(r.feature_raw(tr));xh=s.transform(r.feature_raw(te))
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    it=tr[cols[MIDX]].to_numpy(float);l.need(np.isfinite(it).all() and np.all(it>0))
    y=np.log10(it)[:,None];ys=StandardScaler().fit(y);target=ys.transform(y);head=Ridge(alpha=l.ALPHA).fit(X,target)
    residual=target-head.predict(X).reshape(-1,1)
    d=pdist(x,'euclidean');d=d[d>0];l.need(len(d)>0 and np.isfinite(d).all());ell=float(np.median(d))
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=l.LAMBDA
    H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2));sol=cho_solve(cho_factor(K,lower=True,check_finite=True),residual,check_finite=True);pred=ys.inverse_transform(head.predict(Xh).reshape(-1,1)+H@sol).ravel()
    l.need(pred.shape==(len(te),) and np.isfinite(pred).all())
    return pred

def inverse(z,W,sh,log_i):
    cp=r.decode(z,W,sh);I=10**log_i
    lo=np.full(len(I),1e-9);hi=np.full(len(I),2.)
    def f(vt):
        q=dict(cp);q['Vt0']=vt
        return r.ids(q,r.VDD/2,r.VD_GRID[4])
    a=f(lo);b=f(hi)
    inv=(~np.isfinite(I))|(I<=0)|(~np.isfinite(a))|(~np.isfinite(b))|(I>=a)|(I<=b)
    diag={'invalid_bracket':int(inv.sum())}
    if inv.any():return None,diag
    for _ in range(48):
        mid=(lo+hi)/2;v=f(mid)
        if not np.isfinite(v).all():return None,{**diag,'nonfinite_inverse':int((~np.isfinite(v)).sum())}
        lua=v>I;lo=np.where(lua,mid,lo);hi=np.where(lua,hi,mid)
    vt=(lo+hi)/2;new=z.copy();new[:,0]=np.log(vt);y=r.forward(new,W,sh)
    e=np.abs(np.log10(y[:,MIDX])-log_i)
    valid=np.isfinite(e)&(e<1e-5)&(vt>1e-9)&(vt<2)
    diag.update(closure_max_decades=float(np.max(e)) if np.isfinite(e).all() else None,invalid_inverse=int((~valid).sum()),six_unchanged=bool(np.array_equal(z[:,1:],new[:,1:])))
    return (new if valid.all() and diag['six_unchanged'] else None),diag

def summarize(tr,te,cols,z,sh):
    W=te.W.to_numpy();cp=r.decode(z,W,sh);l.need(all(np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in r.CP_KEYS) and (cp['n']>=1).all() and (cp['Vt0']>1e-9).all() and (cp['Vt0']<2).all(),'invalid CP')
    f=r.forward(z,W,sh);m,q=l.summarize(tr,te,cols,f)
    y=te[cols].to_numpy(float);e=np.abs(f-y)
    m.update(IdVg_decade=float(e[:,:28].mean()),IdVd_relative=float((e[:,r.IVD]/y[:,r.IVD]).mean()),
        half_Vg_IdVd_relative=float((e[:,29:36]/y[:,29:36]).mean()),
        mid_point_relative=float((e[:,MIDX]/y[:,MIDX]).mean()),
        mid_point_log_MAE=float(np.abs(np.log10(f[:,MIDX])-np.log10(y[:,MIDX])).mean()))
    return m,q

def own_gate(m,b,six):
    g=l.gates(m,b)
    g['p95_Ioff']=m['p95_Ioff']<=b['p95_Ioff']+1e-12
    g['half_Vg_5pct']=m['half_Vg_IdVd_relative']<=.95*b['half_Vg_IdVd_relative']
    g['composite_5pct']=m['composite']<=.95*b['composite']
    g['six_unchanged']=six
    return {k:bool(v) for k,v in g.items()}

def main():
    cells={};qs={};prior=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text())
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];l.need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[MIDX]=='Id_vg0.325_vd0.371')
        mv={v:r.split(d,v) for v in l.VIEWS[:3]};mv.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for v,h in mv.items():
            label=p+'_'+v;tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy();W=te.W.to_numpy();sh=r.shares(tr)
            l.need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'held leakage')
            base,bdiag,err=l.fit(tr,te,cols);l.need(len(base)==2 and not err)
            rec={'train':len(tr),'held':len(te),'models':{},'errors':{},'legacy_vs_B':{},'legacy_vs_B_RBF':{},'own_gates':{},'base_fingerprint':{}}
            for arm,(z,f) in base.items():
                m,q=summarize(tr,te,cols,z,sh);rec['models'][arm]=m;qs[(label,arm)]=q
                ref=prior['cells'][label]['models'][arm];delta=max(abs(m[k]-ref[k]) for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism'));l.need(delta<=1e-10,'archive mismatch '+label+' '+arm);rec['base_fingerprint'][arm]=delta
            z0=base['B_RBF'][0];pred=target_head(tr,te,cols);zmid,diag=inverse(z0, W,sh,pred);rec['mid_inverse']=diag
            if zmid is None:
                rec['errors'].update(M='HOLD inverse',M_BLEND='HOLD inverse')
            else:
                zmix=z0.copy();zmix[:,0]=np.log((np.exp(z0[:,0])+np.exp(zmid[:,0]))/2)
                for arm,z in [('M',zmid),('M_BLEND',zmix)]:
                    try:
                        unchanged=bool(np.array_equal(z[:,1:],z0[:,1:]));l.need(unchanged,'changed other CP')
                        m,q=summarize(tr,te,cols,z,sh);rec['models'][arm]=m;qs[(label,arm)]=q
                        rec['legacy_vs_B'][arm]=l.gates(m,rec['models']['B']);rec['legacy_vs_B_RBF'][arm]=l.gates(m,rec['models']['B_RBF']);rec['own_gates'][arm]=own_gate(m,rec['models']['B_RBF'],unchanged)
                    except ValueError as x:rec['errors'][arm]='HOLD '+str(x)
            cells[label]=rec;print(label,json.dumps({k:{j:m[j] for j in ('IV','CV','composite','half_Vg_IdVd_relative','mid_point_relative','p95_Ioff','p95_Ioff_optimism')} for k,m in rec['models'].items()},allow_nan=False),flush=True)
    agg={};keys=list(cells);decisions={}
    for arm in MODELS:
        if not all(arm in v['models'] for v in cells.values()):continue
        m=l.pooled(cells,keys,qs,arm)
        m['equal_view_curve'].update({k:float(np.mean([v['models'][arm][k] for v in cells.values()])) for k in ('IdVg_decade','IdVd_relative','half_Vg_IdVd_relative','mid_point_relative','mid_point_log_MAE')})
        agg[arm]=m
    gates={}
    for arm in MODELS[2:]:
        if arm not in agg:gates[arm]={'complete':False};continue
        decisions[arm]={}
        for mode in ('grid','continuum'):
            a,b=agg[arm][mode],agg['B_RBF'][mode];decisions[arm][mode+'_safe_optimal_non_decrease']=bool(a['safe_optimal']+1e-12>=b['safe_optimal']);decisions[arm][mode+'_conditional_regret_nonincrease']=bool(a['conditional_regret'] is not None and b['conditional_regret'] is not None and a['conditional_regret']<=b['conditional_regret']+1e-12)
        gates[arm]={v:{'passes':sum(sum(rec[v][arm].values()) for rec in cells.values()),'total':sum(len(rec[v][arm]) for rec in cells.values()),'cells_pass':sum(all(rec[v][arm].values()) for rec in cells.values()),'cells_total':len(cells)} for v in ('legacy_vs_B','legacy_vs_B_RBF','own_gates')}
    result={'scope':'fixed direct mid-bias current KRR head, pure threshold anchor and equal Vt0 blend, retrospective reused TRAIN; no circuit evidence','source_sha256':fingerprint(__file__),'lock_sha256':fingerprint(HERE/'LOCK.md'),'cells':cells,'aggregate':agg,'gate_counts':gates,'own_equal_decision_gates':decisions}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    public={'scope':result['scope'],'source_sha256':result['source_sha256'],'lock_sha256':result['lock_sha256'],'aggregate':agg,'gate_counts':gates,'own_equal_decision_gates':decisions,
            'cells':{k:{'train':v['train'],'held':v['held'],'base_fingerprint':v['base_fingerprint'],'mid_inverse':v['mid_inverse'],'errors':v['errors'],'own_gates':v['own_gates'],'legacy_vs_B':v['legacy_vs_B'],'legacy_vs_B_RBF':v['legacy_vs_B_RBF']} for k,v in cells.items()}}
    (HERE/'public_summary.json').write_text(json.dumps(public,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(agg,allow_nan=False),flush=True)
if __name__=='__main__':main()
