"""Fixed WAC-only held endpoint comparison and physical Vt0/K projection."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('pilot','recovered')]
import root_pilot as r,cubic_pilot as c
from mbcfet_kit.compact import CP_KEYS,VDD,ids,id_int,finalize
ALPHA=.1
VIEWS=('lowW','joint','lowWAC','highWAC','random')
ARMS=('raw_CP','direct_endpoint_head','physical_endpoint_projection')
CP_FIXED=tuple(k for k in CP_KEYS if k not in ('K','Vt0'))+('Rs','Cside','Cj','SS')
def need(x,msg):
    if not bool(x):raise RuntimeError(msg)
def masks(d):
    h=[hashlib.sha256(('ASK2027-wac-endpoint-v1:'+str(v)).encode()).hexdigest() for v in d.design_id]
    ix=np.argsort(h)[:160];random=np.zeros(len(d),bool);random[ix]=True
    return {'lowW':(d.W<=d.W.quantile(.2)).to_numpy(),
            'joint':((d.Lg<=d.Lg.quantile(.3))&(d.Tsh>=d.Tsh.quantile(.7))).to_numpy(),
            'lowWAC':(d.wac<=d.wac.quantile(.2)).to_numpy(),
            'highWAC':(d.wac>=d.wac.quantile(.8)).to_numpy(),'random':random}
def feature(d):
    return np.column_stack([r.feature_raw(d),d.wac.to_numpy(float)])
def truth(d):
    y=d[['Ioff','Ion']].to_numpy(float)
    need(np.isfinite(y).all() and np.all(y>0) and np.all(y[:,1]>y[:,0]),'observed endpoints invalid')
    return np.log10(y)
def endpoints(cp):
    f=np.column_stack([ids(cp,0.,VDD),ids(cp,VDD,VDD)])
    need(np.isfinite(f).all() and np.all(f>0),'nonfinite or nonpositive predicted endpoints')
    return np.log10(f)
def valid_cp(cp):
    return all(np.isfinite(cp[k]).all() and np.all(cp[k]>0) for k in CP_KEYS) and np.all(cp['n']>1)
def base_fit(tr,te):
    x=feature(tr);xh=feature(te);sx=StandardScaler().fit(x);x=sx.transform(x);xh=sx.transform(xh)
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    sh=r.shares(tr);z=r.rawz(tr)-c.offset(tr,True);sc=StandardScaler().fit(z);mdl=Ridge(alpha=ALPHA).fit(X,sc.transform(z))
    base=sc.inverse_transform(mdl.predict(Xh))+c.offset(te,True)
    cp=r.decode(base,te.W.to_numpy(),sh);need(valid_cp(cp),'invalid raw CP baseline')
    y=truth(tr);sy=StandardScaler().fit(y);head=Ridge(alpha=ALPHA).fit(X,sy.transform(y));target=sy.inverse_transform(head.predict(Xh))
    need(target.shape==(len(te),2) and np.isfinite(target).all(),'nonfinite endpoint head')
    return cp,target,{'features':int(X.shape[1])}
def project(cp,t):
    n=len(t)
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        I=10.**t
    u=VDD*np.array([0.,1.])[None,:]-I*cp['Rs'][:,None]
    w=VDD-2*I*cp['Rs'][:,None]
    valid=(np.isfinite(I)&(I>0)&np.isfinite(u)&np.isfinite(w)&(w>0)).all(axis=1)&(I[:,1]>I[:,0])
    diag={'rows':n,'invalid_current_or_internal_voltage':int((~valid).sum())}
    if not valid.all():return None,diag
    req=t[:,1]-t[:,0]
    def values(vt):
        d={'Vt0':vt[:,None],'dibl':cp['dibl'][:,None],'n':cp['n'][:,None],'K':np.ones((n,1))}
        q=id_int(d,u,w)
        finite=np.isfinite(q).all(axis=1)&(q>0).all(axis=1)
        with np.errstate(divide='ignore',invalid='ignore'):ratio=np.log10(q[:,1])-np.log10(q[:,0])
        return q,ratio,finite
    lo=np.full(n,1e-9);hi=np.full(n,2.)
    _,rl,vl=values(lo);_,rh,vh=values(hi)
    # A continuous scalar root exists if signs bracket. This does not
    # assert uniqueness, nor identifiability of all compact parameters.
    valid=vl&vh&(rl<req)&(req<rh)
    diag['invalid_strict_ratio_bracket']=int((~valid).sum())
    if not valid.all(): return None,diag
    gap=np.inf
    for _ in range(64):
        mid=.5*(lo+hi);_,rm,vm=values(mid)
        if not vm.all():
            diag['invalid_bisection_internal_current']=int((~vm).sum());return None,diag
        move=rm<req;lo=np.where(move,mid,lo);hi=np.where(move,hi,mid)
    vt=.5*(lo+hi);q,ratio,vm=values(vt)
    K=I[:,0]/q[:,0]
    valid=vm&np.isfinite(vt)&(vt>1e-9)&(vt<2.)&np.isfinite(K)&(K>0)
    diag['invalid_final_parameter']=int((~valid).sum())
    if not valid.all():return None,diag
    out=dict(cp,Vt0=vt,K=K);need(valid_cp(out),'unexpected invalid projected CP')
    pred=endpoints(out);err=np.abs(pred-t)
    diag.update(closure_log_max_abs=float(err.max()),invalid_closure=int(np.sum((err>=1e-5).any(axis=1))),
                ratio_residual_max_abs=float(np.max(np.abs(req-ratio))),
                Vt0_min_V=float(vt.min()),Vt0_max_V=float(vt.max()),
                abs_Vt0_change_mV_p95=float(np.quantile(abs(vt-cp['Vt0']),.95)*1e3),
                abs_logK_change_p95_decades=float(np.quantile(abs(np.log10(K)-np.log10(cp['K'])),.95)),
                other_CP_bitwise_equal=all(np.array_equal(out[k],cp[k]) for k in CP_FIXED))
    if diag['invalid_closure'] or not diag['other_CP_bitwise_equal']:return None,diag
    return out,diag
def summarize(y,f):
    need(y.shape==f.shape and np.isfinite(y).all() and np.isfinite(f).all(),'endpoint score invalid')
    e=f-y;ae=np.abs(e)
    m={}
    for j,k in enumerate(('Ioff','Ion')):
        m[k+'_log_MAE']=float(ae[:,j].mean());m[k+'_log_p95']=float(np.quantile(ae[:,j],.95))
        m[k+'_MARE']=float(np.mean(abs(10.**e[:,j]-1.)))
    m['Ioff_optimism_p95']=float(np.quantile(np.maximum(0.,-e[:,0]),.95))
    m['Ion_optimism_p95']=float(np.quantile(np.maximum(0.,e[:,1]),.95));m['rows']=len(y)
    return m
def gates(b,p):
    out={}
    for k in ('Ioff','Ion'):
        out[k+'_MAE_5pct']=p[k+'_log_MAE']<=.95*b[k+'_log_MAE']
        out[k+'_p95_noninferiority']=p[k+'_log_p95']<=1.05*b[k+'_log_p95']
    out['Ioff_optimism_nonincrease']=p['Ioff_optimism_p95']<=b['Ioff_optimism_p95']
    return {k:bool(v) for k,v in out.items()}
def aggregate(cells,arr,ks,arm):
    if not all(arm in cells[k]['metrics'] for k in ks):return {'incomplete':True}
    rows=[cells[k]['metrics'][arm] for k in ks]
    eq={k:float(np.mean([v[k] for v in rows])) for k in rows[0] if k!='rows'}
    y=np.concatenate([arr[(k,arm)][0] for k in ks]);f=np.concatenate([arr[(k,arm)][1] for k in ks])
    return {'memberships':len(y),'equal_view':eq,'pooled':summarize(y,f)}
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE/'aggregate.json');args=a.parse_args();t=time.perf_counter()
    result={'scope':'WAC-only TRAIN endpoint projection; no hidden/test or MC, not WAC FO3 optimization',
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'same_row_provided_CP':{},'cells':{}}
    arr={};cells=result['cells']
    for pol in 'np':
        d=pd.read_csv(r.KIT/'data'/f'wac_train_{pol}.csv')
        need(len(d)==800 and d.design_id.is_unique and not d[r.GEO+['wac']].duplicated().any(),'WAC train schema')
        supplied=finalize({k:d[k].to_numpy(float) for k in CP_KEYS},d.W.to_numpy())
        need(valid_cp(supplied),'invalid supplied WAC CP')
        result['same_row_provided_CP'][pol]=summarize(truth(d),endpoints(supplied))
        for view,h in masks(d).items():
            label=f'{pol}_{view}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO+['wac']].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO+['wac']].to_numpy()))),'split leakage')
            cp,head,dg=base_fit(tr,te);y=truth(te)
            raw=endpoints(cp);metrics={'raw_CP':summarize(y,raw),'direct_endpoint_head':summarize(y,head)}
            arr[(label,'raw_CP')]=(y,raw);arr[(label,'direct_endpoint_head')]=(y,head)
            cand,proj=project(cp,head)
            rec={'train':len(tr),'held':len(te),'fit':dg,'projection':proj,'metrics':metrics,'status':'HOLD'}
            if cand is not None:
                pred=endpoints(cand);metrics['physical_endpoint_projection']=summarize(y,pred)
                arr[(label,'physical_endpoint_projection')]=(y,pred);rec['gates']=gates(metrics['raw_CP'],metrics['physical_endpoint_projection']);rec['status']='PASS' if all(rec['gates'].values()) else 'FAIL'
            cells[label]=rec
            print(label,json.dumps({'status':rec['status'],'projection':proj,'metrics':metrics,'gates':rec.get('gates')},allow_nan=False),flush=True)
    keys=list(cells)
    groups={'all10':keys,'depth4':[k for k in keys if 'WAC' in k],'geometry4':[k for k in keys if k.split('_')[1] in ('lowW','joint')],'random2':[k for k in keys if k.endswith('_random')]}
    result['aggregate']={g:{m:aggregate(cells,arr,ks,m) for m in ARMS} for g,ks in groups.items()}
    result['all_cells_pass']=all(v['status']=='PASS' for v in cells.values())
    result['elapsed_seconds']=time.perf_counter()-t
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result['aggregate'],indent=2))
if __name__=='__main__':main()
