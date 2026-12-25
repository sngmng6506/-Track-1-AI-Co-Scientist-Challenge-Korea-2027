"""Independent frozen offset reproduction with held prediction frame restricted to design inputs."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'latent_kernel'))
from latent_kernel import fit,r,c,need,summarize,gates,pooled
PANELS=('original10','Lg_Tis8','ksp_Tsp8')
ARMS=('B','B_RBF','offset_cubic','offset_RBF')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def masks(d):
    low=lambda x,q:(x<=x.quantile(q)).to_numpy()
    high=lambda x,q:(x>=x.quantile(q)).to_numpy()
    old={v:r.split(d,v)for v in ('lowW','joint','random')}
    old.update(lowVth=low(d.Vth0,.2),highVth=high(d.Vth0,.8))
    corner={a+'Lg_'+b+'Tis':(low(d.Lg,.3) if a=='low' else high(d.Lg,.7))&(low(d.Tis,.3) if b=='low' else high(d.Tis,.7))for a in ('low','high')for b in ('low','high')}
    spacer={a+'_'+b:low(d[a],.2) if b=='low' else high(d[a],.8) for a in ('ksp','Tsp')for b in ('low','high')}
    return dict(zip(PANELS,(old,corner,spacer)))
def predictions(tr,held_geo,cols):
    # held_geo contains only documented design inputs; no observed outputs.
    need(list(held_geo.columns)==r.GEO and 'Vt0' not in held_geo and 'Vth0' in held_geo)
    arms,diag,err=fit(tr,held_geo,cols);need(set(arms)=={'B','B_RBF'} and not err)
    xsc=StandardScaler().fit(r.feature_raw(tr));x=xsc.transform(r.feature_raw(tr));xh=xsc.transform(r.feature_raw(held_geo))
    pol=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(pol.transform(x))
    X=sp.transform(pol.transform(x));Xh=sp.transform(pol.transform(xh))
    z,_=c.recover(tr,cols);need(z.shape==(len(tr),7))
    v=np.exp(z[:,0])-tr.Vth0.to_numpy();need(v.shape==(len(tr),))
    sy=StandardScaler().fit(v.reshape(-1,1));t=sy.transform(v.reshape(-1,1));ridge=Ridge(alpha=.1).fit(X,t)
    trend=ridge.predict(Xh).reshape(-1,1);e=t-ridge.predict(X).reshape(-1,1)
    need(e.shape==(len(tr),1) and trend.shape==(len(held_geo),1))
    d=pdist(x);ell=np.median(d[d>0]);need(np.isfinite(ell) and ell>0)
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001
    cor=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2))@cho_solve(cho_factor(K),e)
    need(cor.shape==trend.shape)
    base=arms['B_RBF'][0];need(np.array_equal(base[:,1:],arms['B'][0][:,1:]))
    sh=r.shares(tr);errors={}
    for arm,zp in [('offset_cubic',trend),('offset_RBF',trend+cor)]:
        vt=held_geo.Vth0.to_numpy()+sy.inverse_transform(zp).ravel()
        if not(np.isfinite(vt).all() and (vt>1e-9).all() and (vt<2.).all()):
            errors[arm]='HOLD strict threshold domain';continue
        cp=base.copy();cp[:,0]=np.log(vt);need(np.array_equal(cp[:,1:],base[:,1:]))
        de=r.decode(cp,held_geo.W.to_numpy(),sh)
        need(all(np.isfinite(de[k]).all()and(de[k]>0).all()for k in r.CP_KEYS))
        need((de['n']>=1).all())
        arms[arm]=(cp,r.forward(cp,held_geo.W.to_numpy(),sh))
    for cp,f in arms.values():need(cp.shape==(len(held_geo),7) and f.shape==(len(held_geo),58))
    return arms,errors
def metric_diff(a,b):
    if isinstance(a,dict):
        need(a.keys()==b.keys(),'metric keys mismatch')
        return max((metric_diff(a[k],b[k])for k in a),default=0.)
    if isinstance(a,(int,float,bool)) and not isinstance(a,bool):return abs(a-b)
    need(a==b,'non-numeric metric mismatch')
    return 0.
def main():
    oldroot=json.loads((HERE.parent/'task1_vt_offset'/'aggregate.json').read_text())
    refs=dict(original10=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text()),
              Lg_Tis8=json.loads((HERE.parent/'latent_kernel_two_axis'/'two_axis_aggregate.json').read_text()),
              ksp_Tsp8=json.loads((HERE.parent/'latent_kernel_spacer'/'aggregate.json').read_text()))
    grouped={panel:{}for panel in PANELS};qq={panel:{}for panel in PANELS}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00')
        need('Vth0'in r.GEO and 'Vt0'not in r.GEO)
        for panel,view_masks in masks(d).items():
            for label,h0 in view_masks.items():
                heldkeys=set(map(tuple,d.loc[h0,r.GEO].to_numpy()));h=np.array([tuple(x)in heldkeys for x in d[r.GEO].to_numpy()])
                tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy();name=f'{p}_{label}'
                need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))))
                held_geo=te[r.GEO].copy();arms,errors=predictions(tr,held_geo,cols)
                rec={'train':len(tr),'held':len(te),'group_added':int(h.sum()-h0.sum()),'errors':errors,'models':{},'gates':{}}
                for arm,(cp,f) in arms.items():
                    metric,qq[panel][(name,arm)]=summarize(tr,te,cols,f);rec['models'][arm]=metric
                rec['base_archive_max_abs']=max(metric_diff(rec['models'][arm],refs[panel]['cells'][name]['models'][arm])for arm in ('B','B_RBF'))
                need(rec['base_archive_max_abs']<=1e-10,'baseline archive mismatch')
                for arm in ('offset_cubic','offset_RBF'):
                    if arm in arms:rec['gates'][arm]={'vs_B':gates(rec['models'][arm],rec['models']['B']),'vs_B_RBF':gates(rec['models'][arm],rec['models']['B_RBF'])}
                if panel=='original10':
                    root=oldroot['cells'][name];rec['root_archive_max_abs']=max(metric_diff(rec['models'][a],root['models'][a])for a in ARMS)
                    need(rec['root_archive_max_abs']<=1e-10 and rec['gates']==root['gates'],'root archive mismatch')
                grouped[panel][name]=rec
                print(panel,name,json.dumps({a:{k:m[k]for k in ('IV','CV','p95_Ioff','p95_Ioff_optimism')}for a,m in rec['models'].items()}),flush=True)
    result={}
    for panel,cells in grouped.items():
        complete=all(len(v['models'])==4 for v in cells.values())
        ag={a:pooled(cells,list(cells),qq[panel],a)for a in ARMS}if complete else {}
        pass_counts={}
        for a in ('offset_cubic','offset_RBF'):
            pass_counts[a]={}
            for base in ('vs_B','vs_B_RBF'):
                gs=[v['gates'][a][base]for v in cells.values()if a in v['gates']]
                pass_counts[a][base]={'passed':sum(sum(g.values())for g in gs),'total':sum(len(g)for g in gs),'full_cells':sum(all(g.values())for g in gs),'cells':len(cells)}
        result[panel]={'cells':cells,'aggregate':ag,'gate_counts':pass_counts,'complete':complete}
    out={'scope':'Frozen replay all held predictions geometry only; reused TRAIN panels, no blind result or adoption','source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'root_source_sha256':sha(HERE.parent/'task1_vt_offset'/'vt_offset.py'),'panels':result}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('PASS',json.dumps({p:r['gate_counts']for p,r in result.items()}),flush=True)
if __name__=='__main__':main()
