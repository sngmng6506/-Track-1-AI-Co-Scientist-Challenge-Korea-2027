"""Frozen prior candidate local held nominal device residual support."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,hashlib,json,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
import root_pilot as r
from mbcfet_kit.compact import BOUNDS,process_ok,VDD,VD_GRID
MINCOUNT=10
MINFOLDS=3
CAND=HERE.parent/'logic_priority_candidate/private_frozen_candidate.npz'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def candidate():
    with np.load(CAND,allow_pickle=False)as f:
        x=f['x'];v=f['Vth0'];k=tuple(f['keys'].tolist())
    assert x.shape==(1,8) and v.shape==(1,) and k==('Lg','Tsh','Tis','Tsp','ksp','logN','Wn','Wp') and np.isfinite(x).all() and np.isfinite(v).all()
    dd=dict(zip(k,x[0]));dd['Vth0']=float(v[0])
    a={p:pd.DataFrame([{g:dd[g]if g!='W'else dd['W'+p]for g in r.GEO}],columns=r.GEO)for p in 'np'}
    for p,d in a.items():
        x={g:d[g].to_numpy()for g in r.GEO};assert bool(process_ok(x).all()) and all(((x[g]>=BOUNDS[g][0])&(x[g]<=BOUNDS[g][1])).all()for g in r.GEO)
    return a
def prepare(p,c):
    d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv',usecols=['design_id']+r.GEO)
    assert len(d)==1200 and d.design_id.is_unique and not d[r.GEO].duplicated().any()
    s=StandardScaler().fit(r.feature_raw(d));X=s.transform(r.feature_raw(d));xt=s.transform(r.feature_raw(c))
    D=cdist(X,X);np.fill_diagonal(D,np.inf);q90=float(np.quantile(D.min(1),.9));assert np.isfinite(q90) and q90>0.
    dist=cdist(X,xt).ravel();x={g:d[g].to_numpy()for g in r.GEO}
    legal=process_ok(x)&np.logical_and.reduce([(x[g]>=BOUNDS[g][0])&(x[g]<=BOUNDS[g][1])for g in r.GEO])
    vth_ok=abs(x['Vth0']-float(c.Vth0.iloc[0]))<=.025+1e-12
    near=dist<=q90+1e-12;loc=near&legal&vth_ok
    order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}'.encode()).digest())
    fold=np.empty(len(d),int);fold[order]=np.arange(len(d))%5;assert np.array_equal(np.bincount(fold),np.full(5,240))
    by=np.bincount(fold[loc],minlength=5);occupied=int(np.sum(by>0));count=int(loc.sum())
    exact=(d[r.GEO].to_numpy()==c[r.GEO].to_numpy()).all(1)
    out={'legal_inputs':int(legal.sum()),'q90_radius_rounded':round(q90,6),'nearest_distance_ratio_q90_rounded':round(float(dist.min()/q90),6),
         'within_q90_all_rows':int(near.sum()),'within_q90_legal_rows':int((near&legal).sum()),'within_radius_vth_legal_local':count,
         'occupied_folds':occupied,'per_fold_neighbor_counts':by.tolist(),'exact_eight_coordinate_matches':int(exact.sum()),
         'qualified':count>=MINCOUNT and occupied>=MINFOLDS,'neighborhood_mask_sha256':hashlib.sha256(np.ascontiguousarray(loc,dtype=np.uint8).tobytes()).hexdigest()}
    return d,fold,loc,out
def quantities(y):
    assert y.shape[1]==58 and np.isfinite(y).all() and np.isclose((VD_GRID[3]+VD_GRID[4])/2,VDD/2)
    lo=y[:,35];hi=.5*(y[:,39]+y[:,40]);ie=.5*(lo+hi);assert all((a>0).all()for a in (lo,hi,ie))
    return np.column_stack([lo,hi,ie,y[:,14]])
def score(o,f):
    e=f[:,:3]/o[:,:3]-1.;l=f[:,3]-o[:,3]
    out={k:{'MARE':float(abs(e[:,i]).mean()),'p95_relative':float(np.quantile(abs(e[:,i]),.95)),'signed_relative':float(e[:,i].mean())}for i,k in enumerate(('low_gate_Ieff_component','high_gate_Ieff_component_PWL','Ieff_proxy'))}
    out['logIoff']={'abs_MAE':float(abs(l).mean()),'p95_abs':float(np.quantile(abs(l),.95)),'signed_log_bias':float(l.mean()),'p95_optimism':float(np.quantile(np.maximum(-l,0),.95))}
    return out
def predict(p,v):
    sys.path.insert(0,str(HERE.parent/'task1_vt_offset_repro'))
    from vt_offset_repro import predictions,metric_diff,need,ARMS
    # Existing helper imports task1_oof directory. Keep old fitting unchanged.
    from task1_oof import metrics,errors
    d0,fold,loc,z=v
    d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
    assert d0.equals(d[d0.columns]) and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00' and cols[35]=='Id_vg0.325_vd0.650'
    prior=json.loads((HERE.parent/'task1_vt_offset_oof/aggregate.json').read_text())
    ys=np.empty((len(d),4));pred={a:np.empty_like(ys)for a in ARMS};maxfp=0.
    for j in range(5):
        h=fold==j;tr,te=d.loc[~h],d.loc[h];hx=te[r.GEO].copy();assert set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,hx.to_numpy())))
        arms,er=predictions(tr,hx,cols);assert not er and set(arms)==set(ARMS)
        y=te[cols].to_numpy(float);ys[h]=quantities(y)
        for a in ARMS:
            f=arms[a][1];m=metrics(y,f,errors(y,f));fp=metric_diff(m,prior['cells'][p+'_'+str(j)]['metrics'][a]);assert fp<=1e-10;maxfp=max(fp,maxfp)
            pred[a][h]=quantities(f)
    result={a:{'all':score(ys,f),'local':score(ys[loc],f[loc])}for a,f in pred.items()}
    return {'local_count':int(loc.sum()),'global_count':len(d),'archived_metric_cells_checked':5*len(ARMS),'archive_max_diff':maxfp,'metrics':result}
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    source=sha(CAND);c=candidate();v={p:prepare(p,c[p])for p in 'np'}
    lock={'candidate_file_sha256':source,'per_polarity':{p:v[p][3]for p in 'np'}}
    lockfile=HERE/'NEIGHBOR_LOCK.json'
    if lockfile.exists():assert json.loads(lockfile.read_text())==lock
    else:lockfile.write_text(json.dumps(lock,indent=2)+'\n')
    print('INPUT_ONLY_NEIGHBOR_LOCK',lock,flush=True)
    result={p:predict(p,v[p])for p in 'np' if lock['per_polarity'][p]['qualified']}
    out={'scope':'frozen candidate retrospective geometry-neighborhood support and held nominal residuals (where qualified); not candidate itself, actual circuit or safety',
         'minimum_neighbors':MINCOUNT,'minimum_occupied_folds':MINFOLDS,'neighbor_lock':lock,'results':result,
         'status':'DESCRIPTIVE_ONLY'if len(result)==2 else 'STOP_SPARSE','source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md')}
    assert sha(CAND)==source
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('OUTCOME_POLARITIES',list(result),flush=True)
if __name__=='__main__':main()
