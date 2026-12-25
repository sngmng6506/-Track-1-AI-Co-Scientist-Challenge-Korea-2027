"""Unavailable true-held observed Ioff ceiling, distinct from prediction."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'task1_bias_diagnostics'))
from bias_diagnostics import lk,r,c,score,family_stats,residual,curve_valid
REVIEWS=('IV','CV','composite','p95_Ioff')
def main():
    prior_path=HERE.parent/'task1_bias_diagnostics'/'aggregate.json';prior=json.loads(prior_path.read_text())
    cells={};max_fp=0.
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        lk.need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','schema')
        masks={v:r.split(d,v) for v in lk.VIEWS[:3]}
        masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for view,h in masks.items():
            key=f'{p}_{view}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            lk.need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'split overlap')
            arms,diag,err=lk.fit(tr,te,cols);lk.need(not err and set(arms)=={'B','B_RBF'},'fit')
            y=te[cols].to_numpy(float);W=te.W.to_numpy();sh=r.shares(tr)
            cp_b,f_b=arms['B'];cp_h,f_h=arms['B_RBF']
            lk.need(np.array_equal(cp_b[:,1:],cp_h[:,1:]),'six CP mismatch')
            rec={'held':len(te),'status':'HOLD','metrics':{}}
            for a,(cp,f) in arms.items():
                s=score(f,y);old=prior['cells'][key]['models'][a]['metrics']
                fp=max(abs(s[k]-old[k]) for k in REVIEWS);lk.need(fp<=1e-10,'archive mismatch')
                max_fp=max(max_fp,fp)
                rec['metrics'][a]={'score':s,'branches':family_stats(residual(f,y))}
            # Use frozen six CP + true observed leakage. Invert twice to verify identical result.
            z0,di0=lk.invert_vt(cp_b,W,sh,y[:,14]);z1,di1=lk.invert_vt(cp_h,W,sh,y[:,14])
            rec['inversion']={'B':di0,'B_RBF':di1}
            if z0 is None or z1 is None:cells[key]=rec;continue
            lk.need(di0['other6_bitwise_equal']and di1['other6_bitwise_equal'] and np.array_equal(z0,z1),'oracle six CP fingerprint')
            f0=r.forward(z0,W,sh);curve_valid(f0,z0,sh,W)
            ztrue,_=c.recover(te,cols);o=cp_h.copy();o[:,0]=ztrue[:,0]
            fv=r.forward(o,W,sh);curve_valid(fv,o,sh,W)
            for a,f in [('true_Ioff_oracle',f0),('recovered_Vt0_oracle',fv)]:
                s=score(f,y);rec['metrics'][a]={'score':s,'branches':family_stats(residual(f,y))}
            old_v=prior['cells'][key]['oracles']['B_RBF']['Vt0']['metrics']
            lk.need(max(abs(old_v[k]-rec['metrics']['recovered_Vt0_oracle']['score'][k])for k in REVIEWS)<=1e-10,'Vt archive mismatch')
            rec['true_Ioff_closure_max_abs']=float(np.max(abs(f0[:,14]-y[:,14])));lk.need(rec['true_Ioff_closure_max_abs']<=1e-5,'leakage closure')
            rec['status']='COMPLETE';cells[key]=rec
            print(key,json.dumps({k:v['score'] for k,v in rec['metrics'].items()}),flush=True)
    means={}
    if all(v['status']=='COMPLETE'for v in cells.values()):
        for arm in next(iter(cells.values()))['metrics']:
            m=[v['metrics'][arm] for v in cells.values()]
            means[arm]={'score':{k:float(np.mean([q['score'][k]for q in m]))for k in REVIEWS},
                        'branch_mae':{k:float(np.mean([q['branches'][k]['mae']for q in m]))for k in m[0]['branches']}}
    out={'scope':'true observed held Ioff inserted only into inverse diagnostic, not deployable prediction or estimate of physical device truth',
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
         'prior_aggregate_sha256':hashlib.sha256(prior_path.read_bytes()).hexdigest(),
         'archive_fingerprint_max_abs':max_fp,'cells':cells,'equal_view':means}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(means,allow_nan=False),flush=True)
if __name__=='__main__':main()
