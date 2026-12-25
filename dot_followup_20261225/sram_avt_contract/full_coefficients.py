"""Full-data descriptive AVT using unchanged offset_RBF local-variance residual recipe."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vt_offset_task3'))
import vt_offset_task3 as q

def main():
    stats={}
    for p in 'np':
        d=pd.read_csv(q.KIT/'data'/f'device_train_{p}.csv');g=pd.read_csv(q.KIT/'data'/f'mc_train_{p}_inputs.csv');s=pd.read_csv(q.KIT/'data'/f'mc_samples_train_{p}.csv').sort_values(['design_id','sample'])
        assert len(d)==1200 and len(g)==80 and len(s)==3200 and not s.duplicated(['design_id','sample']).any()
        assert s.groupby('design_id').size().eq(40).all() and set(s.design_id)==set(g.design_id)
        y=np.stack([s.loc[s.design_id.eq(m),'Vtsat'].to_numpy() for m in g.design_id]);Y=y.var(axis=1,ddof=1);cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        pred,_=q.fit(d,cols);jac=[]
        for key in q.KEYS:
            plus=g.copy();minus=g.copy();sd=q.local[key+'_nm'];plus[key]+=.1*sd;minus[key]-=.1*sd
            jac.append((q.values(pred(plus)[2])[:,0]-q.values(pred(minus)[2])[:,0])/.2)
        geom=np.sum(np.column_stack(jac)**2,axis=1)
        inv=1/(2*q.NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        aN=max(0.,float(np.dot(inv,Y)/np.dot(inv,inv)));aR=max(0.,float(np.dot(inv,Y-geom)/np.dot(inv,inv)));assert aN>=aR>0
        stats[p]={'AVT_residual_V_um':float(np.sqrt(aR)),'AVT_naive_V_um':float(np.sqrt(aN)),'AVT_residual_mV_um':float(np.sqrt(aR)*1000),'AVT_naive_mV_um':float(np.sqrt(aN)*1000),'geometry_SD_mean_mV':float(np.sqrt(geom).mean()*1000),'mean_geometry_fraction_of_observed_variance':float((geom/Y).mean()),'negative_observed_minus_geom_count':int(((Y-geom)<0).sum())}
    out={'scope':'full nominal 1200 plus all80 supplied groups per polarity, offset model and fixed geometry FD residual recipe; in-sample descriptive coefficient, no SRAM outcome used','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'FULL_LOCK.md').read_bytes()).hexdigest(),'coefficient':stats}
    (HERE/'full_coefficients.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
