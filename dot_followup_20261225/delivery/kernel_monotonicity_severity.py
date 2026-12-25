"""Descriptive magnitude follow-up for already fixed direct predictors.

No model or selection changes. Same held views, aggregate-only. Fixed row-wise
largest downward adjacent relative step (max(0,1-y_next/y_prev)), summarize
fraction >0.1% and >1%, p50/p95/max, including zero violation rows. B's existing
zero violation counts make an extra B refit unnecessary. No hidden inputs.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
import kernel_competitor as k
HERE=Path(__file__).resolve().parent
def summary(a):
    # All values represent fractions from zero to one.
    return {'memberships':len(a),'p50':float(np.quantile(a,.5)),'p95':float(np.quantile(a,.95)),
            'max':float(a.max()),'gt_0p1percent':int((a>.001).sum()),'gt_1percent':int((a>.01).sum())}
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE/'artifacts'/'kernel_monotonicity_severity.json');args=a.parse_args()
    records={}
    for pol in 'np':
        d=pd.read_csv(k.r.KIT/'data'/f'device_train_{pol}.csv')
        cols=[name for name in d if name.startswith(('logId_','Id_','Cgg_'))]
        masks=k.masks(d);masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for view,h in masks.items():
            label=f'{pol}_{view}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            z,zh,X,Xh=k.features(tr,te);ft,fk,_=k.direct_kernel(tr,cols,z,zh,X,Xh)
            for m,f in [('trend',ft),('RBF',fk)]:
                k.compatibility(f)
                arr=np.log10(f[:,44:58])
                cv=np.max(np.maximum(0,1-10.**np.diff(arr,axis=1)),axis=1)
                iv=np.max(np.maximum(0,1-10.**np.diff(f[:,:14],axis=1)),axis=1)
                records[(label,m)]={'CggVg':cv,'IdVg_lowVd':iv}
    groups={'primary1873':[x for x,m in records if m=='RBF' and x.split('_',1)[1] in k.VIEWS],
            'aligned2137':[x for x,m in records if m=='RBF' and x.split('_',1)[1] in (*k.VIEWS[:3],'lowVth','highVth')],
            'Vth960':[x for x,m in records if m=='RBF' and x.split('_',1)[1] in ('lowVth','highVth')]}
    result={'purpose':'physical monotonicity defect magnitudes only, not new method tuning or candidate selection',
            'kernel_source_sha256':hashlib.sha256((HERE/'kernel_competitor.py').read_bytes()).hexdigest(),
            'aggregate':{g:{m:{q:summary(np.concatenate([records[(x,m)][q] for x in ks])) for q in ('CggVg','IdVg_lowVd')} for m in ('trend','RBF')} for g,ks in groups.items()}}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
