"""Retrospective TRAIN-only descriptive variance of extracted Vt0−design Vth0, no predictor."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
import root_pilot as r
def main():
    out={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv')
        rec=d.Vtlin.to_numpy()+.05*(d.Vtlin-d.Vtsat).to_numpy()/.6
        x=d.Vth0.to_numpy();delta=rec-x
        out[p]={'rows':len(d),'exact_equal_count':int(np.sum(rec==x)),
                'extracted_Vt0_sd_V':float(np.std(rec)),'offset_sd_V':float(np.std(delta)),
                'descriptive_linear_slope':float(np.cov(x,rec,ddof=0)[0,1]/np.var(x)),
                'mean_offset_V':float(np.mean(delta)),
                'centered_unit_slope_variance_explained':float(1-np.var(delta)/np.var(rec))}
    (HERE/'anchor_descriptive_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__': main()
