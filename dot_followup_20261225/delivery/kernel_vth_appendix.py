"""Separate, prelocked Vth appendix; original kernel report untouched."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd
import kernel_competitor as k
HERE=Path(__file__).resolve().parent
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE/'artifacts'/'kernel_vth_appendix.json');args=a.parse_args()
    t=time.perf_counter();cells={};all_q={};fingerprints={};primary_diff={}
    primary_path=HERE/'artifacts'/'kernel_competitor.json'
    primary=json.loads(primary_path.read_text()) if primary_path.exists() else None
    old_path=HERE.parent/'vth_stress'/'vth_edge_aggregate.json'
    old=json.loads(old_path.read_text())['cells'] if old_path.exists() else None
    for pol in 'np':
        d=pd.read_csv(k.r.KIT/'data'/f'device_train_{pol}.csv')
        cols=[name for name in d if name.startswith(('logId_','Id_','Cgg_'))]
        k.need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','input contract mismatch')
        masks={v:k.r.split(d,v) for v in k.VIEWS[:3]}
        masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for view,h in masks.items():
            label=f'{pol}_{view}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            k.need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[k.r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[k.r.GEO].to_numpy()))),'split leak')
            is_vth=view in ('lowVth','highVth')
            if is_vth:k.need(len(tr)==960 and len(te)==240,'Vth row count differs')
            z,zh,X,Xh=k.features(tr,te);fa,fb=k.carrier(tr,te,cols,X,Xh);ft,fk,diagnostic=k.direct_kernel(tr,cols,z,zh,X,Xh)
            cr={'train':len(tr),'held':len(te),'kernel_diagnostic':diagnostic,'models':{}}
            for model,f in zip(k.MODELS,(fa,fb,ft,fk)):
                cur,q=k.summarize(tr,te,cols,f);cr['models'][model]=cur;all_q[(label,model)]=q
                if not is_vth and primary:
                    prev=primary['cells'][label]['models'][model]
                    compare=['IV','CV','composite','p95_Ioff']
                    diff=max(abs(cur[key]-prev[key]) for key in compare);k.need(diff<1e-10,'primary duplicate fingerprint mismatch')
                    primary_diff[label+'/'+model]=diff
                if model in ('recovered_cubic','B'):
                    if is_vth and old:
                        prev=old[label]['metrics']['B' if model=='B' else 'anchor']
                        diff=max(abs(cur[key]-prev[key]) for key in ('IV','CV','composite','p95_Ioff'))
                        k.need(diff<1e-10,'old Vth carrier fingerprint mismatch')
                        fingerprints[label+'/'+model]=diff
                    elif not is_vth:
                        fingerprints[label+'/'+model]=k.old_fingerprint(label,model,cur)
            cells[label]=cr
            print(label,{m:round(cr['models'][m]['composite'],9) for m in k.MODELS},flush=True)
    keys=list(cells);vth=[s for s in keys if s.split('_',1)[1] in ('lowVth','highVth')]
    groups={'Vth4':vth,'aligned_original6_plus_Vth4':keys}
    result={'purpose':'separate Vth alignment; no updated primary, hidden labels, CP or selection claims',
            'lock_sha256':hashlib.sha256((HERE/'KERNEL_VTH_APPENDIX_LOCK.md').read_bytes()).hexdigest(),
            'kernel_source_sha256':hashlib.sha256((HERE/'kernel_competitor.py').read_bytes()).hexdigest(),
            'curve_fingerprints_max_abs':fingerprints,'primary_duplicate_max_abs':primary_diff,
            'cells':cells,'aggregate':{g:{m:k.pooled(cells,ks,all_q,m) for m in k.MODELS} for g,ks in groups.items()},
            'elapsed_seconds':time.perf_counter()-t}
    k.need(result['aggregate']['Vth4']['B']['memberships']==960 and result['aggregate']['aligned_original6_plus_Vth4']['B']['memberships']==2137,'Vth memberships differ')
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result['aggregate'],indent=2),flush=True)
if __name__=='__main__':main()
