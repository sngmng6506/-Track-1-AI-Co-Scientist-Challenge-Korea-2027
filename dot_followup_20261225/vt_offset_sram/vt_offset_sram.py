"""Locked SRAM geometry/stencil transfer of Vt0-offset model. No MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,copy,json,hashlib,argparse
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/p) for p in ('delivery','practical','latent_kernel','task1_vt_offset')]
from sram_locked_reconstruction import make_cells,evaluate
from hybrid_circuit_model import fit_model as fit_hybrid
from offset_circuit_model import fit_model as fit_offset
from circuit_model import R19_REPORTED
def maxdiff(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return max(maxdiff(v,b[k]) for k,v in a.items() if k!='minutes')
    if isinstance(a,list):
        assert len(a)==len(b)
        return max(maxdiff(v,w) for v,w in zip(a,b))
    if isinstance(a,int):
        assert a==b
        return 0.
    return abs(float(a)-float(b))
def summarize(arr,red):
    rm,wm,ir,rsd,wsd=arr
    assert all(x.shape==(32,3,5) and np.isfinite(x).all() for x in arr)
    p0=(rm>=0)&(wm>=0)&(ir>=30e-6)
    # Not the official quantile/median oracle; descriptive raw point proxy.
    return {'nominal_Iread_min_uA':float(ir.min()*1e6),'nominal_Iread_median_uA_across_cells':float(np.median(ir)*1e6),'nominal_Iread_max_uA':float(ir.max()*1e6),
        'rm6_min_mV':float(rm.min()*1e3),'wm6_min_mV':float(wm.min()*1e3),
        'areas_raw_point_proxy_pass_count':p0.sum(axis=(0,2)).tolist(),'raw_ge0_ge30_point_proxy_pass':int(p0.sum()),
        'rm6_ge8_count':int((rm>=.008).sum()),'wm6_ge8_count':int((wm>=.008).sum()),'Iread_nominal_ge31_count':int((ir>=31e-6).sum()),
        'mean_rm_sd_mV':float(rsd.mean()*1e3),'mean_wm_sd_mV':float(wsd.mean()*1e3)}
def main(mode):
    d,w,red=make_cells()
    old=json.loads((HERE.parent/'hybrid_transfer'/'sram_hybrid_transfer_aggregate.json').read_text())['results'][mode]
    agg={'B_archived':{k:v for k,v in old['B'].items() if k!='minutes'}}
    raw={}
    try:
        for name,fit in [('B_RBF',fit_hybrid),('offset_RBF',fit_offset)]:
            m=fit('kit_area');m.avt_mode=mode;m.avt=m.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
            out,arr=evaluate(m,d,w,red)
            if name=='B_RBF':
                fp=maxdiff(out,old['B_RBF']);assert fp<1e-9,fp
                agg['B_RBF_aggregate_fingerprint_max_abs']=fp
                print('B_RBF_PARITY',mode,fp,flush=True)
            agg[name]={'locked_metrics':{k:v for k,v in out.items() if k!='minutes'},'descriptive':summarize(arr,red)}
            raw[name]=arr
            print('COMPLETE',mode,name,agg[name]['locked_metrics']['basic_feasible'],agg[name]['locked_metrics']['paired_feasible'],agg[name]['locked_metrics']['max_wm6_mV_by_area'],flush=True)
        delta={}
        for k,x,y,s in zip(('rm6_mV','wm6_mV','iread_uA','rm_sd_mV','wm_sd_mV'),raw['B_RBF'],raw['offset_RBF'],(1e3,1e3,1e6,1e3,1e3)):
            q=s*(y-x);delta[k]={'mean':float(q.mean()),'mean_abs':float(np.abs(q).mean()),'min':float(q.min()),'max':float(q.max())}
        agg['delta_offset_minus_B_RBF']=delta
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        agg['HOLD']=str(e)
        print('HOLD',mode,str(e),flush=True)
    ans={'scope':'same historical fixed SRAM model proxy 480 shapes and 24000 FD scenarios per arm; not actual MC, no candidate selection/adoption','mode':mode,
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'result':agg}
    (HERE/(mode+'_aggregate.json')).write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('kit_area','r19_reported'));main(parser.parse_args().mode)
