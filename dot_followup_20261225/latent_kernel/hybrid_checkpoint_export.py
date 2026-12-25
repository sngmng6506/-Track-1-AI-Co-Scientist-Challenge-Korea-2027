"""Private engineering-only B_RBF checkpoint and Task1 alternative.

Two NPZs: unchanged B carrier/latent ridge checkpoint, and exact latent RBF
support/dual coefficients. Neither uses pickle; the latter binds the former
by SHA-256 and both bind source/kit dependencies. No test labels, selection,
promotion or submissions. Source may be public, all generated files private.

    python .../latent_kernel/hybrid_checkpoint_export.py fit-and-check
    python .../latent_kernel/hybrid_checkpoint_export.py export-only
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np,pandas as pd,scipy
from scipy.spatial.distance import pdist
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'delivery'))
import frozen_b_task1 as bck
import hybrid_circuit_model as hybrid
import latent_kernel as l
VERSION=1
BASE_NAME='hybrid_base_B_checkpoint.npz'
KERNEL_NAME='hybrid_B_RBF_kernel.npz'
CURVES_NAME='alternate_B_RBF_task1_curves.csv'
REPLAY_NAME='alternate_B_RBF_task1_curves_replay.csv'
KERNEL_KEYS={f'{p}_{k}' for p in 'np' for k in ('x','ell','sol')}|{'metadata_json','array_sha256'}
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def sources():
    return {name:sha(path) for name,path in {
        'hybrid_checkpoint_export.py':Path(__file__),
        'hybrid_circuit_model.py':Path(hybrid.__file__),
        'latent_kernel.py':Path(l.__file__),
        'latent_kernel_lock.md':HERE/'LOCK.md',
        'frozen_b_task1.py':Path(bck.__file__)}.items()}
def save(model,out):
    base=out/BASE_NAME;ker=out/KERNEL_NAME
    bm=bck.save_checkpoint(model,base)
    arrays={}
    for p in 'np':
        x,ell,sol=model.kernel_m[p]
        arrays[f'{p}_x']=np.asarray(x,dtype=np.float64)
        arrays[f'{p}_ell']=np.asarray(ell,dtype=np.float64)
        arrays[f'{p}_sol']=np.asarray(sol,dtype=np.float64)
    meta={'artifact_version':VERSION,'base_checkpoint_sha256':sha(base),'source_sha256':sources(),
          'train_sha256':bm['train_sha256'],'versions':dict(bm['versions'],scipy=scipy.__version__),
          'kernel_formula':'exp(-distance_squared/(2*ell**2))','lengthscale':'median positive standardized train pair distance',
          'lambda':hybrid.LAMBDA,'alpha':hybrid.ALPHA,'cross_chunk':hybrid.CROSS_CHUNK,
          'kernel_diag':model.kernel_diag,'purpose':'engineering only alternate B_RBF; not selected or submitted'}
    arrays['metadata_json']=np.asarray(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False))
    arrays['array_sha256']=np.asarray(bck.canonical_digest(arrays))
    need(set(arrays)==KERNEL_KEYS,'internal kernel checkpoint keys')
    np.savez_compressed(ker,**arrays)
    return meta
def load(out):
    base=out/BASE_NAME;ker=out/KERNEL_NAME
    with np.load(ker,allow_pickle=False) as z:
        need(len(z.files)==len(set(z.files)) and set(z.files)==KERNEL_KEYS,'kernel checkpoint keys')
        arr={k:z[k].copy() for k in z.files}
    need(arr['metadata_json'].ndim==0 and arr['array_sha256'].ndim==0,'kernel metadata shape')
    digest=str(arr['array_sha256'].item());meta=json.loads(str(arr['metadata_json'].item()))
    need(digest==bck.canonical_digest(arr),'kernel checkpoint array digest mismatch')
    need(meta['artifact_version']==VERSION and meta['lambda']==hybrid.LAMBDA and meta['alpha']==hybrid.ALPHA and meta['cross_chunk']==hybrid.CROSS_CHUNK,'kernel contract mismatch')
    need(meta['source_sha256']==sources(),'hybrid source hash mismatch')
    need(meta['base_checkpoint_sha256']==sha(base),'wrong base checkpoint')
    model,bmeta,bdigest=bck.load_checkpoint(base)
    need(meta['train_sha256']==bmeta['train_sha256'],'wrong base training provenance')
    obj=hybrid.HybridCircuitModel.__new__(hybrid.HybridCircuitModel)
    obj.__dict__.update(model.__dict__);obj.kernel_m={};obj.kernel_diag=meta['kernel_diag']
    def check(a,shape,name):
        need(a.dtype==np.float64 and a.shape==shape and np.isfinite(a).all(),'invalid kernel field '+name);return a
    for p in 'np':
        x=check(arr[f'{p}_x'],(1200,8),p+'_x')
        ell=float(check(arr[f'{p}_ell'],(),p+'_ell').item())
        sol=check(arr[f'{p}_sol'],(1200,1),p+'_sol')
        d=pdist(x,'euclidean');pos=d[d>0]
        need(len(pos)>0 and ell>0 and float(np.median(pos))==ell,'wrong kernel lengthscale')
        need(np.allclose(x.mean(axis=0),0.,rtol=0.,atol=1e-12) and np.allclose(x.var(axis=0),1.,rtol=0.,atol=1e-12),'invalid standardized kernel support')
        obj.kernel_m[p]=(x,ell,sol)
    return obj,meta,{'base_file_sha256':sha(base),'base_array_sha256':bdigest,'base_bytes':base.stat().st_size,
                     'kernel_file_sha256':sha(ker),'kernel_array_sha256':digest,'kernel_bytes':ker.stat().st_size}
def compatibility(f):
    d=l.compatibility(f)
    need(d['invalid']==0 and all(v==0 for v in d['negative_increment_rows'].values()) and d['same_bias_endpoint_gt_1e_8_rows']==0,'physical curve contract failure')
    return d
def export_checked(loaded,path,original=None):
    info=bck.export_task1(loaded,path,original)
    cols=bck.schema()[2:60]
    f=pd.read_csv(path,float_precision='round_trip')
    info['physical_compatibility']=compatibility(f[cols].to_numpy())
    return info
def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['fit-and-check','export-only'])
    a.add_argument('--outdir',type=Path,default=HERE/'checkpoint_private');args=a.parse_args()
    out=args.outdir;out.mkdir(parents=True,exist_ok=True);t=time.perf_counter()
    if args.mode=='fit-and-check':
        original=hybrid.fit_model('kit_area');fit_time=time.perf_counter()-t
        save(original,out);loaded,meta,digests=load(out)
        result={'scope':'engineering only; no hidden labels, candidate adoption or submission','fit_seconds':fit_time,
                'digests':digests,'metadata':meta,'train_parity':{}}
        for p in 'np':
            for a,b in zip(original.kernel_m[p],loaded.kernel_m[p]):
                need(np.array_equal(a,b),'kernel checkpoint numerical parity')
            d=pd.read_csv(hybrid.b.KIT/'data'/f'device_train_{p}.csv')
            chk=bck.checks(original,loaded,p,d);cp=loaded(bck.geometry(d),p)
            chk['physical_compatibility']=compatibility(bck.curves(cp));chk['kernel_arrays_exact']=True
            result['train_parity'][p]=chk
        result['task1']=export_checked(loaded,out/CURVES_NAME,original)
        result['elapsed_seconds']=time.perf_counter()-t
        (out/'fit_and_check.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    else:
        loaded,meta,digests=load(out)
        result={'scope':'fresh checkpoint-only load; no training CSV reads, no submissions','digests':digests}
        result['task1']=export_checked(loaded,out/REPLAY_NAME)
        result['elapsed_seconds']=time.perf_counter()-t
        (out/'export_only.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({'mode':args.mode,'digests':result['digests'],'task1':result['task1'],'elapsed_seconds':result['elapsed_seconds']},indent=2))
if __name__=='__main__':main()
