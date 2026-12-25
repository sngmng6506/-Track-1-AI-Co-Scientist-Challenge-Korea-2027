"""Private engineering-only work-function-offset checkpoint and Task1 output.

Use the frozen B NPZ + a separate offset scaler/ridge/kernel NPZ. Both numeric
checkpoints use allow_pickle=False. No true score, candidate adoption or
submission. Generated checkpoints and CSVs are PRIVATE.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd,scipy
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'delivery'),str(HERE.parent/'latent_kernel')]
import frozen_b_task1 as bck
import offset_circuit_model as offset
import latent_kernel as l
VERSION=1
BASE_NAME='offset_base_B_checkpoint.npz'
OFFSET_NAME='offset_Vt0_scalar_kernel.npz'
CURVES_NAME='alternate_VT_OFFSET_task1_curves.csv'
REPLAY_NAME='alternate_VT_OFFSET_task1_curves_replay.csv'
OFFSET_KEYS={f'{p}_{k}' for p in 'np' for k in ('x','ell','sol','mean','scale','var','coef','intercept')}|{'metadata_json','array_sha256'}
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def sources():
    return {name:sha(path) for name,path in {
        'offset_checkpoint_export.py':Path(__file__),
        'offset_circuit_model.py':Path(offset.__file__),
        'vt_offset.py':HERE/'vt_offset.py',
        'offset_adapter_lock.md':HERE/'ADAPTER_LOCK.md',
        'offset_experimental_lock.md':HERE/'LOCK.md',
        'latent_kernel.py':Path(l.__file__),
        'frozen_b_task1.py':Path(bck.__file__)}.items()}
def save(model,out):
    base=out/BASE_NAME;ker=out/OFFSET_NAME
    bm=bck.save_checkpoint(model,base)
    arrays={}
    for p in 'np':
        sc,head,x,ell,sol=model.offset_m[p]
        for k,v in {'x':x,'ell':ell,'sol':sol,'mean':sc.mean_,'scale':sc.scale_,'var':sc.var_,
                    'coef':head.coef_,'intercept':head.intercept_}.items():
            arrays[f'{p}_{k}']=np.asarray(v,dtype=np.float64)
    meta={'artifact_version':VERSION,'base_checkpoint_sha256':sha(base),'source_sha256':sources(),
          'train_sha256':bm['train_sha256'],'versions':dict(bm['versions'],scipy=scipy.__version__),
          'target':'recovered Vt0 minus input Vth0 in volts','kernel_formula':'exp(-distance_squared/(2*ell**2))',
          'lengthscale':'median positive standardized train pair distance','lambda':offset.LAMBDA,
          'alpha':offset.ALPHA,'cross_chunk':offset.CROSS_CHUNK,'offset_diag':model.offset_diag,
          'purpose':'engineering only work-function threshold offset, not selected or submitted'}
    arrays['metadata_json']=np.asarray(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False))
    arrays['array_sha256']=np.asarray(bck.canonical_digest(arrays))
    need(set(arrays)==OFFSET_KEYS,'internal offset checkpoint keys')
    np.savez_compressed(ker,**arrays)
    return meta

def load(out):
    base=out/BASE_NAME;ker=out/OFFSET_NAME
    with np.load(ker,allow_pickle=False) as z:
        need(len(z.files)==len(set(z.files)) and set(z.files)==OFFSET_KEYS,'offset checkpoint keys')
        arr={k:z[k].copy() for k in z.files}
    need(arr['metadata_json'].ndim==0 and arr['array_sha256'].ndim==0,'offset metadata shape')
    digest=str(arr['array_sha256'].item());meta=json.loads(str(arr['metadata_json'].item()))
    need(digest==bck.canonical_digest(arr),'offset array digest mismatch')
    need(meta['artifact_version']==VERSION and meta['lambda']==offset.LAMBDA and meta['alpha']==offset.ALPHA and meta['cross_chunk']==offset.CROSS_CHUNK and meta['target']=='recovered Vt0 minus input Vth0 in volts','offset contract mismatch')
    need(meta['source_sha256']==sources(),'offset source hash mismatch')
    need(meta['base_checkpoint_sha256']==sha(base),'wrong base checkpoint')
    model,bmeta,bdigest=bck.load_checkpoint(base)
    need(meta['train_sha256']==bmeta['train_sha256'],'wrong base training provenance')
    obj=offset.OffsetCircuitModel.__new__(offset.OffsetCircuitModel)
    obj.__dict__.update(model.__dict__);obj.offset_m={};obj.offset_diag=meta['offset_diag']
    def check(a,shapes,name):
        need(a.dtype==np.float64 and a.shape in shapes and np.isfinite(a).all(),'invalid offset field '+name)
        return a
    for p in 'np':
        sc=StandardScaler()
        for k in ('mean','scale','var'):setattr(sc,k+'_',check(arr[f'{p}_{k}'],[(1,)],p+'_'+k))
        need((sc.scale_>0).all() and (sc.var_>=0).all(),'offset scaler nonpositive scale')
        sc.n_features_in_=1;sc.n_samples_seen_=np.int64(1200)
        rd=Ridge(alpha=offset.ALPHA);rd.coef_=check(arr[f'{p}_coef'],[(164,),(1,164)],p+'_coef')
        rd.intercept_=check(arr[f'{p}_intercept'],[(),(1,)],p+'_intercept');rd.n_features_in_=164
        x=check(arr[f'{p}_x'],[(1200,8)],p+'_x')
        ell=float(check(arr[f'{p}_ell'],[()],p+'_ell').item())
        sol=check(arr[f'{p}_sol'],[(1200,1)],p+'_sol')
        ds=pdist(x);pos=ds[ds>0]
        need(len(pos)>0 and ell>0 and float(np.median(pos))==ell,'wrong offset kernel lengthscale')
        need(np.allclose(x.mean(axis=0),0.,rtol=0.,atol=1e-12) and np.allclose(x.var(axis=0),1.,rtol=0.,atol=1e-12),'invalid standardized offset support')
        obj.offset_m[p]=(sc,rd,x,ell,sol)
    return obj,meta,{'base_file_sha256':sha(base),'base_array_sha256':bdigest,'base_bytes':base.stat().st_size,
                     'offset_file_sha256':sha(ker),'offset_array_sha256':digest,'offset_bytes':ker.stat().st_size}
def compatibility(f):
    d=l.compatibility(f)
    need(d['invalid']==0 and all(v==0 for v in d['negative_increment_rows'].values()) and d['same_bias_endpoint_gt_1e_8_rows']==0,'physical curve contract failure')
    return d
def export_checked(loaded,path,original=None):
    info=bck.export_task1(loaded,path,original)
    f=pd.read_csv(path,float_precision='round_trip')
    info['physical_compatibility']=compatibility(f[bck.schema()[2:60]].to_numpy())
    return info

def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['fit-and-check','export-only'])
    a.add_argument('--outdir',type=Path,default=HERE/'checkpoint_private');args=a.parse_args()
    out=args.outdir;out.mkdir(parents=True,exist_ok=True);t=time.perf_counter()
    if args.mode=='fit-and-check':
        original=offset.fit_model('kit_area');fit_time=time.perf_counter()-t
        save(original,out);loaded,meta,digests=load(out)
        result={'scope':'engineering-only work-function threshold offset; no hidden labels, candidate choice or submission',
                'fit_seconds':fit_time,'digests':digests,'metadata':meta,'train_parity':{}}
        for p in 'np':
            s,r,*k=original.offset_m[p];ss,rr,*kk=loaded.offset_m[p]
            need(all(np.array_equal(getattr(s,j),getattr(ss,j)) for j in ('mean_','var_','scale_')) and
                 all(np.array_equal(getattr(r,j),getattr(rr,j)) for j in ('coef_','intercept_')) and
                 all(np.array_equal(a,b) for a,b in zip(k,kk)),'offset checkpoint array parity')
            d=pd.read_csv(offset.b.KIT/'data'/f'device_train_{p}.csv')
            g=bck.geometry(d);a0=original(g,p);a1=loaded(g,p)
            pr=bck.parity(a0,a1)
            need(pr['CP_bitwise_equal'] and pr['curves_bitwise_equal'],'train checkpoint bitwise parity')
            ck=compatibility(bck.curves(a1));sample=d.iloc[:8];cp=loaded(bck.geometry(sample),p)
            sh=loaded(bck.geometry(sample),p,{'dVt':.01,'zvt':.2})
            per=2*offset.b.NSH*(sample.W.to_numpy()+sample.Tsh.to_numpy())
            expected=cp['Vt0']+.01+.2*loaded.avt[p]/np.sqrt(per*sample.Lg.to_numpy()*1e-6)
            need(np.array_equal(sh['Vt0'],expected) and all(np.array_equal(sh[k],cp[k]) for k in cp if k!='Vt0'),'post-threshold variation parity')
            result['train_parity'][p]={'rows':len(d),'checkpoint_arrays_exact':True,'original_reload':pr,
                                       'physical_compatibility':ck,'post_nominal_variation_exact':True}
        result['task1']=export_checked(loaded,out/CURVES_NAME,original)
        need(all(c['original_reload']['CP_bitwise_equal'] and c['original_reload']['curves_bitwise_equal'] for c in result['task1']['polarity'].values()),
             'provided geometry checkpoint bitwise parity')
        result['elapsed_seconds']=time.perf_counter()-t
        (out/'fit_and_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        # Fail closed if an accidental TRAIN/MC CSV read is introduced.
        original_read=pd.read_csv
        def guarded_read(path,*args,**kwargs):
            name=Path(path).name
            if 'train' in name or name.startswith('mc_'):raise ValueError('export-only must not read TRAIN/MC CSV')
            return original_read(path,*args,**kwargs)
        pd.read_csv=guarded_read
        try:
            loaded,meta,digests=load(out)
            result={'scope':'fresh checkpoint-only load; guarded against TRAIN/MC reads; no submission','digests':digests}
            result['task1']=export_checked(loaded,out/REPLAY_NAME)
            result['elapsed_seconds']=time.perf_counter()-t
        finally:pd.read_csv=original_read
        (out/'export_only.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'mode':args.mode,'digests':result['digests'],'task1':result['task1'],'elapsed_seconds':result['elapsed_seconds']},indent=2))
if __name__=='__main__':main()
