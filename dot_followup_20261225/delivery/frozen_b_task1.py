"""Private frozen B checkpoint and engineering Task 1 curve export.

No hidden labels, model selection, score claim, or contest submission. Original
smooth B source and prior study protocols remain untouched. The checkpoint
uses float64 arrays only (no pickled estimators), with strict validation.

    python .../delivery/frozen_b_task1.py fit-and-check
    python .../delivery/frozen_b_task1.py export-only

Run in the same source layout as previous dot followups with authorized kit.
All generated weights, predictions and reports are private local artifacts.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'practical'))
import smooth_leakage_circuit_model as source
from smooth_interval import bounds, decode_smooth, TAU
from mbcfet_kit.compact import idvg,idvd,cvg,extract,ids,VDD,NSH,CP_KEYS,finalize
GEO=source.GEO
ARTIFACT_VERSION=1
SHAPES={'sx':8,'sp':164,'sy':7,'sio':1}
EXTRA=['Rc','Rv','Rx','Cint','Cgc','Cfr','Cis','Vtsat','SS','Ion']
POS_GRID=np.r_[29:36,37:44,44:58]
ZERO_GRID=[28,36]
REQUIRED={'metadata_json','array_sha256'}
for pol in 'np':
    REQUIRED|={f'{pol}_{name}_{attr}' for name in SHAPES for attr in ('mean','scale','var')}
    REQUIRED|={f'{pol}_{name}_{attr}' for name in ('mdl','lmio') for attr in ('coef','intercept')}
    REQUIRED|={f'{pol}_{name}' for name in ('power','shares')}

def require(flag,message):
    if not bool(flag): raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canonical_digest(arrays):
    """Hash semantic numeric arrays, independent of container timestamps."""
    h=hashlib.sha256()
    for k in sorted(set(arrays)-{'metadata_json','array_sha256'}):
        a=np.asarray(arrays[k]); a=np.ascontiguousarray(a.astype(a.dtype.newbyteorder('<'),copy=False))
        h.update(k.encode()+b'\0')
        h.update(str(a.dtype).encode()+b'\0')
        h.update(json.dumps(a.shape,separators=(',',':')).encode()+b'\0')
        h.update(a.tobytes(order='C'))
    return h.hexdigest()

def source_hashes():
    return {k:sha(v) for k,v in {
        'frozen_b_task1.py':Path(__file__),'smooth_leakage_circuit_model.py':Path(source.__file__),
        'smooth_interval.py':HERE.parent/'bounded'/'smooth_interval.py',
        'circuit_model.py':HERE.parent/'practical'/'circuit_model.py',
        'root_pilot.py':HERE.parent/'pilot'/'root_pilot.py',
        'cubic_pilot.py':HERE.parent/'recovered'/'cubic_pilot.py',
        'kit_compact.py':source.KIT/'mbcfet_kit'/'compact.py',
        'kit_spec.json':source.KIT/'data'/'spec.json'}.items()}

def strict_invert(cp,log_target):
    """Explicit log-domain bracket plus original nested solver/closure."""
    y=np.asarray(log_target,float)
    require(y.ndim==1 and y.size>0,'inverse target must be nonempty 1D')
    require(np.isfinite(y).all(),'nonfinite log target')
    L,H=bounds(cp,ids,VDD)
    require(L.shape==y.shape and H.shape==y.shape,'inversion shape mismatch')
    require(np.all((L<y)&(y<H)),'strict log endpoint/bracket violation; no clipping')
    vt,err=source.invert_cp(cp,y)
    require(np.all(np.isfinite(vt)&(1e-9<vt)&(vt<2.)),'strict nominal Vt0 bracket violation')
    require(np.isfinite(err) and err<1e-5,'kit inversion closure failed')
    return vt,err

class GuardedFrozenB(source.SmoothLeakageCircuitModel):
    """Identical B inference arithmetic except explicit strict endpoint guard."""
    def __call__(self,d,typ,var=None):
        if typ not in self.m:raise ValueError('typ must be n or p')
        var={} if var is None else dict(var);extra=set(var)-source.VAR_KEYS
        if extra:raise ValueError('unknown variation keys: '+str(extra))
        values=[]
        for k in GEO:
            x=np.asarray(d[k],float)
            if k in source.GEO_SHIFTS:x=x+np.asarray(var.get(source.GEO_SHIFTS[k],0.),float)
            values.append(x)
        values.extend([np.asarray(var.get('dVt',0.),float),np.asarray(var.get('zvt',0.),float)])
        vals=np.broadcast_arrays(*values);shape=vals[0].shape
        x=np.column_stack([v.ravel() for v in vals[:8]])
        require(len(x)>0,'empty geometry batch')
        if not np.isfinite(x).all() or not np.all(x[:,source.LOG_IDX]>0):raise ValueError('invalid geometry log-feature input; no clipping')
        if not np.isfinite(vals[8]).all() or not np.isfinite(vals[9]).all():raise ValueError('nonfinite additive Vt offsets')
        Lg,Tsh,W=x[:,0].copy(),x[:,1].copy(),x[:,7].copy()
        per=2*NSH*(W+Tsh);o=np.zeros((len(x),7));o[:,3]=np.log(per);o[:,5]=np.log(per*Lg)
        x[:,source.LOG_IDX]=np.log(x[:,source.LOG_IDX])
        sx,poly,sp,sy,mdl,sh=self.m[typ];X=sp.transform(poly.transform(sx.transform(x)))
        z=sy.inverse_transform(mdl.predict(X))+o
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):a=np.exp(z)
        a[:,2]+=1
        if not np.isfinite(a).all() or np.any(a<=0) or np.any(a[:,2]<=1.):raise ValueError('invalid transformed nominal CP; no clipping')
        cp=source.decode(z,W,sh);sio,lmio=self.off_m[typ]
        latent=sio.inverse_transform(lmio.predict(X).reshape(-1,1)).ravel()
        logtarget=decode_smooth(latent,*bounds(cp,ids,VDD));nominal,e=strict_invert(cp,logtarget)
        cp['Vt0']=nominal;cp={k:np.asarray(v).reshape(shape) for k,v in cp.items()}
        cp['Vt0']=cp['Vt0']+vals[8]+vals[9]*self.avt[typ]/np.sqrt((per*Lg*1e-6).reshape(shape))
        if not np.isfinite(cp['Vt0']).all():raise ValueError('nonfinite shifted Vt0')
        return finalize(cp,W.reshape(shape))

def save_checkpoint(model,path):
    arrays={}
    for pol in 'np':
        sx,poly,sp,sy,mdl,sh=model.m[pol];sio,lmio=model.off_m[pol]
        for name,sc in [('sx',sx),('sp',sp),('sy',sy),('sio',sio)]:
            for attr in ('mean','scale','var'):arrays[f'{pol}_{name}_{attr}']=np.asarray(getattr(sc,attr+'_'),dtype=np.float64)
        for name,r in [('mdl',mdl),('lmio',lmio)]:
            for attr in ('coef','intercept'):arrays[f'{pol}_{name}_{attr}']=np.asarray(getattr(r,attr+'_'),dtype=np.float64)
        arrays[f'{pol}_power']=np.asarray(poly.powers_,dtype=np.int64)
        arrays[f'{pol}_shares']=np.asarray(sh,dtype=np.float64)
    meta={'artifact_version':ARTIFACT_VERSION,'avt_mode':model.avt_mode,'avt':model.avt,
          'kit_area':model.kit_area,'features':GEO,'tau':TAU,'alpha':.1,'polynomial_degree':3,
          'source_sha256':source_hashes(),'train_sha256':{p:sha(source.KIT/'data'/f'device_train_{p}.csv') for p in 'np'},
          'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
          'purpose':'alternate engineering-only frozen model; not R11, no hidden labels or adoption'}
    arrays['metadata_json']=np.asarray(json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False))
    arrays['array_sha256']=np.asarray(canonical_digest(arrays))
    require(set(arrays)==REQUIRED,'internal checkpoint keys mismatch')
    np.savez_compressed(path,**arrays)
    return meta

def load_checkpoint(path):
    with np.load(path,allow_pickle=False) as z:
        require(len(z.files)==len(set(z.files)) and set(z.files)==REQUIRED,'unexpected checkpoint keys')
        arr={k:z[k].copy() for k in z.files}
    require(arr['metadata_json'].ndim==0 and arr['array_sha256'].ndim==0,'invalid metadata shape')
    meta=json.loads(str(arr['metadata_json'].item()))
    require(str(arr['array_sha256'].item())==canonical_digest(arr),'checkpoint array digest mismatch')
    require(meta['artifact_version']==ARTIFACT_VERSION and meta['features']==GEO and meta['tau']==TAU and meta['alpha']==.1 and meta['polynomial_degree']==3,'checkpoint contract mismatch')
    require(meta['source_sha256']==source_hashes(),'checkpoint source/kit hash mismatch')
    require(meta['avt_mode']=='kit_area' and meta['avt']==source.KIT_AREA_RECORDED and meta['kit_area']==source.KIT_AREA_RECORDED,'checkpoint frozen AVT contract mismatch')
    obj=GuardedFrozenB.__new__(GuardedFrozenB)
    obj.avt_mode=meta['avt_mode'];obj.avt=meta['avt'];obj.kit_area=meta['kit_area'];obj.mc_diag={'source':'frozen checkpoint; no train or MC read'};obj.m={};obj.off_m={};obj.fit_diag={}
    def checked(name,shape,dtype=np.float64):
        a=arr[name];require(a.shape==shape and a.dtype==np.dtype(dtype) and np.isfinite(a).all(),'invalid checkpoint key '+name);return a
    for pol in 'np':
        scalers={}
        for name,n in SHAPES.items():
            s=StandardScaler();s.mean_=checked(f'{pol}_{name}_mean',(n,));s.scale_=checked(f'{pol}_{name}_scale',(n,));s.var_=checked(f'{pol}_{name}_var',(n,));s.n_features_in_=n;s.n_samples_seen_=np.int64(1200)
            require(np.all(s.scale_>0) and np.all(s.var_>=0),'invalid scaler parameters')
            scalers[name]=s
        models={}
        for name,n in [('mdl',7),('lmio',1)]:
            m=Ridge(alpha=.1);coef_key=f'{pol}_{name}_coef'
            # scikit-learn may store a one-target fit as (164,) or (1,164); preserve fitted shape.
            shape=(164,) if name=='lmio' and arr[coef_key].shape==(164,) else (n,164)
            m.coef_=checked(coef_key,shape);m.intercept_=checked(f'{pol}_{name}_intercept',(n,));m.n_features_in_=164;models[name]=m
        poly=PolynomialFeatures(3,include_bias=False).fit(np.zeros((1,8)))
        require(np.array_equal(poly.powers_,checked(f'{pol}_power',(164,8),np.int64)),'polynomial feature order mismatch')
        sh=checked(f'{pol}_shares',(2,3));require(np.all(sh>0) and np.allclose(sh.sum(axis=1),1,rtol=0,atol=1e-14),'invalid recovered shares')
        obj.m[pol]=(scalers['sx'],poly,scalers['sp'],scalers['sy'],models['mdl'],[sh[0],sh[1]])
        obj.off_m[pol]=(scalers['sio'],models['lmio'])
    return obj,meta,str(arr['array_sha256'].item())

def geometry(d):
    require(all(k in d for k in GEO),'geometry input missing')
    return {k:d[k].to_numpy(dtype=float) for k in GEO}

def curves(cp):
    out=np.concatenate([np.log10(idvg(cp,.05)),np.log10(idvg(cp,VDD)),idvd(cp,VDD/2),idvd(cp,VDD),cvg(cp)],axis=1)
    require(out.ndim==2 and out.shape[1]==58 and np.isfinite(out).all(),'curve shape/finiteness')
    require(np.all(out[:,ZERO_GRID]==0.) and np.all(out[:,POS_GRID]>0),'zero/positive curve contract')
    return out

def assert_cp(cp):
    for key in CP_KEYS:
        require(np.isfinite(cp[key]).all() and np.all(cp[key]>0),'invalid positive CP: '+key)
    require(np.all(cp['n']>1) and np.all((1e-9<cp['Vt0'])&(cp['Vt0']<2.)),'invalid nominal CP bracket')

def parity(a,b):
    assert_cp(a);assert_cp(b)
    ac,bc=curves(a),curves(b)
    cp_relative=max(float(np.max(np.abs(a[k]-b[k])/np.abs(a[k]))) for k in CP_KEYS)
    log_abs=float(np.max(np.abs(ac[:,:28]-bc[:,:28])))
    positive_rel=float(np.max(np.abs(ac[:,POS_GRID]-bc[:,POS_GRID])/np.abs(ac[:,POS_GRID])))
    require(cp_relative<1e-9 and log_abs<1e-10 and positive_rel<1e-9,'checkpoint parity failed')
    return {'CP_bitwise_equal':all(np.array_equal(a[k],b[k]) for k in CP_KEYS),
            'curves_bitwise_equal':bool(np.array_equal(ac,bc)),'max_cp_relative':cp_relative,
            'max_log_abs':log_abs,'max_positive_relative':positive_rel}

def reject(f):
    try:f()
    except ValueError:return True
    return False

def checks(original,loaded,pol,d):
    a=original(geometry(d),pol)
    b=loaded(geometry(d),pol)
    pr=parity(a,b)
    reverse=loaded(geometry(d.iloc[::-1]),pol)
    rr=parity(b,{k:v[::-1] for k,v in reverse.items()})
    # Single-row batching check on fixed first, middle and last positions.
    pick=[0,len(d)//2,len(d)-1]
    one=[loaded(geometry(d.iloc[[i]]),pol) for i in pick]
    single=parity({k:v[pick] for k,v in b.items()},{k:np.concatenate([c[k] for c in one]) for k in b})
    sample=d.iloc[:8];cp=loaded(geometry(sample),pol)
    L,H=bounds(cp,ids,VDD)
    endpoint={'lower':reject(lambda:strict_invert(cp,L)),
              'upper':reject(lambda:strict_invert(cp,H)),
              'nan':reject(lambda:strict_invert(cp,np.full(len(L),np.nan))),
              'empty':reject(lambda:strict_invert(cp,np.empty(0)))}
    require(all(endpoint.values()),'strict endpoint negative test failed')
    # Independent interior probe around actual nominal solution.
    target=np.log10(ids(cp,0.,VDD))
    actual,closure=strict_invert(cp,target)
    require(np.allclose(actual,cp['Vt0'],rtol=1e-9,atol=1e-12),'strict interior inverse failed')
    shifted=loaded(geometry(sample),pol,{'dVt':.01,'zvt':.2})
    per=2*NSH*(sample.W.to_numpy()+sample.Tsh.to_numpy())
    expected=cp['Vt0']+.01+.2*loaded.avt[pol]/np.sqrt(per*sample.Lg.to_numpy()*1e-6)
    require(np.array_equal(shifted['Vt0'],expected),'additive shift order failed')
    require(all(np.array_equal(cp[k],shifted[k]) for k in CP_KEYS if k!='Vt0'),'non-Vt CP changed by additive shift')
    return {'rows':len(d),'original_reload':pr,'reverse_batch':rr,'single_rows':single,
            'strict_rejections':endpoint,'interior_log_closure':closure,'post_inversion_shift_correct':True}

def schema():
    cols=list(pd.read_csv(source.KIT/'submission_templates'/'task1_curves.csv',nrows=0).columns)
    require(len(cols)==70 and cols[:2]==['design_id','type'] and cols[60:]==EXTRA,'unexpected Task1 template')
    require(all(c.startswith(('logId_','Id_','Cgg_')) for c in cols[2:60]),'unexpected Task1 curve names')
    return cols

def export_task1(model,path,original=None):
    names=schema();frames=[];diags={}
    for pol in 'np':
        # Read only input geometry provided by the organizer, not any scores/labels.
        d=pd.read_csv(source.KIT/'data'/f'device_test_{pol}_inputs.csv',dtype={'design_id':str,'type':str})
        require(list(d.columns)==['design_id','type']+GEO and len(d)==300 and d.design_id.is_unique and d.type.eq(pol).all(),'unexpected Task1 input contract')
        cp=model(geometry(d),pol);assert_cp(cp)
        f=curves(cp);ex=extract(cp)
        out=d[['design_id','type']].copy();out[names[2:60]]=f
        for k in EXTRA:out[k]=cp[k] if k in EXTRA[:7] else ex[k]
        require(np.isfinite(out[names[2:]].to_numpy()).all(),'nonfinite Task1 output')
        require(np.array_equal(f[:,43],ex['Ion']) and np.array_equal(f[:,27],np.log10(ex['Ion'])),'Ion sweep consistency mismatch')
        frames.append(out)
        extra={'rows':len(d),'numeric_fields':len(names)-2,'all_finite':True,
               'zero_drain_exact':True,'positive_cp':True}
        if original is not None:extra['original_reload']=parity(original(geometry(d),pol),cp)
        diags[pol]=extra
    out=pd.concat(frames,ignore_index=True)
    require(not out.duplicated(['design_id','type']).any() and list(out.columns)==names and len(out)==600,'Task1 output contract')
    # Roundtrip in decimal representation; preserve exact IDs and numeric values.
    path=Path(path);out.to_csv(path,index=False,float_format='%.17g')
    reread=pd.read_csv(path,dtype={'design_id':str,'type':str},float_precision='round_trip')
    require(list(reread.columns)==names and reread[['design_id','type']].equals(out[['design_id','type']]),'CSV identity/order mismatch')
    require(np.array_equal(reread[names[2:]].to_numpy(),out[names[2:]].to_numpy()),'CSV float roundtrip mismatch')
    return {'shape':list(out.shape),'sha256':sha(path),'bytes':path.stat().st_size,'roundtrip_exact':True,'polarity':diags}

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit-and-check','export-only'])
    p.add_argument('--outdir',type=Path,default=HERE/'artifacts');args=p.parse_args();out=args.outdir;out.mkdir(parents=True,exist_ok=True)
    checkpoint=out/'frozen_b_checkpoint.npz';t=time.perf_counter()
    if args.mode=='fit-and-check':
        original=source.fit_model('kit_area');fit_time=time.perf_counter()-t
        save_checkpoint(original,checkpoint);loaded,meta,digest=load_checkpoint(checkpoint)
        result={'purpose':'engineering only; no hidden score, R11 parity, selection, or submission',
                'fit_seconds':fit_time,'checkpoint_bytes':checkpoint.stat().st_size,'checkpoint_sha256':sha(checkpoint),
                'canonical_array_sha256':digest,'meta':meta,'train_parity':{},'fit_diag':original.fit_diag}
        for pol in 'np':
            d=pd.read_csv(source.KIT/'data'/f'device_train_{pol}.csv')
            result['train_parity'][pol]=checks(original,loaded,pol,d)
        result['task1']=export_task1(loaded,out/'alternate_b_task1_curves.csv',original)
        result['elapsed_seconds']=time.perf_counter()-t
        (out/'fit_and_check.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    else:
        loaded,meta,digest=load_checkpoint(checkpoint)
        result={'checkpoint_sha256':sha(checkpoint),'canonical_array_sha256':digest,
                'task1':export_task1(loaded,out/'alternate_b_task1_curves_replay.csv'),
                'elapsed_seconds':time.perf_counter()-t,'note':'fresh load; no training CSV reads'}
        (out/'export_only.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({'mode':args.mode,'checkpoint_sha256':result['checkpoint_sha256'],
                      'canonical_array_sha256':result['canonical_array_sha256'],'task1':result['task1'],
                      'elapsed_seconds':result['elapsed_seconds']},indent=2))
if __name__=='__main__':main()
