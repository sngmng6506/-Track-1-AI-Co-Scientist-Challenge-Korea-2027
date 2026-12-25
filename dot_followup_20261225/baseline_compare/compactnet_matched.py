"""Fixed starterkit CompactNet vs frozen B on 10 already-used TRAIN-held cells.

No held-label fitting, new hyperparameter selection, test inputs, raw outputs,
score claims, model adoption, or official submission. The starterkit class
is imported from a byte-identical temporary copy solely to isolate the
module's automatic mkdir('submission') side effect from the original kit.
The class and MLP settings are unmodified.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import warnings
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('recovered','pilot','bounded')]
import cubic_pilot as c
import root_pilot as r
from ioff_inverse_pilot import invert_vt
from smooth_interval import encode,decode_smooth,bounds
from mbcfet_kit.compact import idvg,idvd,cvg,ids,VDD,CP_KEYS

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def official_curves(cp):
    return np.concatenate([np.log10(idvg(cp,0.05)),np.log10(idvg(cp,VDD)),idvd(cp,VDD/2),idvd(cp,VDD),cvg(cp)],1)

def measure(pred,cp,truth):
    if pred.shape != truth.shape or pred.shape[1]!=58:
        raise ValueError('invalid prediction size')
    valid=np.isfinite(pred).all(1)&(pred[:,28]==0)&(pred[:,36]==0)&(cp['n']>=1)
    for k in CP_KEYS:valid &= np.isfinite(cp[k])&(cp[k]>0)
    out={'physical_invalid':int((~valid).sum()),'curve_nonfinite':int((~np.isfinite(pred).all(1)).sum()),
         'numeric_nonpositive_linear_Ids_or_Cgg':int(np.sum((pred[:,r.IVD]<=0).any(1)|(pred[:,44:]<=0).any(1)))}
    # Do not evaluate a selective subset or omit failed rows.
    if not np.isfinite(pred).all():return out
    vg=np.mean(np.abs(pred[:,:28]-truth[:,:28]),axis=1)
    vd=np.mean(np.abs((pred[:,r.IVD]-truth[:,r.IVD])/truth[:,r.IVD]),axis=1)
    cv=np.mean(np.abs((pred[:,44:]-truth[:,44:])/truth[:,44:]),axis=1)
    io=np.abs(pred[:,14]-truth[:,14]);opt=np.maximum(0.,truth[:,14]-pred[:,14])
    out.update(IdVg_MAE_decade=float(vg.mean()),IdVd_MARE=float(vd.mean()),Cgg_MARE=float(cv.mean()),
        IV=float(((vg+vd)/.2).mean()),composite=float(((vg+vd+cv)/.3).mean()),p95_abs_Ioff_decade=float(np.quantile(io,.95)),p95_optimistic_Ioff_decade=float(np.quantile(opt,.95)))
    return out

def fit_b(tr,te,cols):
    # Precisely the fixed all-six and Vth-edge fit code (train complement only).
    s=StandardScaler().fit(r.feature_raw(tr));poly=PolynomialFeatures(3,include_bias=False).fit(s.transform(r.feature_raw(tr)));sp=StandardScaler().fit(poly.transform(s.transform(r.feature_raw(tr))))
    f=lambda df:sp.transform(poly.transform(s.transform(r.feature_raw(df))))
    X=f(tr); Xh=f(te); z,_=c.recover(tr,cols);sh=r.shares(tr)
    target=z-c.offset(tr,True);sz=StandardScaler().fit(target);model=Ridge(alpha=.1).fit(X,sz.transform(target));base=sz.inverse_transform(model.predict(Xh))+c.offset(te,True)
    L,H=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD);y=tr[cols[14]].to_numpy();latent=encode(y,L,H)
    assert np.max(abs(decode_smooth(latent,L,H)-y))<1e-9
    sy=StandardScaler().fit(latent[:,None]);mdl=Ridge(alpha=.1).fit(X,sy.transform(latent[:,None]));pred=sy.inverse_transform(mdl.predict(Xh).reshape(-1,1)).ravel()
    yb=decode_smooth(pred,*bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD));new,diag=invert_vt(base,te.W.to_numpy(),sh,yb)
    if new is None or not diag['other6_bitwise_equal'] or not np.array_equal(base[:,1:],new[:,1:]):raise ValueError('B inverse failure')
    cp=r.decode(new,te.W.to_numpy(),sh);b=official_curves(cp);assert np.array_equal(r.forward(new,te.W.to_numpy(),sh),b)
    return b,cp

def run(out):
    rawsrc=r.KIT/'baseline'/'common.py'
    # Isolate import side effects and confirm exact bytes.
    with tempfile.TemporaryDirectory(prefix='ask-compactnet-matched-') as tmp:
        copied=Path(tmp)/'baseline'/'common.py';copied.parent.mkdir();shutil.copyfile(rawsrc,copied);assert sha(copied)==sha(rawsrc)
        spec=importlib.util.spec_from_file_location('ask_official_compactnet',copied);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        result={}
        for typ in 'np':
            d=pd.read_csv(r.KIT/'data'/f'device_train_{typ}.csv')
            cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
            assert len(d)==1200 and d.design_id.is_unique and len(cols)==58
            views={v:r.split(d,v) for v in ('lowW','joint','random')}
            views.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
            old=json.load(open(HERE.parent/'bounded'/f'smooth_{typ}'/'metrics.json'))
            oldv=json.load(open(HERE.parent/'vth_stress'/'vth_edge_aggregate.json'))
            for v,h in views.items():
                tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
                assert not set(tr.design_id)&set(te.design_id) and not set(map(tuple,tr[r.GEO].to_numpy()))&set(map(tuple,te[r.GEO].to_numpy()))
                assert set(tr.design_id)|set(te.design_id)==set(d.design_id)
                t0=time.perf_counter()
                with warnings.catch_warnings(record=True) as warn:
                    warnings.simplefilter('always')
                    model=mod.CompactNet().fit({typ:tr})
                    params=model.m[typ][2].get_params();iters=model.m[typ][2].n_iter_
                    assert params['hidden_layer_sizes']==(64,64) and params['activation']=='tanh' and params['max_iter']==2000 and params['alpha']==1e-5 and params['random_state']==0
                    inputs={k:te[k].to_numpy() for k in mod.IN};cp=model(inputs,typ);pred=official_curves(cp)
                dt0=time.perf_counter()-t0;t0=time.perf_counter();bp,bc=fit_b(tr,te,cols);dt1=time.perf_counter()-t0
                y=te[cols].to_numpy();assert (y[:,r.IVD]>0).all() and (y[:,44:]>0).all()
                a,b=measure(pred,cp,y),measure(bp,bc,y)
                ref=(old[v]['candidate'] if v in old else oldv['cells'][f'{typ}_{v}']['metrics']['B'])
                diffs={k:abs(b[k]-ref[k]) for k in ('IV','CV','composite') if k in b and k in ref}
                diffs['CV']=abs(b['Cgg_MARE']-ref['CV']);diffs['p95_Ioff']=abs(b['p95_abs_Ioff_decade']-ref['p95_Ioff'])
                if max(diffs.values())>1e-10:raise ValueError('frozen B fingerprint mismatch: '+str(diffs))
                record={'polarity':typ,'view':v,'train_rows':len(tr),'held_rows':len(te),'CompactNet':a,'B':b,'fingerprint_max_abs':max(diffs.values()),
                        'baseline_iterations':int(iters),'baseline_warning_classes':[x.category.__name__ for x in warn],
                        'baseline_fit_predict_seconds':dt0,'B_fit_predict_seconds':dt1}
                result[f'{typ}_{v}']=record;print(json.dumps(record,allow_nan=False),flush=True)
    keys=['IdVg_MAE_decade','IdVd_MARE','Cgg_MARE','IV','composite','p95_abs_Ioff_decade','p95_optimistic_Ioff_decade']
    equal={};win={};ratios={}
    for k in keys:
        cells=[rr for rr in result.values() if all(k in rr[m] for m in ('CompactNet','B'))]
        if len(cells)!=len(result):continue
        equal[k]={m:float(np.mean([rr[m][k] for rr in cells])) for m in ('CompactNet','B')}
        win[k]=sum(rr['B'][k]<rr['CompactNet'][k] for rr in cells)
        if all(rr['CompactNet'][k]>0 for rr in cells):
            ratios[k]=[float(min(rr['B'][k]/rr['CompactNet'][k] for rr in cells)),float(max(rr['B'][k]/rr['CompactNet'][k] for rr in cells))]
    agg={'scope':'10 reused TRAIN-held views; no hidden test, no tuning, no official score; CompactNet default architecture/hyperparameters, same train complement',
         'official_baseline_source_sha256':sha(rawsrc),'source_sha256':sha(Path(__file__)),'metrics':result,'equal_cell_mean_unweighted':equal,'cell_strict_wins_B_of_10':win,'B_over_baseline_ratio_min_max':ratios,
         'total_memberships':sum(x['held_rows'] for x in result.values()),'overlapping_views':True}
    out.write_text(json.dumps(agg,indent=2,allow_nan=False)+'\n');print('AGGREGATE',json.dumps(agg,allow_nan=False),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default=HERE/'compactnet_matched_aggregate.json',type=Path);a=parser.parse_args();run(a.out)
