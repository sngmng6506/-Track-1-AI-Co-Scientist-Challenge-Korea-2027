"""WAC depth-block held current prediction; no circuit optimum."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib,shutil,tempfile,importlib.util,warnings
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
import root_pilot as r
from mbcfet_kit.compact import ids,VDD,CP_KEYS
OUT=['Ion','Ioff'];NAMES=['CompactNet','cubic','cubic_RBF'];GEO=r.GEO
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def need(x,msg='check failed'):
    if not bool(x):raise ValueError(msg)
def fixed_features(tr,te):
    fr=lambda x:np.column_stack([r.feature_raw(x),x.wac.to_numpy(float)])
    a=fr(tr);b=fr(te);s=StandardScaler().fit(a);x=s.transform(a);xh=s.transform(b)
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    return x,xh,X,Xh
def grouped_mask(d,h):
    groups={tuple(x) for x in d.loc[h,GEO].to_numpy()};ids0=set(d.loc[h,'design_id'])
    hk=h.copy()
    while True:
        h2=np.array([tuple(x) in groups for x in d[GEO].to_numpy()])|d.design_id.isin(ids0).to_numpy()
        need(np.all(~hk|h2),'group shrank')
        if np.array_equal(h2,hk):break
        hk=h2;groups.update(tuple(x) for x in d.loc[hk,GEO].to_numpy());ids0.update(d.loc[hk,'design_id'])
    return hk
def direct(tr,te):
    x,xh,X,Xh=fixed_features(tr,te);yt=tr[OUT].to_numpy(float);need(np.isfinite(yt).all() and (yt>0).all(),'train current invalid')
    y=np.log10(yt);sy=StandardScaler().fit(y);t=sy.transform(y);m=Ridge(alpha=.1).fit(X,t);trend=m.predict(Xh);er=t-m.predict(X)
    ds=pdist(x,'euclidean');ds=ds[ds>0];need(len(ds)>0 and np.isfinite(ds).all(),'distances invalid');ell=float(np.median(ds))
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001
    coeff=cho_solve(cho_factor(K,lower=True,check_finite=True),er,check_finite=True);cor=H@coeff
    return [10.**sy.inverse_transform(trend),10.**sy.inverse_transform(trend+cor)], {'ell':ell,'lambda':.001,'alpha':.1,'train_residual_rms':float(np.sqrt(np.mean(er**2))),'normal_equation_residual':float(np.max(np.abs(K@coeff-er)))}
def score(y,z):
    need(y.shape==z.shape and y.shape[1]==2 and np.isfinite(y).all() and (y>0).all(),'truth invalid')
    bad=~np.isfinite(z).all(axis=1)|(z<=0).any(axis=1);m={'rows':len(y),'invalid_currents':int(bad.sum())}
    if np.any(bad):return m
    e=np.log10(z)-np.log10(y)
    for j,k in enumerate(OUT):
        m[k+'_log_MAE']=float(np.abs(e[:,j]).mean())
        m[k+'_p95_abs_log']=float(np.quantile(np.abs(e[:,j]),.95))
        m[k+'_MARE']=float(np.abs(z[:,j]/y[:,j]-1).mean())
        m[k+'_mean_signed_log_error']=float(e[:,j].mean())
    m['Ioff_p95_optimistic_log']=float(np.quantile(np.maximum(-e[:,1],0),.95))
    return m
def main():
    cells={};rawsrc=r.KIT/'baseline'/'common.py'
    with tempfile.TemporaryDirectory(prefix='ask-wac-observed-comparator-') as tmp:
        cp=Path(tmp)/'baseline'/'common.py';cp.parent.mkdir();shutil.copyfile(rawsrc,cp);need(sha(cp)==sha(rawsrc),'source mismatch')
        spec=importlib.util.spec_from_file_location('wac_official_common',cp);m0=importlib.util.module_from_spec(spec);spec.loader.exec_module(m0)
        for typ in 'np':
            d=pd.read_csv(r.KIT/'data'/f'wac_train_{typ}.csv');need(len(d)==800 and d.wac.between(0,1).all(),'WAC input contract')
            qlo=float(d.wac.quantile(.2));qhi=float(d.wac.quantile(.8))
            for v,mask in [('lowDepth',(d.wac<=qlo).to_numpy()),('highDepth',(d.wac>=qhi).to_numpy())]:
                h=grouped_mask(d,mask);tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy();name=f'{typ}_{v}'
                need(not set(tr.design_id)&set(te.design_id) and not set(map(tuple,tr[GEO].to_numpy()))&set(map(tuple,te[GEO].to_numpy())),'group split leak')
                rec=dict(train=len(tr),held=len(te),group_extra=int(h.sum()-mask.sum()),held_depth_min=float(te.wac.min()),held_depth_max=float(te.wac.max()),train_depth_min=float(tr.wac.min()),train_depth_max=float(tr.wac.max()),models={})
                if len(te)<50:
                    rec['error']='insufficient_held';cells[name]=rec;continue
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter('always');mod=m0.CompactNet(inputs=m0.IN+['wac']).fit({typ:tr})
                    fitted=mod.m[typ][2];p=fitted.get_params();need(p['hidden_layer_sizes']==(64,64) and p['activation']=='tanh' and p['max_iter']==2000 and p['alpha']==1e-5 and p['random_state']==0,'baseline hyperparams')
                    cp0=mod({k:te[k].to_numpy() for k in mod.inputs},typ);y0=np.column_stack([ids(cp0,VDD,VDD),ids(cp0,0.,VDD)])
                valid=(cp0['n']>=1)
                for k in CP_KEYS:valid &= np.isfinite(cp0[k])&(cp0[k]>0)
                others,diag=direct(tr,te);y=te[OUT].to_numpy(float);rec['diagnostic']=diag
                rec['baseline_diagnostic']=dict(invalid_CP=int((~valid).sum()),iterations=int(fitted.n_iter_),warnings=[x.category.__name__ for x in w])
                for arm,z in zip(NAMES,[y0,*others]):
                    rec['models'][arm]=score(y,z)
                cells[name]=rec
                print(name,json.dumps(rec,allow_nan=False),flush=True)
    mean={};gates={}
    if len(cells)==4 and all(len(c['models'])==3 and all(m['invalid_currents']==0 for m in c['models'].values()) for c in cells.values()):
        mean={arm:{k:float(np.mean([c['models'][arm][k] for c in cells.values()])) for k in next(iter(cells.values()))['models'][arm] if k not in ('rows','invalid_currents')} for arm in NAMES}
        for a in ('CompactNet','cubic'):
            g={}
            for k in OUT:
                g['equal_'+k+'_log_MAE']=mean['cubic_RBF'][k+'_log_MAE']<=.95*mean[a][k+'_log_MAE']
                for name,c in cells.items():
                    for q in (k+'_log_MAE',k+'_p95_abs_log'):
                        g[name+'_'+q]=c['models']['cubic_RBF'][q]<=1.05*c['models'][a][q]
            g['all_valid_currents']=True
            gates[a]={'checks':{k:bool(v) for k,v in g.items()},'pass':bool(all(g.values()))}
    out=dict(scope='observed WAC depth blocks, 800 per polarity, no true circuit optimum or model adoption',lock_sha256=sha(HERE/'LOCK.md'),source_sha256=sha(Path(__file__)),baseline_source_sha256=sha(rawsrc),
             cells=cells,equal_cell=mean,head_improvement_gates=gates)
    (HERE/'wac_depth_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(dict(mean=mean,gates=gates),allow_nan=False),flush=True)
if __name__=='__main__':main()
