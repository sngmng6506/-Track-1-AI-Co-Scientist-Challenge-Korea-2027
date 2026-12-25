"""Fixed near-pair ranking under supplied noisy-CP self-polarity delay proxy."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'wac_secants'),str(HERE.parent/'wac_anchored')]
from wac_anchored import b,c,GEO,KEYS,encode,decode,anchor_features
from wac_secants import STRATA,match

def results(ref,pred,a,b,choices=None):
    low,high=ref[a],ref[b]
    d=high/low-1
    choose=pred[b]<pred[a] if choices is None else choices
    real=np.where(choose,high,low)
    wrong=(choose!=(high<low))
    regret=real/np.minimum(low,high)-1
    out={'n':len(a),'sign_hits':int((~wrong).sum()),'mean_two_choice_proxy_regret':float(regret.mean()),'p95_two_choice_proxy_regret':float(np.quantile(regret,.95)),
         'regret_le_0p3pct':int((regret<=.003).sum()),'wrong_with_0p3pct_material_proxy_loss':int((regret>.003).sum())}
    if pred is not None:
        dp=pred[b]/pred[a]-1
        out['delta_mae']=float(abs(dp-d).mean())
    return out

def main():
    nominal=b.fit_model('kit_area');out={}
    for p in 'np':
        d0=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv',usecols=['design_id','wac']+GEO).sort_values('design_id').reset_index(drop=True)
        pairs={k:match(d0,*v)for k,v in STRATA.items()}
        hidx=np.unique(np.concatenate([np.r_[a,z] for a,z,o in pairs.values()if o['qualified']]))
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv').sort_values('design_id').reset_index(drop=True)
        assert np.array_equal(d0.design_id,d.design_id)
        h=np.zeros(len(d),bool);h[hidx]=True;t=~h
        base=nominal({k:d[k].to_numpy()for k in GEO},p);zb=encode(base);zt=encode({k:d[k].to_numpy()for k in KEYS});w=d.wac.to_numpy()
        X=b.feature_raw(d);sx=StandardScaler().fit(X[t]);x=sx.transform(X)
        xx=np.column_stack([x,w]);sw=StandardScaler().fit(xx[t]);xx=sw.transform(xx)
        poly=PolynomialFeatures(3,include_bias=False).fit(xx[t]);f=poly.transform(xx);sf=StandardScaler().fit(f[t]);f=sf.transform(f)
        sy=StandardScaler().fit(zt[t]);md=Ridge(alpha=.1).fit(f[t],sy.transform(zt[t]));direct=sy.inverse_transform(md.predict(f[h]))
        fa=anchor_features(x,w);res=zt-zb;scale=np.std(res[t],axis=0);assert np.all(scale>0)
        ma=Ridge(alpha=.1,fit_intercept=False).fit(fa[t],res[t]/scale)
        anchored=zb[h]+ma.predict(fa[h])*scale
        restricted=anchored.copy();cols=[KEYS.index(k)for k in ('Vt0','dibl','n','K')];restricted[:,cols]=zb[h][:,cols]
        te=d.loc[h];truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy())
        ref=c.logic_metrics(truth,truth)['tpd']
        models={}
        for arm,z in [('B',zb[h]),('direct',direct),('full',anchored),('restricted',restricted)]:
            cp=decode(z,te.W.to_numpy());pred=c.logic_metrics(cp,cp)['tpd'];assert np.isfinite(pred).all() and (pred>0).all()
            models[arm]=pred
        for name,(ia,ib,o)in pairs.items():
            if not o['qualified']:
                out[p+'_'+name]={'status':'ABSTAIN_INSUFFICIENT',**o};continue
            a,bb=np.searchsorted(hidx,ia),np.searchsorted(hidx,ib)
            assert np.array_equal(hidx[a],ia) and np.array_equal(hidx[bb],ib)
            m={k:results(ref,y,a,bb)for k,y in models.items()}
            ion=te.Ion.to_numpy();m['observed_Ion_oracle_only']=results(ref,None,a,bb,choices=ion[bb]>ion[a])
            u=m['restricted'];g={k:{metric:bool(u[metric]<=m[k][metric]+1e-15)for metric in ('mean_two_choice_proxy_regret','delta_mae','wrong_with_0p3pct_material_proxy_loss')}for k in ('direct','full')}
            for k in g:g[k]['sign_hits']=u['sign_hits']>=m[k]['sign_hits']
            out[p+'_'+name]={'status':'COMPLETE','model_fit_rows':int(t.sum()),'held':int(h.sum()),'pairs':o,
                             'reference_high_depth_faster':int((ref[bb]<ref[a]).sum()),'reference_near_ties':int((abs(ref[bb]/ref[a]-1)<=.003).sum()),'models':m,'gates':g}
    result={'scope':'same held WAC noisy-CP self-polarity delay proxy; no actual INV or depth regret','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'cells':out}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
