"""Fixed WAC proxy-reference sensitivity: hypothetical observed-Ion rescaling."""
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
    archive=json.loads((HERE.parent/'wac_proxy_rank'/'aggregate.json').read_text())
    max_archive_diff=0.0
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
        obs_ion=te.Ion.to_numpy();extr=c.extract(truth)
        cp_ion=extr['Ion'];cp_ieff=extr['Ieff'];cl=c.logic_metrics(truth,truth)['cl']
        assert np.isfinite(obs_ion).all() and (obs_ion>0).all() and (cp_ion>0).all() and (cp_ieff>0).all()
        np.testing.assert_allclose(cl*c.VDD/(2*cp_ieff),ref,rtol=1e-14,atol=0)
        q=obs_ion/cp_ion;hyp_ieff=cp_ieff*q;ref_star=cl*c.VDD/(2*hyp_ieff)
        np.testing.assert_allclose(ref_star,ref/q,rtol=1e-14,atol=0)
        models={}
        for arm,z in [('B',zb[h]),('direct',direct),('full',anchored),('restricted',restricted)]:
            cp=decode(z,te.W.to_numpy());pred=c.logic_metrics(cp,cp)['tpd'];assert np.isfinite(pred).all() and (pred>0).all()
            models[arm]=pred
        for name,(ia,ib,o)in pairs.items():
            if not o['qualified']:
                out[p+'_'+name]={'status':'ABSTAIN_INSUFFICIENT',**o};continue
            a,bb=np.searchsorted(hidx,ia),np.searchsorted(hidx,ib)
            assert np.array_equal(hidx[a],ia) and np.array_equal(hidx[bb],ib)
            m0={k:results(ref,y,a,bb)for k,y in models.items()}
            m1={k:results(ref_star,y,a,bb)for k,y in models.items()}
            m0['observed_Ion_oracle_only']=results(ref,None,a,bb,choices=obs_ion[bb]>obs_ion[a])
            m1['observed_Ion_oracle_only']=results(ref_star,None,a,bb,choices=obs_ion[bb]>obs_ion[a])
            prev=archive['cells'][p+'_'+name]
            assert prev['pairs']==o and prev['held']==len(hidx) and prev['model_fit_rows']==int(t.sum())
            for k,v in m0.items():
                for metric,x in v.items():
                    err=abs(x-prev['models'][k][metric]);max_archive_diff=max(max_archive_diff,err)
                    assert np.isclose(x,prev['models'][k][metric],rtol=1e-12,atol=1e-14)
            r0=ref[bb]<ref[a];r1=ref_star[bb]<ref_star[a]
            f=(r0!=r1);d0=ref[bb]/ref[a]-1;d1=ref_star[bb]/ref_star[a]-1
            def comp(m):
                return {key:{met:bool(m['restricted'][met]<=m[key][met]+1e-15)for met in ('mean_two_choice_proxy_regret','delta_mae','wrong_with_0p3pct_material_proxy_loss')}|{'sign_hits':bool(m['restricted']['sign_hits']>=m[key]['sign_hits'])}for key in ('direct','full')}
            qpair=q[bb]/q[a]
            out[p+'_'+name]={'status':'COMPLETE','fit':int(t.sum()),'held':int(h.sum()),'pairs':o,
                             'reference_high_depth_faster':int(r0.sum()),'hyp_reference_high_depth_faster':int(r1.sum()),
                             'reference_order_flips':int(f.sum()),'orig_near_ties':int((abs(d0)<=.003).sum()),
                             'hyp_near_ties':int((abs(d1)<=.003).sum()),
                             'orig_material_pair_and_flip':int((f&(abs(d0)>.003)).sum()),
                             'hyp_material_pair_and_flip':int((f&(abs(d1)>.003)).sum()),
                             'pair_delta_abs_shift_mean':float(abs(d1-d0).mean()),
                             'pair_delta_abs_shift_p95':float(np.quantile(abs(d1-d0),.95)),
                             'ion_ratio_abs_deviation_mean':float(abs(q-1).mean()),
                             'ion_ratio_abs_deviation_p95':float(np.quantile(abs(q-1),.95)),
                             'pair_ratio_abs_deviation_mean':float(abs(qpair-1).mean()),
                             'models_original':m0,'models_hyp_reference':m1,'orig_restricted_gates':comp(m0),'hyp_restricted_gates':comp(m1)}
    ca=[v for v in out.values()if v['status']=='COMPLETE'];N=sum(v['models_original']['B']['n']for v in ca)
    assert N==53
    pool={}
    for kind in ('models_original','models_hyp_reference'):
        pool[kind]={}
        for arm in ca[0][kind]:
            z=[v[kind][arm]for v in ca];g={'n':N}
            for met in ('sign_hits','regret_le_0p3pct','wrong_with_0p3pct_material_proxy_loss'):g[met]=sum(m[met]for m in z)
            for met in ('mean_two_choice_proxy_regret','delta_mae'):
                if met in z[0]:g[met]=sum(m[met]*m['n']for m in z)/N
            pool[kind][arm]=g
        result={'scope':'same held WAC noisy-CP self-polarity delay proxy vs hypothetical reference with Ieff* = Ieff_from_CP * observed_Ion/Ion_from_CP; no actual INV or depth regret','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'cells':out,'max_archive_metric_absolute_difference':max_archive_diff,'pooled':pool,'total_reference_order_flips':sum(v['reference_order_flips']for v in ca)}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
