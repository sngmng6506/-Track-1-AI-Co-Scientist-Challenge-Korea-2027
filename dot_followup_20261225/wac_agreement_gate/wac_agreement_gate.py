"""Diagnostic selective WAC decisions under noisy-CP pairwise delay proxy only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'wac_proxy_rank')]
from wac_proxy_rank import b,c,GEO,KEYS,encode,decode,anchor_features,STRATA,match,results

def masks(choice):
    same_fr=choice['full']==choice['restricted']
    return {'full_alone':np.ones_like(same_fr,dtype=bool),
            'full_restricted_agree':same_fr,
            'full_restricted_direct_unanimous':same_fr&(choice['full']==choice['direct'])}

def row_state(ref,choices,a,bb):
    low,high=ref[a],ref[bb]
    truth=high<low
    chosen=choices['full']
    wrong=chosen!=truth
    regret=np.where(chosen,high,low)/np.minimum(low,high)-1
    return wrong,regret,masks(choices)

def score(wrong,regret,mask):
    good=~wrong
    n=len(mask);nacc=int(mask.sum())
    assert wrong.shape==regret.shape==mask.shape
    return {'n':n,'accepted':nacc,'correct':int((mask&good).sum()),'wrong':int((mask&wrong).sum()),
            'abstained':n-nacc,'abstained_full_correct':int(((~mask)&good).sum()),
            'abstained_full_wrong':int(((~mask)&wrong).sum()),'coverage':nacc/n,
            'correctness_conditional_on_accepted':float(good[mask].mean())if nacc else None,
            'mean_proxy_regret_conditional_on_accepted':float(regret[mask].mean())if nacc else None,
            'material_proxy_loss_gt_0p3pct_accepted':int(((regret>.003)&mask).sum()),
            'material_proxy_loss_gt_0p3pct_abstained':int(((regret>.003)&(~mask)).sum())}

def main():
    prior_path=HERE.parent/'wac_proxy_rank'/'aggregate.json'
    prior=json.loads(prior_path.read_text());cells={};states=[]
    nominal=b.fit_model('kit_area');fingerprint=0.
    for p in 'np':
        d0=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv',usecols=['design_id','wac']+GEO).sort_values('design_id').reset_index(drop=True)
        pairs={k:match(d0,*v)for k,v in STRATA.items()}
        hidx=np.unique(np.concatenate([np.r_[a,z]for a,z,o in pairs.values()if o['qualified']]))
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv').sort_values('design_id').reset_index(drop=True)
        assert np.array_equal(d0.design_id,d.design_id)
        h=np.zeros(len(d),bool);h[hidx]=True;t=~h
        assert set(d.loc[h,'design_id']).isdisjoint(d.loc[t,'design_id'])
        base=nominal({k:d[k].to_numpy()for k in GEO},p);zb=encode(base);zt=encode({k:d[k].to_numpy()for k in KEYS});w=d.wac.to_numpy()
        X=b.feature_raw(d);sx=StandardScaler().fit(X[t]);x=sx.transform(X)
        xx=np.column_stack([x,w]);sw=StandardScaler().fit(xx[t]);xx=sw.transform(xx)
        poly=PolynomialFeatures(3,include_bias=False).fit(xx[t]);f=poly.transform(xx);sf=StandardScaler().fit(f[t]);f=sf.transform(f)
        sy=StandardScaler().fit(zt[t]);md=Ridge(alpha=.1).fit(f[t],sy.transform(zt[t]));direct=sy.inverse_transform(md.predict(f[h]))
        fa=anchor_features(x,w);res=zt-zb;scale=np.std(res[t],axis=0);assert np.all(scale>0)
        ma=Ridge(alpha=.1,fit_intercept=False).fit(fa[t],res[t]/scale)
        anchored=zb[h]+ma.predict(fa[h])*scale
        restricted=anchored.copy();cols=[KEYS.index(k)for k in ('Vt0','dibl','n','K')];restricted[:,cols]=zb[h][:,cols]
        te=d.loc[h];truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy());ref=c.logic_metrics(truth,truth)['tpd']
        models={}
        for arm,z in [('B',zb[h]),('direct',direct),('full',anchored),('restricted',restricted)]:
            cp=decode(z,te.W.to_numpy());pred=c.logic_metrics(cp,cp)['tpd'];assert np.isfinite(pred).all() and (pred>0).all()
            models[arm]=pred
        for name,(ia,ib,o)in pairs.items():
            key=p+'_'+name;refcell=prior['cells'][key]
            if not o['qualified']:
                assert refcell['status']=='ABSTAIN_INSUFFICIENT'
                cells[key]={'status':'ABSTAIN_INSUFFICIENT','pairs':o};continue
            a,bb=np.searchsorted(hidx,ia),np.searchsorted(hidx,ib)
            assert np.array_equal(hidx[a],ia) and np.array_equal(hidx[bb],ib)
            assert len(a)==refcell['models']['full']['n'] and int(t.sum())==refcell['model_fit_rows'] and int(h.sum())==refcell['held']
            m={k:results(ref,y,a,bb)for k,y in models.items()}
            for k,v in m.items():
                for k2,val in v.items():
                    fingerprint=max(fingerprint,abs(val-refcell['models'][k][k2]))
            assert fingerprint<1e-12
            choice={k:y[bb]<y[a]for k,y in models.items()}
            s=row_state(ref,choice,a,bb);states.append(s);wrong,regret,ms=s
            cells[key]={'status':'COMPLETE','pairs':len(a),'model_fit_rows':int(t.sum()),'held':int(h.sum()),
                        'policies':{k:score(wrong,regret,v)for k,v in ms.items()}}
    wrong=np.concatenate([s[0]for s in states]);regret=np.concatenate([s[1]for s in states]);ms={k:np.concatenate([s[2][k]for s in states])for k in states[0][2]}
    assert len(wrong)==53 and len(states)==2
    pooled={k:score(wrong,regret,v)for k,v in ms.items()}
    out={'scope':'descriptive selective decision with supplied noisy-CP self-polarity proxy on reused geometry-near WAC pairs; no real FO3/Task6 or confidence claim',
         'original_rank_metric_max_abs_fingerprint':fingerprint,'prior_rank_aggregate_sha256':hashlib.sha256(prior_path.read_bytes()).hexdigest(),
         'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'cells':cells,'pooled':pooled}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
