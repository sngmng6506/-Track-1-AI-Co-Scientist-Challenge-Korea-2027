"""Post-hoc exploratory mechanism-restricted WAC CP residual; no circuit truth."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical'
sys.path.insert(0,str(P))
import smooth_leakage_circuit_model as b
from mbcfet_kit import compact as c
KEYS=list(c.CP_KEYS);GEO=list(b.GEO);ni=KEYS.index("n")

def encode(cp):
    a=np.column_stack([cp[k] for k in KEYS]);a[:,ni]-=1
    if not np.isfinite(a).all() or not (a>0).all():raise ValueError("invalid compact targets")
    return np.log(a)
def decode(z,W):
    a=np.exp(z);a[:,ni]+=1
    if not np.isfinite(a).all() or not (a>0).all() or not (a[:,ni]>1).all():raise ValueError("invalid CP predictions")
    return c.finalize({k:a[:,i] for i,k in enumerate(KEYS)},W)
def metrics(cp,te,truth):
    pr=c.extract(cp);obs=c.extract(truth)
    r=lambda p,q:float(np.mean(np.abs(p-q)/q))
    return {'ion_mare':r(pr['Ion'],te.Ion.to_numpy()),'ioff_log_mae':float(np.mean(np.abs(np.log10(pr['Ioff'])-np.log10(te.Ioff.to_numpy())))),
            'Rs_mare':r(cp['Rs'],truth['Rs']),'Cside_mare':r(cp['Cside'],truth['Cside']),'Cint_mare':r(cp['Cint'],truth['Cint']),
            'Ieff_cp_proxy_mare':r(pr['Ieff'],obs['Ieff']),
            'self_polarity_delay_cp_proxy_mare':r(c.logic_metrics(cp,cp)['tpd'],c.logic_metrics(truth,truth)['tpd'])}
def mask(d,label,p):
    if label=='low':return (d.wac<=d.wac.quantile(.2)).to_numpy()
    if label=='high':return (d.wac>=d.wac.quantile(.8)).to_numpy()
    ids=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"{'ASK-WAC-RESTRICT-v1' if label=='random_new' else 'ASK-WAC-ANCHOR-v1'}:{p}:{d.design_id.iloc[i]}".encode()).digest())
    h=np.zeros(len(d),bool);h[ids[:len(d)//5]]=True;return h
def anchor_features(x,w):
    return np.concatenate([w[:,None]**j*np.column_stack([np.ones(len(w)),x])for j in (1,2,3)],axis=1)
def main():
    nominal=b.fit_model('kit_area');cells={}
    for p in 'np':
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv')
        assert len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any()
        base=nominal({k:d[k].to_numpy() for k in GEO},p)
        zb=encode(base);zt=encode({k:d[k].to_numpy() for k in KEYS})
        X=b.feature_raw(d);w=d.wac.to_numpy()
        for lab in ('low','high','random','random_new'):
            h=mask(d,lab,p);t=~h;te=d.loc[h]
            assert len(te)>=150 and set(d.design_id[t]).isdisjoint(set(te.design_id))
            sx=StandardScaler().fit(X[t]);x=sx.transform(X)
            # Fit direct log CP separately on WAC only (fixed degree 3).
            xx=np.column_stack([x,w]); sw=StandardScaler().fit(xx[t]);xx=sw.transform(xx)
            poly=PolynomialFeatures(3,include_bias=False).fit(xx[t]);f=poly.transform(xx);sf=StandardScaler().fit(f[t]);f=sf.transform(f)
            sy=StandardScaler().fit(zt[t]);md=Ridge(alpha=.1).fit(f[t],sy.transform(zt[t]))
            direct=sy.inverse_transform(md.predict(f[h]))
            # No intercept so exact zero depth correction. No use of held CP.
            fa=anchor_features(x,w);res=zt-zb;scale=np.std(res[t],axis=0);assert np.all(scale>0)
            ma=Ridge(alpha=.1,fit_intercept=False).fit(fa[t],res[t]/scale)
            anchored=zb[h]+ma.predict(fa[h])*scale
            restricted=anchored.copy();cols=[KEYS.index(k) for k in ('Vt0','dibl','n','K')];restricted[:,cols]=zb[h][:,cols]
            needzero=ma.predict(anchor_features(x[h],np.zeros(h.sum())))
            assert np.array_equal(needzero,np.zeros_like(needzero))
            truth=c.finalize({k:te[k].to_numpy() for k in KEYS},te.W.to_numpy())
            rec={a:metrics(decode(z,te.W.to_numpy()),te,truth)for a,z in [('depth_blind_B',zb[h]),('direct_WAC',direct),('anchored_B',anchored),('restricted_B',restricted)]}
            u,v=rec['restricted_B'],rec['anchored_B'];g={k:bool(u[k]<=(.95 if k=='ioff_log_mae' else 1.05)*v[k]) for k in u}
            cells[p+'_'+lab]={'train':int(t.sum()),'held':int(h.sum()),'metrics':rec,'gates':g}
    out={'scope':'provided WAC observation and noisy CP proxy only; not hidden circuit validation','cells':cells,
         'all_boundary_gates':all(all(v['gates'].values())for k,v in cells.items()if not k.endswith('_random'))}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
