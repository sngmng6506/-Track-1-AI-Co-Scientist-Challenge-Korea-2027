"""Observed WAC aggregate target holdouts; no real circuit optimum."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent;PRIOR=HERE.parent/'wac_depth_hold'
sys.path.insert(0,str(PRIOR))
from wac_depth import r,sha,need,grouped_mask,fixed_features,GEO
from mbcfet_kit import compact as c
KEYS=list(c.CP_KEYS);NI=KEYS.index('n')
OUT=['Rs','Cside','Cint','Ieff_cp_proxy','self_polarity_delay_cp_proxy']
NAMES=['individual_cubic','individual_RBF','direct_cubic','direct_RBF']
def totals(cp):
    a=np.column_stack([cp[k] for k in OUT[:3]]+[c.extract(cp)['Ieff']])
    need(np.isfinite(a).all() and (a>0).all(),'nonpositive total')
    return a
def delay(a,W):
    R,S,C,I=a.T;Cj=0.15e-18*(np.asarray(W)+10.)
    cin=.7*(2*C)+4*S;cout=4*S+2*Cj
    cl=c.FANOUT*cin+cout+c.C_WIRE
    return np.column_stack([a,cl*c.VDD/(2*I)])
def cp_from_rows(d):
    cp=c.finalize({k:d[k].to_numpy(float) for k in KEYS},d.W.to_numpy(float))
    need(np.all(cp['n']>1) and all(np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in KEYS),'supplied CP invalid')
    return cp
def validcp(cp):
    valid=cp['n']>1
    for k in KEYS:valid &= np.isfinite(cp[k]) & (cp[k]>0)
    return valid
def decode(p,W):
    b=p.copy();b[:,NI]+=1
    return c.finalize({k:b[:,i] for i,k in enumerate(KEYS)},W)
def raw_individual(cp):
    a=np.column_stack([cp[k] for k in KEYS]);a[:,NI]-=1
    return a
def fit(tr,tegeo):
    x,xh,X,Xh=fixed_features(tr,tegeo)
    cp=cp_from_rows(tr)
    # Fit in one multi-output solve: independent output heads, exactly same fixed recipe.
    raw=np.column_stack([raw_individual(cp),totals(cp)])
    need(np.isfinite(raw).all() and np.all(raw>0))
    y=np.log10(raw);sy=StandardScaler().fit(y);t=sy.transform(y)
    m=Ridge(alpha=.1).fit(X,t);trend=m.predict(Xh);er=t-m.predict(X)
    ds=pdist(x,'euclidean');ds=ds[ds>0];need(len(ds)>0 and np.isfinite(ds).all())
    ell=float(np.median(ds));K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001
    coef=cho_solve(cho_factor(K,lower=True,check_finite=True),er,check_finite=True)
    result={};diag={'ell':ell,'alpha':.1,'lambda':.001,'train_residual_rms':float(np.sqrt(np.mean(er**2))),'normal_equation_residual':float(np.max(np.abs(K@coef-er)))}
    for tag,z in [('cubic',trend),('RBF',trend+H@coef)]:
        p=10.**sy.inverse_transform(z);W=tegeo.W.to_numpy(float);icp=decode(p[:,:len(KEYS)],W)
        vc=validcp(icp);badp=~np.isfinite(p).all(1)|(p<=0).any(1)
        if vc.all() and not badp.any():
            a=delay(totals(icp),W)
            need(np.allclose(a[:,-1],c.logic_metrics(icp,icp)['tpd'],rtol=1e-13,atol=0),'proxy closure')
        else:
            a=np.full((len(W),len(OUT)),np.nan) # suppress cell
        result['individual_'+tag]=(a,~vc|badp)
        result['direct_'+tag]=(delay(p[:,len(KEYS):],W),badp)
    return result,diag
def score(y,z,invalid):
    need(y.shape==z.shape and y.shape[1]==len(OUT) and np.isfinite(y).all() and (y>0).all(),'truth invalid')
    bad=invalid|~np.isfinite(z).all(1)|(z<=0).any(1)
    ans={'rows':len(y),'invalid':int(bad.sum())}
    if bad.any():return ans
    e=np.log10(z)-np.log10(y);rel=np.abs(z/y-1)
    for j,k in enumerate(OUT):
        ans[k+'_MARE']=float(rel[:,j].mean());ans[k+'_log_MAE']=float(np.abs(e[:,j]).mean());ans[k+'_p95_abs_log']=float(np.quantile(np.abs(e[:,j]),.95));ans[k+'_signed_log']=float(e[:,j].mean())
    return ans
def gates(cells,means,a,b,names):
    g={'all_valid':all(c['models'][j]['invalid']==0 for c in cells.values() for j in (a,b))}
    if g['all_valid']:
        for k in names:
            g['equal_'+k+'_MARE']=means[a][k+'_MARE']<=.95*means[b][k+'_MARE']
            for name,c in cells.items():
                for q in (k+'_MARE',k+'_p95_abs_log'):
                    g[name+'_'+q]=c['models'][a][q]<=1.05*c['models'][b][q]
    return {'checks':{k:bool(v) for k,v in g.items()},'pass':bool(all(g.values()))}
def main():
    cells={};oldpath=HERE.parent/'wac_restricted'/'aggregate.json';old=json.loads(oldpath.read_text())
    olddepth=json.loads((PRIOR/'wac_depth_aggregate.json').read_text())
    sourcehash={str(p.relative_to(HERE.parent)):sha(p) for p in [PRIOR/'wac_depth.py',PRIOR/'LOCK.md',PRIOR/'wac_depth_aggregate.json',oldpath,HERE.parent/'wac_restricted'/'wac_restricted.py',HERE.parent/'pilot'/'root_pilot.py']}
    legacy_arms=['restricted_B','direct_WAC'];legacy={}
    for typ in 'np':
        path=r.KIT/'data'/f'wac_train_{typ}.csv';d=pd.read_csv(path);need(len(d)==800 and d.wac.between(0,1).all())
        for short,lab,mask in [('low','lowDepth',(d.wac<=d.wac.quantile(.2)).to_numpy()),('high','highDepth',(d.wac>=d.wac.quantile(.8)).to_numpy())]:
            h=grouped_mask(d,mask);tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy();name=typ+'_'+lab
            need(not set(tr.design_id)&set(te.design_id) and not set(map(tuple,tr[GEO].to_numpy()))&set(map(tuple,te[GEO].to_numpy())))
            need(len(te)>=50)
            p,diag=fit(tr,te[GEO+['wac']]) # no held outputs in model
            truthcp=cp_from_rows(te);y=delay(totals(truthcp),te.W.to_numpy(float));need(np.allclose(y[:,-1],c.logic_metrics(truthcp,truthcp)['tpd'],rtol=1e-13,atol=0),'truth proxy closure')
            rec={'train':len(tr),'held':len(te),'group_extra':int(h.sum()-mask.sum()),'diagnostic':diag,'models':{k:score(y,*p[k]) for k in NAMES}}
            oldrec=old['cells'][typ+'_'+short]
            same=np.array_equal(h,mask) and oldrec['train']==len(tr) and oldrec['held']==len(te)
            dp=olddepth['cells'][name];need(dp['train']==len(tr) and dp['held']==len(te) and dp['group_extra']==rec['group_extra'] and np.isclose(dp['held_depth_min'],te.wac.min()) and np.isclose(dp['held_depth_max'],te.wac.max()),'prior fold mismatch')
            rec['legacy_mask_rule_and_counts_match']=bool(same)
            if same:
                legacy[name]={arm:{k+'_MARE':oldrec['metrics'][arm][k+'_mare'] for k in OUT} for arm in legacy_arms}
            cells[name]=rec;print(name,json.dumps(rec,allow_nan=False),flush=True)
    means={}
    for a in NAMES:
        if all(v['models'][a]['invalid']==0 for v in cells.values()):
            means[a]={k:float(np.mean([v['models'][a][k] for v in cells.values()])) for k in next(iter(cells.values()))['models'][a] if k not in ('rows','invalid')}
    comparisons={}
    for a,b in [('direct_cubic','individual_cubic'),('direct_RBF','individual_RBF'),('direct_RBF','direct_cubic')]:
        comparisons[a+'_vs_'+b]={'physical_components':gates(cells,means,a,b,OUT[:3]),'secondary_proxies':gates(cells,means,a,b,OUT[3:])}
    legacy_mean={a:{k:float(np.mean([v[a][k] for v in legacy.values()])) for k in next(iter(legacy.values()))[a]} for a in legacy_arms} if len(legacy)==4 else {}
    out={'scope':'held supplied noisy WAC CP totals and CP-derived Ieff/self-polarity delay only; no actual FO3 or optimum','lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(Path(__file__)),'dependencies_sha256':sourcehash,'cells':cells,'equal_cell':means,'gates':comparisons,'legacy_same_mask_descriptive':legacy,'legacy_equal_cell':legacy_mean}
    (HERE/'wac_component_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps({'equal_cell':means,'gates':comparisons,'legacy_equal_cell':legacy_mean},allow_nan=False),flush=True)
if __name__=='__main__':main()
