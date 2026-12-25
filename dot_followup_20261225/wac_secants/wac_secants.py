"""Near-matched supplied WAC secants; no isolated depth or circuit claim."""
import os,sys,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO,feature_raw
from mbcfet_kit import SPEC,CP_KEYS,finalize,ids,VDD,process_ok
STRATA={'primary':(.20,.35),'strict':(.15,.25)}
def match(d,linf,l2):
    x=d[GEO].to_numpy(float);w=d.wac.to_numpy(float);names=d.design_id.to_numpy()
    lim=np.array([SPEC['bounds'][k] for k in GEO],float);span=lim[:,1]-lim[:,0]
    valid=process_ok({k:d[k].to_numpy() for k in GEO})&np.all((x>=lim[:,0])&(x<=lim[:,1]),axis=1)&(w>=0)&(w<=1)
    i,j=np.triu_indices(len(d),1);nu=(x[j]-x[i])/span;nd=np.linalg.norm(nu,axis=1);dw=abs(w[j]-w[i])
    good=valid[i]&valid[j]&(dw>=.25)&(dw<=.75)&(np.abs(nu).max(1)<=linf)&(nd<=l2)&(nd<=dw)
    ix=np.flatnonzero(good);order=np.lexsort((names[j[ix]],names[i[ix]],abs(dw[ix]-.5),nd[ix]));used=set();pick=[]
    for k in ix[order]:
        a,b=int(i[k]),int(j[k])
        if a in used or b in used:continue
        used|={a,b};pick.append(k)
    z=np.asarray(pick,int);orient=w[j[z]]>w[i[z]];a=np.where(orient,i[z],j[z]);b=np.where(orient,j[z],i[z])
    assert len(np.unique(np.r_[a,b]))==2*len(a)
    def stats(t):return [float(t.min()),float(np.median(t)),float(t.max())] if len(t) else None
    return a,b,dict(legal_rows=int(valid.sum()),eligible_pairs=len(ix),disjoint_pairs=len(a),qualified=len(a)>=10,
                    depth_diff=stats(dw[z]),nuisance_l2=stats(nd[z]),nuisance_over_depth=stats(nd[z]/dw[z]))
def fit(tr,te,aware):
    def f(d):
        x=feature_raw(d);return np.column_stack([x,d.wac.to_numpy()]) if aware else x
    sx=StandardScaler().fit(f(tr));poly=PolynomialFeatures(3,include_bias=False).fit(sx.transform(f(tr)))
    def raw(d):return poly.transform(sx.transform(f(d)))
    sp=StandardScaler().fit(raw(tr));y=np.log10(tr[['Ion','Ioff']].to_numpy(float));sy=StandardScaler().fit(y)
    m=Ridge(alpha=.1).fit(sp.transform(raw(tr)),sy.transform(y));return sy.inverse_transform(m.predict(sp.transform(raw(te))))
def current(cp):
    return np.log10(np.column_stack([ids(cp,VDD,VDD),ids(cp,0.,VDD)]))
def cp(d):return finalize({k:d[k].to_numpy(float) for k in CP_KEYS},d.W.to_numpy(float))
def scores(y,z):
    return {name:{'MAE_delta':float(abs(y[:,j]-z[:,j]).mean()),'sign_hits':int((np.sign(y[:,j])==np.sign(z[:,j])).sum())}for j,name in enumerate(('logIon','logIoff'))}
def main():
    out={}
    for p in 'np':
        df0=pd.read_csv(KIT/'data'/f'wac_train_{p}.csv',usecols=['design_id','wac']+GEO).sort_values('design_id').reset_index(drop=True)
        frozen={k:match(df0,*v) for k,v in STRATA.items()}
        held=np.unique(np.concatenate([np.r_[a,b] for a,b,o in frozen.values() if o['qualified']]))
        df=pd.read_csv(KIT/'data'/f'wac_train_{p}.csv').sort_values('design_id').reset_index(drop=True)
        assert np.array_equal(df0.design_id,df.design_id)
        tr=df.drop(index=held);te=df.iloc[held]
        assert set(tr.design_id).isdisjoint(te.design_id)
        pred={k:fit(tr,te,w)for k,w in [('blind',False),('aware',True)]}
        y=np.log10(te[['Ion','Ioff']].to_numpy(float))
        for k,(ia,ib,o)in frozen.items():
            if not o['qualified']:out[p+'_'+k]={**o,'status':'ABSTAIN_INSUFFICIENT'};continue
            a,b=np.searchsorted(held,ia),np.searchsorted(held,ib)
            real=y[b]-y[a];lo,hi=cp(te.iloc[a]),cp(te.iloc[b]);r=dict(lo);r['Rs']=hi['Rs'];c0=current(lo)
            s={k2:scores(real,v[b]-v[a]) for k2,v in pred.items()}
            changes={}
            for name in ('Rc','Rs','Cside','Cint','K'):
                v=np.log10(hi[name]/lo[name]);changes[name]={'median_log10_ratio':float(np.median(v)),'increase':int((v>0).sum()),'decrease':int((v<0).sum())}
            out[p+'_'+k]={**o,'status':'COMPLETE','train':len(tr),'held':len(te),'models':s,'cp_changes':changes,
                         'Ion_increase':int((real[:,0]>0).sum()),'observed_Ion_median_log10_ratio':float(np.median(real[:,0])),
                         'oracle_full_noisyCP':scores(real,current(hi)-c0),'oracle_Rs_only':scores(real,current(r)-c0)}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
