"""Zero-depth separable WAC residual against fixed geometry interactions."""
import os,sys,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
P=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(P/'wac_restricted'))
from wac_restricted import b,c,KEYS,GEO,encode,decode,metrics,mask,anchor_features
VIEWS=('low','high','random','random_new')
ARMS=('interaction_full','interaction_restricted','separable_full','separable_restricted')
INTR_IDX=[KEYS.index(k)for k in ('Vt0','dibl','n','K')]
def fit(F,res,t):
    scale=np.std(res[t],axis=0);assert np.all(scale>0)
    m=Ridge(alpha=.1,fit_intercept=False).fit(F[t],res[t]/scale)
    assert np.array_equal(m.predict(np.zeros((1,F.shape[1]))),np.zeros((1,len(KEYS))))
    return m.predict(F)*scale
def main():
    nominal=b.fit_model('kit_area');old=json.loads((P/'wac_restricted'/'aggregate.json').read_text());cells={};bins={};fingerprint=0.
    for p in 'np':
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv');assert len(d)==800 and d.design_id.is_unique
        base=nominal({k:d[k].to_numpy()for k in GEO},p);zb=encode(base);zt=encode({k:d[k].to_numpy()for k in KEYS});res=zt-zb;X=b.feature_raw(d);w=d.wac.to_numpy();bins[p]=[]
        for j in range(5):
            ix=(w>=j/5)&((w<(j+1)/5)if j<4 else (w<=1.))
            bins[p].append(dict(depth_bin=j,rows=int(ix.sum()),median_encoded_observed_minus_B={k:float(np.median(res[ix,i]))for i,k in enumerate(KEYS)}))
        for label in VIEWS:
            h=mask(d,label,p);t=~h;te=d.loc[h];assert len(te)==160 and set(d.design_id[t]).isdisjoint(te.design_id) and not set(map(tuple,d.loc[t,GEO].to_numpy()))&set(map(tuple,te[GEO].to_numpy()))
            x=StandardScaler().fit(X[t]).transform(X);inter=fit(anchor_features(x,w),res,t);sep=fit(np.column_stack([w**j for j in (1,2,3)]),res,t)
            ir=inter.copy();sr=sep.copy();ir[:,INTR_IDX]=0;sr[:,INTR_IDX]=0
            truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy());ms={};pc={}
            for arm,head in zip(ARMS,(inter,ir,sep,sr)):
                ms[arm]=metrics(decode(zb[h]+head[h],te.W.to_numpy()),te,truth)
                pc[arm]={k:float(np.mean(abs(head[h,i]-res[h,i])))for i,k in enumerate(KEYS)}
            for ref,arm in [('anchored_B','interaction_full'),('restricted_B','interaction_restricted')]:
                e=max(abs(ms[arm][k]-v)for k,v in old['cells'][p+'_'+label]['metrics'][ref].items());assert e<1e-10;fingerprint=max(fingerprint,e)
            ratios={};gates={}
            for short,full in [('separable_full','interaction_full'),('separable_restricted','interaction_restricted')]:
                ratios[short]={k:ms[short][k]/ms[full][k]for k in ms[short]};gates[short]={k:bool(v<=1.05)for k,v in ratios[short].items()}
            cells[p+'_'+label]={'train':int(t.sum()),'held':int(h.sum()),'metrics':ms,'encoded_CP_MAE':pc,'ratios':ratios,'gates':gates}
    def summary(keys):
        z=[cells[k]for k in keys];out={}
        for arm in ARMS:
            out[arm]={'mean_metrics':{m:float(np.mean([v['metrics'][arm][m]for v in z]))for m in z[0]['metrics'][arm]},
                      'mean_encoded_CP_MAE':{k:float(np.mean([v['encoded_CP_MAE'][arm][k]for v in z]))for k in KEYS}}
            if arm.startswith('separable'):out[arm].update(gate_pass_cells=sum(all(v['gates'][arm].values())for v in z),gate_passes=sum(sum(v['gates'][arm].values())for v in z),gate_total=len(z)*len(z[0]['gates'][arm]),worst_ratio=max(max(v['ratios'][arm].values())for v in z))
        return out
    ks=list(cells);groups={'all8':ks,'boundary4':[k for k in ks if k.endswith(('_low','_high'))],'random4':[k for k in ks if k.endswith(('_random','_random_new'))]}
    result={'fingerprint_max_abs':fingerprint,'feature_counts':{'interaction':27,'separable':3},'bins':bins,'aggregate':{g:summary(k)for g,k in groups.items()}}
    (Path(__file__).resolve().parent/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
