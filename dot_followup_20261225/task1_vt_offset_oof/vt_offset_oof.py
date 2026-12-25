"""Frozen threshold offset in original five-fold nominal replay; no hidden score."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'task1_oof'))
from task1_oof import r,fit,need,metrics,errors,compatibility
from latent_kernel import c
BASE=('B','B_RBF')
MODELS=BASE+('offset_cubic','offset_RBF')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gate(m,b):
    g={k:bool(m[k]<=1.05*b[k]) for k in ('IdVg_decade','IdVd_relative','Cgg_relative')}
    g['p95_reduction']=bool(m['p95_Ioff']<=.95*b['p95_Ioff'])
    g['optimism']=bool(m['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-12)
    for key in b['thresholds']:g['false_safe_'+key]=m['thresholds'][key]['false_safe']<=b['thresholds'][key]['false_safe']
    q=m['compatibility']
    g['physical']=bool(not q['invalid'] and not any(q['negative_increment_rows'].values()) and not q['same_bias_endpoint_gt_1e_8_rows'])
    need(len(g)==8)
    return g
def prior_match(m,a):
    keys=('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff','p95_Ioff_optimism','illustrative_linear_score')
    need(m['thresholds']==a['thresholds'] and m['compatibility']==a['compatibility'],'baseline thresholds/compatibility differ')
    return max(abs(m[k]-a[k]) for k in keys)
def main():
    old_path=HERE.parent/'task1_oof'/'aggregate.json';old=json.loads(old_path.read_text())
    baseline_src=HERE.parent/'task1_vt_offset'/'vt_offset.py'
    need(baseline_src.exists())
    cells={};pools={k:[]for k in MODELS};ys=[];seen=set();max_base_diff=0.
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and not d[r.GEO].duplicated().any(),'schema/geometry')
        order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
        folds=np.empty(len(d),int);folds[order]=np.arange(len(d))%5;need(np.array_equal(np.bincount(folds),np.full(5,240)))
        for j in range(5):
            h=folds==j;tr,te=d.loc[~h],d.loc[h];hx=te[r.GEO].copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,hx.to_numpy()))),'leak')
            ids={(p,k) for k in te.design_id}
            need(not seen&ids);seen|=ids
            name=p+'_'+str(j)
            arms,diag,err=fit(tr,hx,cols)
            need(set(arms)==set(BASE) and not err and diag['other_six_bitwise_equal_B'],'base fit failed')
            xsc=StandardScaler().fit(r.feature_raw(tr));x=xsc.transform(r.feature_raw(tr));xh=xsc.transform(r.feature_raw(hx))
            pol=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(pol.transform(x));X=sp.transform(pol.transform(x));Xh=sp.transform(pol.transform(xh))
            z,_=c.recover(tr,cols);v=np.exp(z[:,0])-tr.Vth0.to_numpy()
            sy=StandardScaler().fit(v[:,None]);t=sy.transform(v[:,None]);ridge=Ridge(alpha=.1).fit(X,t)
            trend=ridge.predict(Xh).reshape(-1,1);e=t-ridge.predict(X).reshape(-1,1);dist=pdist(x);ell=np.median(dist[dist>0])
            K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=.001;sol=cho_solve(cho_factor(K),e)
            cor=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2))@sol
            sh=r.shares(tr);base=arms['B_RBF'][0];need(np.array_equal(base[:,1:],arms['B'][0][:,1:]))
            rec=dict(train=len(tr),held=len(te),status='COMPLETE',threshold_domain_fail_counts={},errors={},metrics={},gates={},six_other_CP_bitwise_equal={})
            for arm,zp in [('offset_cubic',trend),('offset_RBF',trend+cor)]:
                vt=hx.Vth0.to_numpy()+sy.inverse_transform(zp).ravel()
                good=np.isfinite(vt)&(vt>1e-9)&(vt<2.)
                rec['threshold_domain_fail_counts'][arm]=int((~good).sum())
                if not good.all():
                    rec['status']='HOLD';rec['errors'][arm]='strict threshold domain';continue
                cp=base.copy();cp[:,0]=np.log(vt)
                need(np.array_equal(cp[:,1:],base[:,1:]),'other CP drift')
                rec['six_other_CP_bitwise_equal'][arm]=True
                arms[arm]=(cp,r.forward(cp,hx.W.to_numpy(),sh))
            y=te[cols].to_numpy(float);ys.append(y)
            for k,(_,f) in arms.items():
                try:
                    q=errors(y,f);m=metrics(y,f,q)
                    rec['metrics'][k]=m;pools[k].append((f,q))
                except ValueError as exc:
                    rec['status']='HOLD';rec['errors'][k]=str(exc)
            for k in BASE:
                diff=prior_match(rec['metrics'][k],old['cells'][name]['metrics'][k]);need(diff<1e-10,'baseline mismatch');max_base_diff=max(max_base_diff,diff)
            rec['gates']={k:{'vs_'+ref:gate(rec['metrics'][k],rec['metrics'][ref]) if k in rec['metrics'] else {'complete':False} for ref in BASE} for k in MODELS[2:]}
            cells[name]=rec
            print(name,json.dumps({'status':rec['status'],'metrics':{k:{a:v[a] for a in ('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff','p95_Ioff_optimism','illustrative_linear_score')}for k,v in rec['metrics'].items()},'gates':rec['gates']},allow_nan=False),flush=True)
    y=np.concatenate(ys);need(len(y)==len(seen)==2400)
    complete=all(v['status']=='COMPLETE'for v in cells.values())
    agg={}
    for k,arr in pools.items():
        if len(arr)!=len(cells):continue
        agg[k]=metrics(y,np.concatenate([x[0]for x in arr]),np.concatenate([x[1]for x in arr]))
    for k in BASE:
        diff=prior_match(agg[k],old['aggregate'][k]);need(diff<1e-10);max_base_diff=max(max_base_diff,diff)
    summary={}
    for k in MODELS[2:]:
        summary[k]={}
        for ref in BASE:
            vals=[v['gates'][k]['vs_'+ref]for v in cells.values()]
            summary[k]['vs_'+ref]={'passed':sum(sum(g.values())for g in vals),'total':8*len(vals),'whole_cells':sum(len(g)==8 and all(g.values())for g in vals),'all_pass':all(len(g)==8 and all(g.values())for g in vals)}
    out={'scope':'historical TRAIN fivefold nominal device replay; illustrative scores; no official circuit result/adoption','rows':len(y),'complete':complete,'max_base_fingerprint_abs_difference':max_base_diff,'cells':cells,'aggregate':agg,'gate_summary':summary,'source_sha256':sha(Path(__file__).resolve()),'lock_sha256':sha(HERE/'LOCK.md'),'offset_source_sha256':sha(baseline_src),'prior_oof_aggregate_sha256':sha(old_path)}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'aggregate':agg,'gate_summary':summary,'fingerprint':max_base_diff},indent=2,allow_nan=False))
if __name__=='__main__':main()
