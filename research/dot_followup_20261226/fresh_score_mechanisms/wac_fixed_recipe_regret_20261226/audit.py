"""Replay of prelocked decision robustness of prior WAC residual recipes.
No truth data for circuit regret, new simulator labels, MC or candidate export.
Run from existing authorized workspace. Outputs aggregate only.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import hashlib,json,sys
import numpy as np,pandas as pd
P=Path('track1_private').resolve()
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery')]
import wac_offset_transfer as w
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask
def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=json.loads((P/'wac_offset_transfer'/'aggregate.json').read_text())
src={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
need(all(sha(v)==old[k] for k,v in src.items()),'archive source mismatch')
ck=P/'task1_vt_offset'/'checkpoint_private'
allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*src.values()]; before={str(p):sha(p) for p in paths}
read=pd.read_csv;reads=[]
def guarded(path,*a,**k):
    q=Path(path).resolve();need(q in set(allowed.values()),'unexpected CSV read');reads.append(q);return read(path,*a,**k)
pd.read_csv=guarded
labels=('all',*w.PANELS);grid=np.linspace(0.,1.,21)
contexts=[dict(c.SPEC['reference_device'],ksp=case['ksp'],Tsp=case['Tsp'],W=W) for case in c.SPEC['wac_cases'] for W in c.SPEC['wac_widths_nm']]
need(len(contexts)==15,'contexts');ge=pd.DataFrame([{k:q[k] for k in GEO} for q in contexts for _ in grid],columns=GEO);depth=np.tile(grid,len(contexts))
need(all(np.all((ge[k]>=lo)&(ge[k]<=hi)) for k,(lo,hi) in c.BOUNDS.items() if k in GEO),'bounds');need(np.all(c.process_ok({k:ge[k].to_numpy() for k in GEO})),'contact')
try:
    nom,_,_=oc.load(ck);cp={};parity=[];oldgate=oldgates=0
    for p in 'np':
        ds=pd.read_csv(allowed[p]);need(len(ds)==800 and ds.design_id.is_unique and not ds[GEO+['wac']].duplicated().any(),'schema')
        g=ds[GEO].copy();z=w.predict_nominal(nom,g,p);zg=w.predict_nominal(nom,ge,p);X=b.feature_raw(g);Xg=b.feature_raw(ge);d=ds.wac.to_numpy();Y=encode({k:ds[k].to_numpy() for k in KEYS})
        for lab in labels:
            t=np.ones(len(ds),bool) if lab=='all' else ~mask(ds,lab,p);h=~t
            need((t.sum(),h.sum())==((800,0) if lab=='all' else (640,160)),'split')
            zh=np.concatenate([z[h],zg]);Xh=np.concatenate([X[h],Xg]);dh=np.r_[d[h],depth]
            pred=w.apply_wac(z[t],zh,Y[t],X[t],Xh,d[t],dh);need(np.array_equal(pred[:,w.FROZEN],zh[:,w.FROZEN]),'intrinsic changed')
            if h.any():
                te=ds.loc[h];truth=c.finalize({k:te[k].to_numpy() for k in KEYS},te.W.to_numpy());ms=metrics(decode(pred[:h.sum()],te.W.to_numpy()),te,truth);om=old['cells'][p+'_'+lab]
                delta=max(abs(ms[k]-om['metrics']['restricted_offset'][k]) for k in ms);need(delta<=1e-13,'held parity');parity.append(delta)
                for k in ms:
                    current=ms[k]<=(.95 if k=='ioff_log_mae' else 1.05)*om['metrics']['restricted_B'][k];need(om['gates_vs_restricted_B'][k]==current,'gate parity');oldgate+=current;oldgates+=1
            pred=pred[h.sum():];need(np.all((np.exp(pred[:,0])>1e-9)&(np.exp(pred[:,0])<2.)),'Vt0');q=decode(pred,ge.W.to_numpy());ex=c.extract(q);need(all(np.isfinite(ex[k]).all() and (ex[k]>0).all() for k in ('Ion','Ioff','Ieff')),'currents');cp[p,lab]=q
    need(set(reads)==set(allowed.values()) and len(reads)==2,'WAC-only reads')
    T=np.array([c.logic_metrics(cp['n',n],cp['p',p])['tpd'].reshape(15,21) for n in labels for p in labels]);need(T.shape==(25,15,21) and np.isfinite(T).all() and np.all(T>0),'delay')
    regret=100*(T/T.min(axis=2,keepdims=True)-1.);primary=np.argmin(T[0],axis=1);robust=np.argmin(regret.max(axis=0),axis=1)
    def vals(j):
        rr=regret[:,np.arange(15),j];means=rr.mean(axis=1)
        return {'mean_worst_model_pct':float(means.max()),'worst_context_pct':float(rr.max()),'mean_full_model_pct':float(means[0]),'median_model_mean_pct':float(np.median(means)),'mean_over_25_model_means_pct':float(means.mean()),'models_at_most_0p3_mean':int((means<=.3).sum()),'contexts_max_regret_at_most_0p3':int((rr.max(axis=0)<=.3).sum()),'max_per_context_marginal_price_pct':float(rr[0].max())}
    a,zv=vals(primary),vals(robust);improve=a['mean_worst_model_pct']-zv['mean_worst_model_pct'];gate={'held_exact_gates':oldgate==oldgates==56,'material_at_least_0p05pp':improve>=.05,'worst_mean_at_most_0p3':zv['mean_worst_model_pct']<=.3,'primary_price_at_most_0p3':zv['mean_full_model_pct']<=.3}
    out={'scope':'conditional WAC fit-variation decision robustness, 25 deterministic combinations; not official score, no independent circuit labels, no adopted depths','old_metric_max_delta':max(parity),'old_cells_checked':len(parity),'old_gates_passed':int(oldgate),'old_gates_total':oldgates,'fit_count':10,'nominal_checkpoint_reloaded':True,'WAC_train_CSV_reads':len(reads),'test_or_nominal_or_mc_CSV_reads':0,'contexts':15,'depth_grid_count':21,'scenario_count':25,'primary':a,'robust':zv,'changed_contexts':int((primary!=robust).sum()),'mean_worst_model_regret_improvement_pp':improve,'decision_variant_diversity_contexts':int(sum(len(set(np.argmin(T[:,j],axis=1)))>1 for j in range(15))),'gates':gate,'provisional_research_gate_all':all(gate.values()),'old_R4_unchanged':True,'adopted':False}
    need(before=={str(p):sha(p) for p in paths},'input mutation');print(json.dumps(out,indent=2,allow_nan=False))
finally: pd.read_csv=read
