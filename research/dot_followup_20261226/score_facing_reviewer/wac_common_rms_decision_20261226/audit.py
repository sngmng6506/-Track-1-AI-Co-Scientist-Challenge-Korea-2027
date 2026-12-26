import os,sys,json,hashlib,time,ast,importlib.util,warnings,importlib.metadata
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
P=Path('track1_private').resolve();HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'wac_tabm_total_scale_ablation_20261226'))
import audit as A
from audit import prior,oc,b,c,KEYS,GEO,decode,encode,metrics,mask,need,sha
from mbcfet_kit import CP_KEYS,LOG_KEYS,DEV_KEYS,NSH,finalize
spec=importlib.util.spec_from_file_location('matched_classical',P/'wac_matched_total_classical_20261226'/'audit.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
def atomic(dst,v):
    q=dst.with_suffix('.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(q,dst)
def official_class(path):
    tree=ast.parse(Path(path).read_text(),filename=str(path));defs=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='CompactNet'];need(len(defs)==1,'official class contract')
    ns=dict(np=np,pd=pd,MLPRegressor=MLPRegressor,StandardScaler=StandardScaler,CP_KEYS=CP_KEYS,LOG_KEYS=LOG_KEYS,DEV_KEYS=DEV_KEYS,NSH=NSH,finalize=finalize,IN=DEV_KEYS+['W'])
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),ns)
    return ns['CompactNet']
def cp_valid(cp):
    return all(np.isfinite(cp[k]).all() and np.all(cp[k]>0) for k in KEYS) and np.all(cp['n']>=1) and np.all(cp['Vt0']<2.)
def read_regret(t,js):
    rr=100*(t/t.min(axis=-1,keepdims=True)-1.)
    v=rr[...,np.arange(15),js]
    need(np.isfinite(v).all() and np.all(v>=0),'valid regret')
    return v
def report_single(t,j):
    r=read_regret(t,j)
    return dict(mean_pct=float(r.mean()),max_context_pct=float(r.max()),median_pct=float(np.median(r)),contexts_over_point3=int((r>.3).sum()),mean_delay_change_vs_zero_pct=float(np.mean(100*(t[np.arange(15),j]/t[:,0]-1))))
def report_committee(t,j):
    r=read_regret(t,j);means=r.mean(axis=1);mm=r.max(axis=0)
    return dict(mean_worst_model_pct=float(means.max()),worst_context_pct=float(r.max()),mean_full_model_pct=float(means[0]),median_model_mean_pct=float(np.median(means)),mean_over_25_model_means_pct=float(means.mean()),models_at_most_0p3_mean=int((means<=.3).sum()),contexts_max_regret_at_most_0p3=int((mm<=.3).sum()),max_per_context_marginal_price_pct=float(r[0].max()))
def main():
    need(importlib.metadata.version('tabm')=='0.0.3','official release')
    oldp=P/'wac_offset_transfer'/'aggregate.json';old=json.loads(oldp.read_text());oldrp=P/'wac_fixed_recipe_regret_20261226'/'aggregate.json';archive=json.loads(oldrp.read_text())
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior source parity')
    ckp=P/'task1_vt_offset'/'checkpoint_private';allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    baselinesrc=b.KIT/'baseline'/'common.py';paths=[ckp/oc.BASE_NAME,ckp/oc.OFFSET_NAME,*allowed.values(),*source.values(),Path(A.__file__),Path(C.__file__),baselinesrc,Path(c.__file__),oldp,oldrp,HERE/'LOCK.md',Path(__file__).resolve()];before={str(p):sha(p) for p in paths}
    oldread=pd.read_csv;reads=[]
    def guarded(path,*a,**kw):
        q=Path(path).resolve();need(q in set(allowed.values()),'unexpected data read');reads.append(q);return oldread(path,*a,**kw)
    labels=('all',*prior.PANELS);grid=np.linspace(0.,1.,21)
    contexts=[dict(c.SPEC['reference_device'],ksp=case['ksp'],Tsp=case['Tsp'],W=W) for case in c.SPEC['wac_cases'] for W in c.SPEC['wac_widths_nm']]
    need(len(contexts)==15,'15 contexts')
    ge=pd.DataFrame([{k:q[k] for k in GEO} for q in contexts for _ in grid],columns=GEO);depth=np.tile(grid,15)
    need(all(np.all((ge[k]>=lo)&(ge[k]<=hi)) for k,(lo,hi) in c.BOUNDS.items() if k in GEO),'bounds')
    need(np.all(c.process_ok({k:ge[k].to_numpy() for k in GEO})) and np.all(ge.Vth0==c.SPEC['reference_device']['Vth0']),'reference input contract')
    cp={};cp_old={};diag={};parity=[];CompactNet=official_class(baselinesrc);pd.read_csv=guarded
    try:
        nom,_,_=oc.load(ckp)
        for pi,p in enumerate('np'):
            ds=pd.read_csv(allowed[p]);need(len(ds)==800 and ds.design_id.is_unique and not ds[GEO+['wac']].duplicated().any() and ds.wac.between(0,1).all(),'WAC TRAIN schema')
            g=ds[GEO].copy();z=prior.predict_nominal(nom,g,p);zg=prior.predict_nominal(nom,ge,p);X=b.feature_raw(g);Xg=b.feature_raw(ge);d=ds.wac.to_numpy();Y=encode({k:ds[k].to_numpy() for k in KEYS})
            for lab in labels:
                t=np.ones(len(ds),bool) if lab=='all' else ~mask(ds,lab,p);h=~t
                need((t.sum(),h.sum())==((800,0) if lab=='all' else (640,160)),'prior split')
                zh=np.concatenate([z[h],zg]);xh=np.concatenate([X[h],Xg]);dh=np.r_[d[h],depth]
                pred=prior.apply_wac(z[t],zh,Y[t],X[t],xh,d[t],dh);need(np.array_equal(pred[:,prior.FROZEN],zh[:,prior.FROZEN]),'old intrinsic changed')
                if h.any():
                    te=ds.loc[h];truth=c.finalize({k:te[k].to_numpy() for k in KEYS},te.W.to_numpy());ms=metrics(decode(pred[:h.sum()],te.W.to_numpy()),te,truth);om=old['cells'][p+'_'+lab]['metrics']['restricted_offset'];delta=max(abs(ms[k]-om[k]) for k in ms);need(delta<=1e-13,'old held parity');parity.append(delta)
                q=pred[h.sum():];need(np.array_equal(q[depth==0],zg[depth==0]),'old depth zero');q=decode(q,ge.W.to_numpy());need(cp_valid(q),'old valid cp');cp_old[(p,lab)]=q
            cp[(p,'restricted')]=cp_old[p,'all']
            rc,_=C.fit(C.prepare(z,zg,Y,X,Xg,d,depth),C.GRID[0]);rc=decode(rc,ge.W.to_numpy());need(cp_valid(rc),'3total classical physical validity');cp[(p,'classical3_Ridge')]=rc
            seed=2026122611450+1000*pi+2000;final={}
            for arm,shared in [('TabM_standard',False),('TabM_common_RMS',True)]:
                got={}
                def receive(ep,zh):got['z']=zh
                fd=A.fit(z,zg,Y,X,Xg,d,depth,seed,A.GRID[1],[256],receive,shared)
                zh=got['z'];need(np.array_equal(zh[depth==0],zg[depth==0]),'TabM anchor zero');mcp=decode(zh,ge.W.to_numpy());need(cp_valid(mcp),'TabM CP validity');cp[(p,arm)]=mcp
                final[arm]=dict(target_sd=fd['target_sd'],applied_scale=fd['applied_scale'],train_steps=fd['train_steps'],parameters=fd['parameters'],zero_depth_exact=fd['zero_depth_exact'],intrinsic_exact=fd['intrinsic_exact'],total_log_closure_le_1e_14=fd['total_log_closure_le_1e-14'],share_log_closure_le_1e_14=fd['share_log_closure_le_1e-14'])
            need(np.array_equal(final['TabM_standard']['target_sd'],final['TabM_common_RMS']['target_sd']),'matched scales')
            with warnings.catch_warnings(record=True) as wm:
                warnings.simplefilter('always');direct=CompactNet(inputs=DEV_KEYS+['W','wac']).fit({p:ds});dc=direct({**{k:ge[k].to_numpy()for k in GEO},'wac':depth},p)
            valid=cp_valid(dc)
            if valid:cp[(p,'official_direct_CP')]=dc
            diag[p]=dict(train_rows=800,steps=final['TabM_common_RMS']['train_steps'],paired_architecture_params=final['TabM_common_RMS']['parameters'],core_anchor_share_total_closures=True,direct_valid=bool(valid),direct_warnings=[v.category.__name__ for v in wm],direct_iterations=int(direct.m[p][2].n_iter_))
            print('FIT',p,diag[p],flush=True)
        need(set(reads)==set(allowed.values()) and len(reads)==2,'no extra input reads')
        T=np.array([c.logic_metrics(cp_old['n',n],cp_old['p',p])['tpd'].reshape(15,21) for n in labels for p in labels]);need(T.shape==(25,15,21) and np.isfinite(T).all() and (T>0).all(),'old delay grid')
        old_point=np.argmin(T[0],axis=1);R=100*(T/T.min(axis=2,keepdims=True)-1.);old_robust=np.argmin(R.max(axis=0),axis=1)
        r0=report_committee(T,old_point);r1=report_committee(T,old_robust)
        rp=max(abs(r0[k]-archive['primary'][k]) for k in r0);rr=max(abs(r1[k]-archive['robust'][k]) for k in r1)
        need(max(rp,rr)<=1e-12 and int((old_point!=old_robust).sum())==archive['changed_contexts'],'old 25 scenario result parity')
        models=['restricted','classical3_Ridge','TabM_standard','TabM_common_RMS'];direct_complete=all((p,'official_direct_CP')in cp for p in 'np')
        if direct_complete:models.append('official_direct_CP')
        delays={m:c.logic_metrics(cp['n',m],cp['p',m])['tpd'].reshape(15,21)for m in models}
        need(np.array_equal(delays['restricted'],T[0]),'old full model exact delay')
        need(all(np.isfinite(t).all() and (t>0).all()for t in delays.values()),'all model delay validity')
        choices={'old_point':old_point,'old_pointwise_minimax':old_robust,**{m:np.argmin(t,axis=1) for m,t in delays.items() if m!='restricted'}}
        decision={m:dict(changed_vs_old=int((j!=old_point).sum()),mean_abs_depth_change_vs_old=float(np.mean(abs(j-old_point))*.05),max_abs_depth_change_vs_old=float(np.max(abs(j-old_point))*.05))for m,j in choices.items()}
        xreg={m:{arm:report_single(t,j)for arm,j in choices.items()}for m,t in delays.items()}
        old_scen={arm:report_committee(T,j)for arm,j in choices.items()}
        output=dict(scope='Model-only Task6 decision relevance on 15 official input contexts, same supplied FO3 helper and 21-depth grid; no hidden truth or R4 artifact, no adoption or new training labels.',contexts=15,depth_grid_count=21,prior_fit_scenarios=25,full_training_rows_per_polarity=800,tabm_seed_base=2026122611450,tabm_seed_offset_full=2000,matched_diagnostics=diag,models=models,full_old_held_cells=len(parity),old_held_parity_max=max(parity),old_committee_metric_parity_max=max(rp,rr),official_direct_valid=direct_complete,direct_endpoint_RBF_limitation='Ion/Ioff only, missing Ieff and load C, no fabricated FO3 objective',depth_changes=decision,model_specific_regret=xreg,prior_25_scenario_sensitivity=old_scen,old_R4_unchanged=True,actual_regret_available=False,adopted=False)
        need(before=={str(p):sha(p)for p in paths},'input or source mutation')
        atomic(HERE/'aggregate.json',output)
        atomic(HERE/'PRIVATE_depth_diagnostic.json',dict(scope='private non-submission model-only grid optimum; reference context order; no coordinates, no adoption',grid_indices_0_to_20=choices['TabM_common_RMS'].astype(int).tolist(),adopted=False))
        print('AGGREGATE',json.dumps(output,allow_nan=False),flush=True)
    finally:pd.read_csv=oldread
if __name__=='__main__':main()
