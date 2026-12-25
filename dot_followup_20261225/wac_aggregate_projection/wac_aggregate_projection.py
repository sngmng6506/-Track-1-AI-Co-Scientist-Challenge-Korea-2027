"""Fixed direct aggregate + endpoint CP assembly; held WAC depth views only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('wac_depth_hold','wac_endpoint_physical')]
import wac_depth as wd
import wac_endpoint_projection as ep
from mbcfet_kit.compact import CP_KEYS,finalize,extract,logic_metrics
ARMS=('prior_projection','aggregate_cubic_proj','aggregate_RBF_proj','aggregate_RBF_end_RBF_proj')
KEYS=('Rs','Cside','Cint','Ieff')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def rawcp(d):
    cp=finalize({k:d[k].to_numpy(float) for k in CP_KEYS},d.W.to_numpy())
    need(ep.valid_cp(cp),'provided CP not positive')
    return cp
def label_totals(cp):
    a=np.column_stack([cp[k] if k!='Ieff' else extract(cp)['Ieff'] for k in KEYS])
    need(np.isfinite(a).all() and np.all(a>0),'aggregate noisy targets invalid')
    return a
def aggregate_heads(tr,te):
    x,xh,X,Xh=wd.fixed_features(tr,te);y=np.log10(label_totals(rawcp(tr)))
    sy=StandardScaler().fit(y);target=sy.transform(y)
    model=Ridge(alpha=.1).fit(X,target);trend=model.predict(Xh);e=target-model.predict(X)
    dist=pdist(x,'euclidean');dist=dist[dist>0];need(len(dist)>0 and np.isfinite(dist).all(),'invalid ell')
    ell=float(np.median(dist));K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2))
    K.flat[::len(K)+1]+=.001;sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True)
    values=[10.**sy.inverse_transform(z) for z in (trend,trend+H@sol)]
    need(all(np.isfinite(v).all() and np.all(v>0) for v in values),'aggregate model produced invalid values')
    return values,{'ell':ell,'lambda':.001,'alpha':.1,'normal_equation_max_abs':float(np.max(np.abs(K@sol-e)))}
def shares(tr):
    cp=rawcp(tr);out={}
    for key,parts in [('Rs',('Rc','Rv','Rx')),('Cside',('Cgc','Cfr','Cis'))]:
        a=np.column_stack([cp[k] for k in parts]);q=(a/a.sum(axis=1)[:,None]).mean(axis=0);q=q/q.sum()
        need(np.all(q>0) and np.isclose(q.sum(),1,rtol=0,atol=1e-15),'invalid normalized share')
        out[key]=(parts,q)
    return out
def assemble(base,te,totals,sh):
    cp={k:np.array(base[k],copy=True) for k in CP_KEYS}
    for key,j in [('Rs',0),('Cside',1)]:
        parts,q=sh[key]
        for k,ratio in zip(parts,q):cp[k]=totals[:,j]*ratio
    cp['Cint']=totals[:,2].copy()
    out=finalize(cp,te.W.to_numpy())
    need(ep.valid_cp(out),'invalid assembled CP')
    er=max(float(np.max(np.abs(out[k]-totals[:,j])/totals[:,j])) for j,k in enumerate(KEYS[:3]))
    need(er<=1e-14,'assembled aggregate mismatch')
    need(all(np.array_equal(out[k],base[k]) for k in ('Vt0','K','dibl','n')),'untargeted intrinsic CP changes')
    return out,er
def component_metrics(obs_values,pred_values):
    out={}
    for j,key in enumerate(KEYS):
        y=obs_values[:,j];f=pred_values[:,j]
        need(np.isfinite(f).all() and np.all(f>0),'component invalid')
        e=np.log10(f/y)
        out[key+'_MARE']=float(np.mean(np.abs(f/y-1.)))
        out[key+'_log_MAE']=float(np.mean(np.abs(e)))
        out[key+'_log_p95']=float(np.quantile(np.abs(e),.95))
        out[key+'_mean_signed_log']=float(e.mean())
    return out
def cp_metrics(cp,te,obs,noisy_values):
    m=ep.summarize(ep.truth(te),ep.endpoints(cp));pred=label_totals(cp)
    m.update(component_metrics(noisy_values,pred))
    p=logic_metrics(cp,cp)['tpd'];y=logic_metrics(obs,obs)['tpd'];need(np.all(p>0)&np.all(y>0)&np.isfinite(p).all(),'invalid CP proxy delay')
    m['self_polarity_delay_proxy_MARE']=float(np.mean(abs(p/y-1.)))
    m['self_polarity_delay_proxy_log_p95']=float(np.quantile(np.abs(np.log10(p/y)),.95))
    return m,pred
def gates(base,new):
    kk=['Rs_MARE','Rs_log_p95','Cside_MARE','Cside_log_p95','Cint_MARE','Cint_log_p95','Ioff_log_MAE','Ioff_log_p95','Ion_log_MAE','Ion_log_p95','Ioff_optimism_p95','Ion_optimism_p95','Ieff_MARE','self_polarity_delay_proxy_MARE']
    return {k:bool(new[k]<=1.05*base[k]+1e-12) for k in kk}
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE/'aggregate.json');args=a.parse_args();t=time.perf_counter()
    old=json.loads((HERE.parent/'wac_endpoint_physical'/'aggregate.json').read_text())
    old_depth=json.loads((HERE.parent/'wac_depth_hold'/'wac_depth_aggregate.json').read_text())
    res={'scope':'WAC depth blocks, aggregate assembly and endpoint projection; no true paired circuit, optimum or adoption',
         'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),
         'deps_sha256':{'wac_depth.py':sha(wd.__file__),'wac_endpoint_projection.py':sha(ep.__file__)},
         'cells':{}}
    for pol in 'np':
        d=pd.read_csv(wd.r.KIT/'data'/f'wac_train_{pol}.csv')
        need(len(d)==800 and d.design_id.is_unique,'WAC 800 rows contract')
        masks={'lowDepth':(d.wac<=d.wac.quantile(.2)).to_numpy(),'highDepth':(d.wac>=d.wac.quantile(.8)).to_numpy()}
        for view,mask in masks.items():
            label=pol+'_'+view;h=wd.grouped_mask(d,mask);tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(len(te)==160 and len(tr)==640 and not set(tr.design_id)&set(te.design_id) and not set(map(tuple,tr[wd.GEO].to_numpy()))&set(map(tuple,te[wd.GEO].to_numpy())),'depth split mismatch')
            obs=rawcp(te);noisy_values=label_totals(obs);sh=shares(tr)
            base,prior_head,diag=ep.base_fit(tr,te)
            ends,enddiag=wd.direct(tr,te);end_cubic,end_RBF=[np.log10(z[:,::-1]) for z in ends]
            need(np.max(np.abs(prior_head-end_cubic))<1e-12,'old and direct cubic heads differ')
            direct_check={}
            for key,f in [('cubic',ends[0]),('cubic_RBF',ends[1])]:
                m=wd.score(te[wd.OUT].to_numpy(),f);diff=max(abs(m[k]-old_depth['cells'][label]['models'][key][k]) for k in m)
                need(diff<1e-12,'archived direct head fingerprint mismatch');direct_check[key]=diff
            totals,aggdiag=aggregate_heads(tr,te)
            prior,prior_diag=ep.project(base,prior_head);need(prior is not None,'prior physical projection was valid previously')
            pm,pp=cp_metrics(prior,te,obs,noisy_values)
            old_key=pol+('_lowWAC' if view=='lowDepth' else '_highWAC')
            old_metrics=old['cells'][old_key]['metrics']['physical_endpoint_projection']
            diff=max(abs(pm[k]-v) for k,v in old_metrics.items());need(diff<1e-10,'prior physical fingerprint mismatch')
            rec={'train':len(tr),'held':len(te),'group_extra':int(h.sum()-mask.sum()),'prior_fingerprint_max_abs':diff,
                 'direct_head_fingerprint_max_abs':direct_check,'aggregate_diagnostic':aggdiag,
                 'aggregate_models':{name:component_metrics(noisy_values,v) for name,v in zip(('cubic','RBF'),totals)},
                 'models':{'prior_projection':{'metrics':pm,'projection':prior_diag,'status':'BASELINE'}}}
            for name,tot,end in zip(ARMS[1:],(totals[0],totals[1],totals[1]),(end_cubic,end_cubic,end_RBF)):
                cp,er=assemble(base,te,tot,sh);cand,pdiag=ep.project(cp,end)
                out={'assembly_max_total_relative':er,'projection':pdiag,'status':'HOLD'}
                if cand is not None:
                    m,p=cp_metrics(cand,te,obs,noisy_values)
                    # Physical Ieff is not separately fitted/enforced: quantify gap
                    # to direct Ieff head without treating it as independent truth.
                    coherence=float(np.mean(abs(p[:,3]/tot[:,3]-1)))
                    g=gates(pm,m);out.update(metrics=m,gates=g,status='PASS' if all(g.values()) else 'FAIL',
                                             reconstructed_vs_direct_Ieff_MARE=coherence)
                    need(np.max(abs(p[:,:3]-tot[:,:3])/tot[:,:3])<1e-14,'projection changed assembled totals')
                rec['models'][name]=out
            res['cells'][label]=rec
            print(label,json.dumps({n:{'status':v['status'],'metrics':v.get('metrics'),'gates':v.get('gates')} for n,v in rec['models'].items()},allow_nan=False),flush=True)
    # Independent companion may be generated later; confirm numerical
    # equivalence to the multi-output direct-component fit if available.
    component_path=HERE.parent/'wac_component_hold'/'wac_component_aggregate.json'
    res['companion_fingerprint']=None
    if component_path.exists():
        companion=json.loads(component_path.read_text());ff={}
        for label,cell in res['cells'].items():
            for arm in ('cubic','RBF'):
                a=cell['aggregate_models'][arm];b=companion['cells'][label]['models']['direct_'+arm]
                dif=[]
                for key in KEYS:
                    kb='Ieff_cp_proxy' if key=='Ieff' else key
                    for v,vb in [('MARE','MARE'),('log_MAE','log_MAE'),('log_p95','p95_abs_log'),('mean_signed_log','signed_log')]:
                        dif.append(abs(a[key+'_'+v]-b[kb+'_'+vb]))
                md=max(dif);need(md<1e-11,'companion aggregate fingerprint mismatch');ff[label+'/'+arm]=md
        res['companion_fingerprint']={'source_sha256':sha(component_path),'max_abs_per_arm':ff,'max_abs':max(ff.values())}
    res['equal_view']={}
    for name in ARMS:
        cells=[c['models'][name] for c in res['cells'].values()]
        if not all('metrics' in c for c in cells):res['equal_view'][name]={'incomplete':True};continue
        res['equal_view'][name]={'metrics':{k:float(np.mean([v['metrics'][k] for v in cells])) for k in cells[0]['metrics'] if k!='rows'},
                                 'held_memberships':sum(v['metrics']['rows'] for v in cells),'full_cell_pass_count':sum(v['status']=='PASS' for v in cells)}
        if name!='prior_projection':
            res['equal_view'][name]['reconstructed_vs_direct_Ieff_MARE']=float(np.mean([v['reconstructed_vs_direct_Ieff_MARE'] for v in cells]))
    res['elapsed_seconds']=time.perf_counter()-t
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(res,indent=2,allow_nan=False))
    print(json.dumps(res['equal_view'],indent=2))
if __name__=='__main__':main()
