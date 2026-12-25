"""Exact historical Task1 OOF endpoint handoff, all rows strictly private."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,hashlib,json,io
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path.insert(0,str(P/'task1_vt_offset_oof'))
from vt_offset_oof import r,fit,need,metrics,errors,gate,prior_match,c,BASE,MODELS
from mbcfet_kit.compact import VDD
SUFFIX=['logIoff','logIon','Ion_A','Id_lowgate_A','Cgg_F','Vtsat_V']
COLUMN=['logId_vd0.65_vg0.00','logId_vd0.65_vg0.65','Id_vg0.65_vd0.650','Id_vg0.325_vd0.650','Cgg_vd0_vg0.65']
HANDOFF=('B_RBF','offset_RBF')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parity(x,y,acc):
    if isinstance(y,dict):
        need(set(x)==set(y),'archived dict keys mismatch')
        for k in y:parity(x[k],y[k],acc)
    elif isinstance(y,list):
        need(len(x)==len(y),'archive list length')
        for a,b in zip(x,y):parity(a,b,acc)
    elif isinstance(y,float):
        need(np.isfinite(x) and np.isfinite(y),'nonfinite numeric comparison')
        d=abs(float(x)-y);need(d<=1e-12,'archived metric difference exceeds 1e-12')
        acc['float_memberships']+=1;acc['exact_float_memberships']+=int(d==0)
        acc['max_abs_difference']=max(acc['max_abs_difference'],d)
    else:
        need(x==y,'archived count/gate/status mismatch')
        acc['exact_nonfloat_memberships']+=1
def main():
    offset_root=P/'task1_vt_offset_oof';old_root=P/'task1_oof'
    archived=json.loads((offset_root/'aggregate.json').read_text());old=json.loads((old_root/'aggregate.json').read_text())
    need(archived['complete'] and archived['rows']==2400,'old offset replay incomplete')
    need(sha(offset_root/'vt_offset_oof.py')==archived['source_sha256'] and sha(offset_root/'LOCK.md')==archived['lock_sha256'],'old offset source/lock')
    need(sha(P/'task1_vt_offset'/'vt_offset.py')==archived['offset_source_sha256'],'old offset source dependency')
    need(sha(old_root/'aggregate.json')==archived['prior_oof_aggregate_sha256'],'baseline old aggregate hash')
    need(sha(old_root/'task1_oof.py')==old['source_sha256'] and sha(old_root/'LOCK.md')==old['lock_sha256'],'old base source/lock')
    sources=[offset_root/'vt_offset_oof.py',offset_root/'LOCK.md',offset_root/'aggregate.json',old_root/'task1_oof.py',old_root/'LOCK.md',old_root/'aggregate.json',
       P/'task1_vt_offset'/'vt_offset.py',P/'latent_kernel'/'latent_kernel.py',P/'pilot'/'root_pilot.py',P/'recovered'/'cubic_pilot.py',
       P/'recovered'/'ioff_inverse_pilot.py',P/'bounded'/'smooth_interval.py',
       *[r.KIT/'data'/f'device_train_{p}.csv'for p in 'np']]
    initial={x:sha(x)for x in sources}
    cells={};pools={k:[]for k in MODELS};ys=[];seen=set();maxbase=0.;handoff=[];orig={}
    comp={'float_memberships':0,'exact_float_memberships':0,'max_abs_difference':0.,'exact_nonfloat_memberships':0}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and not d[r.GEO].duplicated().any(),'schema/duplicate geometry')
        need(d.type.eq(p).all(),'polarity')
        pos=[cols.index(q)for q in COLUMN]
        order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
        folds=np.empty(len(d),int);folds[order]=np.arange(len(d))%5;need(np.array_equal(np.bincount(folds),np.full(5,240)))
        orig[p]=(d[['design_id','type',*COLUMN,'Vtsat']].copy(),folds.copy())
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
                need(good.all(),'strict threshold domain')
                cp=base.copy();cp[:,0]=np.log(vt)
                need(np.array_equal(cp[:,1:],base[:,1:]),'other CP drift')
                rec['six_other_CP_bitwise_equal'][arm]=True
                arms[arm]=(cp,r.forward(cp,hx.W.to_numpy(),sh))
            y=te[cols].to_numpy(float);ys.append(y)
            for k,(_,f) in arms.items():
                q=errors(y,f);m=metrics(y,f,q)
                rec['metrics'][k]=m;pools[k].append((f,q))
            for k in BASE:
                diff=prior_match(rec['metrics'][k],old['cells'][name]['metrics'][k]);need(diff<1e-10,'baseline mismatch');maxbase=max(maxbase,diff)
            rec['gates']={k:{'vs_'+ref:gate(rec['metrics'][k],rec['metrics'][ref]) for ref in BASE} for k in MODELS[2:]}
            parity(rec,archived['cells'][name],comp)
            cells[name]=rec
            frow=te[['design_id','type']].copy();frow['fold']=j
            observed=te[COLUMN+['Vtsat']].to_numpy(float)
            for key,arr in [('true',observed)]+[(arm,np.column_stack([arms[arm][1][:,pos],
               np.exp(arms[arm][0][:,0])-VDD*np.exp(arms[arm][0][:,1])])) for arm in HANDOFF]:
                need(arr.shape==(240,6) and np.isfinite(arr).all() and (arr[:,2:5]>0).all(),'invalid private endpoints')
                for idx,col in enumerate(SUFFIX):frow[key+'_'+col]=arr[:,idx]
            for arm in HANDOFF:
                cp=r.decode(arms[arm][0],hx.W.to_numpy(),sh)
                need(np.array_equal(cp['Vt0']-VDD*cp['dibl'],frow[arm+'_Vtsat_V'].to_numpy()),'Vtsat reconstruction drift')
            handoff.append(frow)
            print(name,'archived parity float max',comp['max_abs_difference'],flush=True)
    y=np.concatenate(ys);need(len(y)==len(seen)==2400)
    agg={}
    for k,arr in pools.items():agg[k]=metrics(y,np.concatenate([x[0]for x in arr]),np.concatenate([x[1]for x in arr]))
    for k in BASE:
        diff=prior_match(agg[k],old['aggregate'][k]);need(diff<1e-10);maxbase=max(maxbase,diff)
    parity(agg,archived['aggregate'],comp)
    summary={}
    for k in MODELS[2:]:
        summary[k]={}
        for ref in BASE:
            vals=[v['gates'][k]['vs_'+ref]for v in cells.values()]
            summary[k]['vs_'+ref]={'passed':sum(sum(g.values())for g in vals),'total':8*len(vals),'whole_cells':sum(len(g)==8 and all(g.values())for g in vals),'all_pass':all(len(g)==8 and all(g.values())for g in vals)}
    parity(summary,archived['gate_summary'],comp)
    need(all(sha(q)==v for q,v in initial.items()),'source/data changed')
    rows=pd.concat(handoff,ignore_index=True)
    cols=['design_id','type','fold']+[key+'_'+s for key in ('true',*HANDOFF)for s in SUFFIX]
    need(list(rows)==cols and rows.shape==(2400,21) and not rows[['type','design_id']].duplicated().any(),'handoff keys')
    for p in 'np':
        d,f=orig[p];z=rows.loc[rows.type.eq(p)].set_index('design_id').loc[d.design_id]
        need(len(z)==1200 and np.array_equal(z.fold.to_numpy(),f),'fold alignment')
        need(np.array_equal(z[['true_'+s for s in SUFFIX]].to_numpy(),d[COLUMN+['Vtsat']].to_numpy()),'truth alignment')
    body=rows.to_csv(index=False,float_format='%.17g',lineterminator='\n')
    reload=pd.read_csv(io.StringIO(body),float_precision='round_trip',dtype={'design_id':str,'type':str})
    need(rows[['design_id','type','fold']].equals(reload[['design_id','type','fold']]),'roundtrip IDs/folds')
    need(np.array_equal(rows[cols[3:]].to_numpy(),reload[cols[3:]].to_numpy()),'lossy endpoints serialization')
    csv=HERE/'PRIVATE_HELD_ENDPOINTS_NOT_SUBMISSION.csv'
    report=HERE/'aggregate.json';manifest=HERE/'PRIVATE_HANDOFF_MANIFEST.json'
    need(not any(p.exists()for p in (csv,manifest,report)),'no overwrite')
    csv.write_text(body,encoding='utf-8')
    digest=hashlib.sha256('\n'.join(f'{a}:{b}:{c}'for a,b,c in zip(rows.type,rows.design_id,rows.fold)).encode()).hexdigest()
    man={'scope':'private authorized row alignment, not submission','file_sha256':sha(csv),'file_bytes':csv.stat().st_size,
       'key_fold_order_sha256':digest,'columns':cols,'row_count':len(rows),'source_inputs_sha256':{str(x):v for x,v in initial.items()},
       'fit_archive_parity':True,'order':'n folds 0..4 then p folds 0..4, each original input order'}
    manifest.write_text(json.dumps(man,indent=2,allow_nan=False)+'\n')
    out={'scope':'private historical OOF endpoint handoff generation; exact archived fixed 4-arm Task1 replay, no new fit variant/hidden score/candidate change',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
      'rows':len(rows),'rows_per_polarity':{'n':1200,'p':1200},'folds_per_polarity':5,'train_per_fold':960,'held_per_fold':240,
      'unique_type_id_pairs':len(seen),'private_endpoint_columns':len(cols)-3,'all_held_finite_positive_nonlog_current_cap':True,
      'exact_truth_and_fold_alignment':True,'numeric_roundtrip_exact':True,
      'archive_parity':comp,'legacy_base_prior_match_max_abs':maxbase,'gate_summary':summary,
      'aggregate':agg,'cell_metric_counts':{'arms':len(MODELS),'cells':len(cells)},'private_only':True}
    report.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('FINAL',json.dumps({k:v for k,v in out.items() if k!='aggregate'},allow_nan=False),flush=True)
if __name__=='__main__':main()
