"""Prelocked matched three-total classical control on historical WAC TRAIN views."""
import os,sys,json,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn
from scipy.special import logsumexp
from scipy.spatial.distance import pdist,cdist
from scipy.linalg import cho_factor,cho_solve
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
P=Path("track1_private").resolve();HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery'),str(P/'wac_depth_hold')]
import wac_offset_transfer as prior
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,encode,decode,metrics,mask,anchor_features
from wac_depth import direct,score
GROUPS=tuple([KEYS.index(k) for k in x] for x in [('Rc','Rv','Rx'),('Cint',),('Cgc','Cfr','Cis')])
END=('ion_mare','ioff_log_mae');PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
GRID=[(a,l) for a in (.1,.01,1.) for l in (None,.001,.01)]
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def totals(z):return np.column_stack([logsumexp(z[:,g],axis=1) for g in GROUPS])
def selected_score(m,ref):
    r={k:m[k]/max(ref[k],1e-12) for k in END+PRIO}
    return float(.4*r[END[0]]+.4*r[END[1]]+.2*np.mean([r[k] for k in PRIO])+.5*np.mean([max(r[k]-1.05,0.) for k in PRIO]))
def measure(z,df):
    cp=decode(z,df.W.to_numpy());t=c.finalize({k:df[k].to_numpy() for k in KEYS},df.W.to_numpy())
    q=c.extract(cp);need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2.)) and all(np.isfinite(q[k]).all() and (q[k]>0).all() for k in ('Ion','Ioff','Ieff')),'invalid currents/CP')
    m=metrics(cp,df,t);need(all(np.isfinite(v) and v>=0 for v in m.values()),'invalid metrics')
    return m
def prepare(bt,bh,zt,Xt,Xh,wt,wh):
    scaler=StandardScaler().fit(Xt);a=scaler.transform(Xt);z=scaler.transform(Xh)
    ft=anchor_features(a,wt);fh=anchor_features(z,wh);fzero=anchor_features(z,np.zeros_like(wh))
    res=totals(zt)-totals(bt);sc=res.std(axis=0);need(np.isfinite(sc).all() and (sc>0).all(),'train scales')
    y=res/sc; xt=np.column_stack([a,2*wt-1]);xh=np.column_stack([z,2*wh-1])
    ds=pdist(xt);ds=ds[ds>0];need(len(ds)>0 and np.isfinite(ds).all(),'kernel distance')
    ell=float(np.median(ds));K=np.exp(-cdist(xt,xt,'sqeuclidean')/(2*ell**2))*wt[:,None]*wt[None,:]
    H=np.exp(-cdist(xh,xt,'sqeuclidean')/(2*ell**2))*wh[:,None]*wt[None,:]
    hz=np.column_stack([z,-np.ones_like(wh)])
    Hzero=np.exp(-cdist(hz,xt,'sqeuclidean')/(2*ell**2))*np.zeros_like(wh)[:,None]*wt[None,:]
    need(np.array_equal(fzero,np.zeros_like(fzero)) and np.array_equal(Hzero,np.zeros_like(Hzero)),'exact zero features')
    return dict(bt=bt,bh=bh,y=y,sc=sc,ft=ft,fh=fh,fzero=fzero,K=K,H=H,Hzero=Hzero,ell=ell)
def fit(ctx,cfg):
    alpha,lamb=cfg; start=time.monotonic()
    train=ctx['ft'];test=ctx['fh'];y=ctx['y']
    ridge=Ridge(alpha=alpha,fit_intercept=False).fit(train,y)
    err=y-ridge.predict(train);corr=ridge.predict(test);zero=ridge.predict(ctx['fzero'])
    diag={'alpha':alpha,'lambda':lamb,'train_rows':len(train),'train_residual_scaled_rms':float(np.sqrt(np.mean(err**2))), 'lengthscale':ctx['ell'] if lamb is not None else None}
    if lamb is not None:
        K=ctx['K'].copy();K.flat[::len(K)+1]+=lamb
        chol=cho_factor(K,lower=True,check_finite=True);coef=cho_solve(chol,err,check_finite=True)
        errnorm=float(np.max(np.abs(K@coef-err))/max(1.,float(np.max(np.abs(err)))))
        need(errnorm<=1e-10,'kernel solve residual')
        diag.update(kernel_relative_residual=errnorm,min_cholesky_diag=float(np.min(np.diag(chol[0]))))
        corr+=ctx['H']@coef;zero+=ctx['Hzero']@coef
    need(np.array_equal(zero,np.zeros_like(zero)),'zero closure')
    corr*=ctx['sc'];z=ctx['bh'].copy()
    for j,g in enumerate(GROUPS):z[:,g]+=corr[:,j,None]
    dtotal=float(np.max(np.abs(totals(z)-(totals(ctx['bh'])+corr))))
    dshare=max(float(np.max(np.abs((z[:,g]-logsumexp(z[:,g],axis=1)[:,None])-(ctx['bh'][:,g]-logsumexp(ctx['bh'][:,g],axis=1)[:,None])))) for g in GROUPS)
    need(dtotal<=1e-14 and dshare<=1e-14 and np.array_equal(z[:,prior.FROZEN],ctx['bh'][:,prior.FROZEN]) and np.isfinite(z).all(),'physical closures')
    diag.update(total_log_closure_abs=dtotal,share_log_closure_abs=dshare,intrinsic_exact=True,zero_depth_exact=True,wall_s=time.monotonic()-start)
    return z,diag
def main():
    start=time.monotonic()
    oldp=P/'wac_offset_transfer'/'aggregate.json';controlp=P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json'
    old=json.loads(oldp.read_text());controls=json.loads(controlp.read_text())
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior source mismatch')
    ck=P/'task1_vt_offset'/'checkpoint_private';allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values(),oldp,controlp,HERE/'LOCK.md',Path(__file__).resolve(),Path(c.__file__)]
    before={str(p):sha(p) for p in paths}
    reader=pd.read_csv;read_log=[]
    def guarded(path,*a,**kw):
        f=Path(path).resolve();need(f in set(allowed.values()),'unexpected CSV');read_log.append(f);return reader(path,*a,**kw)
    pd.read_csv=guarded;cells={}
    try:
        nom,_,_=oc.load(ck)
        for p in 'np':
            d=pd.read_csv(allowed[p]);need(len(d)==800 and d.design_id.is_unique and not d[GEO].duplicated().any() and d.wac.between(0,1).all(),'WAC contract')
            geom=d[GEO].copy();zb=prior.predict_nominal(nom,geom,p);X=b.feature_raw(geom);w=d.wac.to_numpy()
            for lab in prior.PANELS:
                h=mask(d,lab,p);t=~h;tr=d.loc[t];te=d.loc[h];name=p+'_'+lab
                need((t.sum(),h.sum())==(640,160) and set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy())),'outer partition')
                train_ix=np.flatnonzero(t);dh=lambda i:hashlib.sha256(f'ASK-WAC-TABM-NESTED-v1:{p}:{lab}:{d.design_id.iloc[i]}'.encode()).digest()
                order=sorted(train_ix,key=lambda i:(w[i],dh(i)) if lab=='low' else (-w[i],dh(i)) if lab=='high' else (dh(i),))
                v=np.zeros(len(d),bool);v[order[:128]]=True;u=t&~v
                need((u.sum(),v.sum())==(512,128) and not np.any(v&h) and set(d.loc[u,'design_id']).isdisjoint(d.loc[v,'design_id']),'inner partition')
                if lab=='low':need(w[v].max()<=w[u].min(),'low inner tail')
                if lab=='high':need(w[v].min()>=w[u].max(),'high inner tail')
                trI=d.loc[u];va=d.loc[v];zi=encode({k:trI[k].to_numpy() for k in KEYS});zt=encode({k:tr[k].to_numpy() for k in KEYS})
                ri=prior.apply_wac(zb[u],zb[v],zi,X[u],X[v],w[u],w[v]);mrI=measure(ri,va)
                ctx=prepare(zb[u],zb[v],zi,X[u],X[v],w[u],w[v]);inner=[]
                for j,cfg in enumerate(GRID):
                    pred,diag=fit(ctx,cfg);m=measure(pred,va);s=selected_score(m,mrI);need(np.isfinite(s),'inner score')
                    inner.append(dict(config_id=j,config=dict(alpha=cfg[0],lambda_=cfg[1]),score=s,metrics=m,diagnostics=diag))
                ci=min(range(len(inner)),key=lambda j:(inner[j]['score'],j))
                # Only now consult outer held labels for metrics.
                outer=prepare(zb[t],zb[h],zt,X[t],X[h],w[t],w[h]);z0,d0=fit(outer,GRID[0]);zs,ds=(z0,d0) if ci==0 else fit(outer,GRID[ci])
                m0=measure(z0,te);ms=measure(zs,te)
                zr=prior.apply_wac(zb[t],zb[h],zt,X[t],X[h],w[t],w[h]);mr=measure(zr,te)
                par=max(abs(mr[k]-old['cells'][name]['metrics']['restricted_offset'][k]) for k in mr);need(par<=1e-13,'restricted parity')
                dP,_=direct(tr,te[GEO+['wac']]);rd=score(te[['Ion','Ioff']].to_numpy(),dP[-1]);pdr=max(abs(rd[k]-controls['cells'][name]['endpoint']['direct_RBF'][k]) for k in rd);need(pdr<=1e-10,'direct parity')
                md={'ion_mare':rd['Ion_MARE'],'ioff_log_mae':rd['Ioff_log_MAE']}
                gates=lambda m:{**{f'vs_restricted_{k}':bool(m[k]<=1.05*mr[k]) for k in END+PRIO},**{f'vs_direct_RBF_{k}':bool(m[k]<=1.05*md[k]) for k in END}}
                cells[name]=dict(train=640,held=160,inner_fit=512,inner_val=128,inner_validation='depth_tail' if lab in ('low','high') else 'hash',inner_restricted=mrI,inner_search=inner,selected_config=ci,restricted=mr,direct_RBF=md,fixed_ridge=m0,selected=ms,diagnostic_fixed=d0,diagnostic_selected=ds,parity=dict(restricted=par,direct_RBF=pdr),gates_fixed_ridge=gates(m0),gates_selected=gates(ms))
                need(before=={str(p):sha(p) for p in paths},'source/input mutation')
                atomic(HERE/'partial_private.json',{'complete':len(cells)==8,'private_bindings':before,'cells':cells})
                print('CELL',name,'config',ci,'Ion MARE',ms['ion_mare'],'Ioff log MAE',ms['ioff_log_mae'],'noharm',sum(gates(ms).values()),flush=True)
        need(set(read_log)==set(allowed.values()) and len(read_log)==2,'unexpected reads')
        need(before=={str(p):sha(p) for p in paths},'source/input mutation')
    finally:pd.read_csv=reader
    need(len(cells)==8,'incomplete')
    groups={'all8':list(cells),'depth4':[k for k in cells if k.endswith(('_low','_high'))],'hash4':[k for k in cells if k.endswith(('_random','_random_new'))]}
    means={};gg={}
    for gr,names in groups.items():
        means[gr]={arm:{k:float(np.mean([cells[n][arm][k] for n in names])) for k in cells[names[0]][arm]} for arm in ('restricted','direct_RBF','fixed_ridge','selected')}
        gg[gr]={arm:{f'{base}_{k}':bool(means[gr][arm][k]<=.95*means[gr][base][k]) for base in ('restricted','direct_RBF') for k in END} for arm in ('fixed_ridge','selected')}
    cnt={a:sum(sum(v['gates_'+a].values()) for v in cells.values()) for a in ('fixed_ridge','selected')}
    out=dict(scope='Matched anchored 3-total classical train-only diagnostic, reused historical WAC TRAIN; no independent circuit scores, design or adoption.',versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),grid=[dict(alpha=a,lambda_=l) for a,l in GRID],selected_counts=[sum(v['selected_config']==i for v in cells.values()) for i in range(len(GRID))],groups=means,pooled_gates=gg,cell_no_harm_pass=cnt,cell_no_harm_total=72,research_gate=bool(cnt['selected']==72 and all(gg['all8']['selected'].values())),adopted=False,wall_s=time.monotonic()-start,cells=cells)
    atomic(HERE/'aggregate.json',out)
    print('COMPLETE',json.dumps({k:v for k,v in out.items() if k!='cells'},allow_nan=False),flush=True)
if __name__=='__main__':main()
