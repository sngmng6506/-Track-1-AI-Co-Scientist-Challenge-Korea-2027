import os,sys,json,hashlib,copy,time,importlib.metadata
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd,torch,tabm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
P=Path('track1_private').resolve();sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery'),str(P/'wac_depth_hold')]
import wac_offset_transfer as prior
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask,anchor_features
from wac_depth import direct,score
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
ARMS=('direct3','geometry_poly9','depth_poly9');TOTAL=('Rs','Cside','Cint');COMP={'Rs':('Rc','Rv','Rx'),'Cside':('Cgc','Cfr','Cis'),'Cint':('Cint',)};CORE=('Vt0','dibl','n','K');K=8;WIDTH=32;EPOCHS=(32,64,128);END=('ion_mare','ioff_log_mae');PROXY=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
def need(x,m):
    if not bool(x):raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def totals(cp):
    A=np.column_stack([cp[k] for k in TOTAL]);need(np.all(np.isfinite(A)) and np.all(A>0),'invalid totals');return A
def select_cp(cp,mask):return {k:np.asarray(v)[mask].copy() for k,v in cp.items()}
def assemble(cp,W,z):
    fac=np.exp(z);need(np.all(np.isfinite(fac)) and np.all(fac>0),'invalid positive factors');q={k:cp[k].copy() for k in KEYS};expected=totals(cp)*fac
    for j,g in enumerate(TOTAL):
        for part in COMP[g]:q[part]=cp[part]*fac[:,j]
    f=c.finalize(q,W);need(all(np.array_equal(f[k],cp[k])for k in CORE),'intrinsic changed');agg_err=float(np.max(np.abs(totals(f)/expected-1.)))
    share_err=max(float(np.max(np.abs(f[part]/f[g]-cp[part]/cp[g]))) for g,parts in COMP.items() for part in parts)
    need(agg_err<=1e-14 and share_err<=1e-14,'total or share closure');need(all(np.isfinite(f[k]).all() and (f[k]>0).all()for k in KEYS),'invalid CP');return f,agg_err,share_err
def net(arm,nf,seed):
    torch.manual_seed(seed);return tabm.TabM.make(n_num_features=nf,arch_type='tabm',k=K,n_blocks=2,d_block=WIDTH,dropout=0.,d_out=3 if arm=='direct3' else 9)
def features(arm,x,w):
    d=np.zeros(len(w)) if arm=='geometry_poly9' else 2*w-1
    return torch.tensor(np.column_stack([x,d]),dtype=torch.float32)
def pred(arm,m,x,w):
    u=m(x)
    if arm=='direct3':
        need(u.shape==(len(w),K,3),'direct shape');return u*w[:,None,None]
    need(u.shape==(len(w),K,9),'poly shape');basis=torch.stack([w,w*w,w*w*w],-1)[:,None,None,:]
    return (u.reshape(len(w),K,3,3)*basis).sum(-1)
def loss(arm,m,x,w,y):return ((pred(arm,m,x,w)-y[:,None,:])**2).mean()
def grad(arm,m,x,w,y):
    mc=copy.deepcopy(m).double();mc.eval();x=x[:4].double();w=w[:4].double();y=y[:4].double();l=loss(arm,mc,x,w,y);l.backward();errors=[]
    for p in mc.parameters():
        need(p.grad is not None and torch.isfinite(p.grad).all(),'invalid gradient');i=int(p.grad.abs().argmax());g=float(p.grad.reshape(-1)[i]);h=1e-6
        with torch.no_grad():
            q=p.view(-1);v=float(q[i]);q[i]=v+h;a=float(loss(arm,mc,x,w,y));q[i]=v-h;bb=float(loss(arm,mc,x,w,y));q[i]=v
        n=(a-bb)/(2*h);errors.append(abs(g-n)/(1+abs(g)+abs(n)))
    need(max(errors)<1e-5,'gradient check');return max(errors)
def train(arm,X,w,R,Xv,wv,Rv,seed,evaluate_epochs,epoch_limit,check_grad):
    sx=StandardScaler().fit(X);sc=R.std(axis=0);need(np.isfinite(sc).all() and np.all(sc>0),'invalid train residual scale');x=features(arm,sx.transform(X),w);dw=torch.tensor(w,dtype=torch.float32);y=torch.tensor(R/sc,dtype=torch.float32)
    xv=features(arm,sx.transform(Xv),wv);dv=torch.tensor(wv,dtype=torch.float32);yv=None if Rv is None else torch.tensor(Rv/sc,dtype=torch.float32)
    m=net(arm,x.shape[1],seed);err=grad(arm,m,x,dw,y) if check_grad else None
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0003);rng=torch.Generator().manual_seed(seed+100);vals={};steps=0
    for epoch in range(1,epoch_limit+1):
        m.train()
        for ii in torch.randperm(len(x),generator=rng).split(64):
            opt.zero_grad(set_to_none=True);l=loss(arm,m,x[ii],dw[ii],y[ii]);need(torch.isfinite(l),'nonfinite loss');l.backward();opt.step();steps+=1
        if epoch in evaluate_epochs:
            m.eval()
            with torch.no_grad():vals[epoch]=float(((pred(arm,m,xv,dv).mean(1)-yv)**2).mean());need(np.isfinite(vals[epoch]),'finite inner')
    m.eval()
    with torch.no_grad():
        u=pred(arm,m,xv,dv).mean(1).numpy().astype(np.float64)*sc;need(np.isfinite(u).all(),'finite predictions')
        z=pred(arm,m,features(arm,sx.transform(Xv),np.zeros(len(wv))),torch.zeros(len(wv),dtype=torch.float32)).mean(1).numpy();need(np.array_equal(z,np.zeros_like(z)),'exact zero closure')
    return u,vals,dict(steps=steps,params=sum(p.numel()for p in m.parameters()),grad_error=err,zero_depth_exact=True)
def inner_ids(tr,p,lab):
    ids=tr.design_id.astype(str).to_numpy();w=tr.wac.to_numpy();idx=np.arange(len(tr))
    if lab in ('low','high'):
        order=np.lexsort((ids,w));v=order[:128] if lab=='low' else order[-128:]
    else:v=np.array(sorted(idx,key=lambda j:hashlib.sha256(f'ASK-WAC-TOTAL-INNER-v1:{p}:{lab}:{ids[j]}'.encode()).digest())[:128])
    a=np.ones(len(tr),bool);a[v]=False;need((a.sum(),len(v))==(512,128),'inner split');return a,~a
def fitnet(arm,X,w,R,Xh,wh,tr,p,lab,seed):
    a,v=inner_ids(tr,p,lab);start=time.monotonic();_,values,di=train(arm,X[a],w[a],R[a],X[v],w[v],R[v],seed,EPOCHS,max(EPOCHS),True)
    best=min(EPOCHS,key=lambda n:(values[n],n));out,_,df=train(arm,X,w,R,Xh,wh,None,seed,(),best,False);need(di['params']==df['params'],'param count mismatch')
    return out,dict(inner_val=values,selected_epochs=best,params=df['params'],inner_steps=di['steps'],outer_steps=df['steps'],gradient_error=di['grad_error'],fit_wall_s=time.monotonic()-start,zero_depth_exact=df['zero_depth_exact'])
def fitridge(X,w,R,Xh,wh):
    sx=StandardScaler().fit(X);x=sx.transform(X);xh=sx.transform(Xh);sc=R.std(axis=0);need((sc>0).all() and np.isfinite(sc).all(),'ridge scale');md=Ridge(alpha=.1,fit_intercept=False).fit(anchor_features(x,w),R/sc);u=md.predict(anchor_features(xh,wh))*sc;z=md.predict(anchor_features(xh,np.zeros(len(wh))));need(np.array_equal(z,np.zeros_like(z)),'ridge zero');return u
def main():
    need(importlib.metadata.version('tabm')=='0.0.3','wrong tabm');old=json.loads((P/'wac_offset_transfer'/'aggregate.json').read_text());controls=json.loads((P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json').read_text());ck=P/'task1_vt_offset'/'checkpoint_private';allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'};need(all(sha(v)==old[k]for k,v in source.items()),'archive source mismatch')
    paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values()];before={str(p):sha(p)for p in paths};reader=pd.read_csv;log=[]
    def guarded(path,*a,**kw):
        q=Path(path).resolve();need(q in set(allowed.values()),'unexpected CSV read');log.append(q);return reader(path,*a,**kw)
    pd.read_csv=guarded
    def split_read(path,g,m):
        d=pd.read_csv(path,usecols=['design_id',*GEO,'wac',*KEYS,'Ion','Ioff'],skiprows=(np.flatnonzero(~m)+1).tolist());ref=g.loc[m].reset_index(drop=True);need(d.design_id.equals(ref.design_id) and np.array_equal(d[GEO+['wac']].to_numpy(float),ref[GEO+['wac']].to_numpy(float)),'masked read geometry parity');return d
    try:
        nom,_,_=oc.load(ck);cells={};par=[];strongpar=[]
        for pi,p in enumerate('np'):
            path=allowed[p];g=pd.read_csv(path,usecols=['design_id',*GEO,'wac']);need(len(g)==800 and g.design_id.is_unique and not g[GEO+['wac']].duplicated().any() and g.wac.between(0,1).all(),'geometry contract');zb=prior.predict_nominal(nom,g[GEO],p);base=decode(zb,g.W.to_numpy());X=b.feature_raw(g[GEO]);w=g.wac.to_numpy();Tb=totals(base)
            for vi,lab in enumerate(prior.PANELS):
                h=mask(g,lab,p);t=~h;geo=g.loc[h];name=p+'_'+lab;need((t.sum(),h.sum())==(640,160) and set(g.design_id[t]).isdisjoint(g.design_id[h]),'outer split');need(set(map(tuple,g.loc[t,GEO].to_numpy())).isdisjoint(map(tuple,geo[GEO].to_numpy())),'geometry held overlap');tr=split_read(path,g,t);zt=encode({k:tr[k].to_numpy()for k in KEYS});truth_train=c.finalize({k:tr[k].to_numpy()for k in KEYS},tr.W.to_numpy());R=np.log(totals(truth_train)/Tb[t]);bh=select_cp(base,h);W=geo.W.to_numpy();zero,e0,s0=assemble(bh,W,np.zeros((len(geo),3)));need(all(np.array_equal(zero[k],bh[k]) for k in KEYS),'exact zero carrier CP');zr=prior.apply_wac(zb[t],zb[h],zt,X[t],X[h],w[t],w[h]);direct_pred,_=direct(tr,geo[GEO+['wac']]);cp={'restricted':decode(zr,W)};diag={};closure={}
                for arm in ARMS:
                    d,di=fitnet(arm,X[t],w[t],R,X[h],w[h],tr,p,lab,20261226+4*pi+vi);q,e,s=assemble(bh,W,d);cp[arm]=q;diag[arm]=di;closure[arm]=dict(total_max_relative=e,share_max_absolute=s)
                need(diag['geometry_poly9']['params']==diag['depth_poly9']['params'],'matched parameter mismatch');dr=fitridge(X[t],w[t],R,X[h],w[h]);q,e,s=assemble(bh,W,dr);cp['classical_total']=q;closure['classical_total']=dict(total_max_relative=e,share_max_absolute=s)
                te=split_read(path,g,h);truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy());m={}
                for arm,q in cp.items():
                    pr=c.extract(q);need(all(np.isfinite(pr[k]).all() and (pr[k]>0).all()for k in ('Ion','Ioff','Ieff')),'invalid current');m[arm]=metrics(q,te,truth)
                ref=old['cells'][name]['metrics']['restricted_offset'];delta=max(abs(m['restricted'][k]-ref[k])for k in ref);need(delta<=1e-13,'old restricted parity');par.append(delta);rd=score(te[['Ion','Ioff']].to_numpy(),direct_pred[-1]);st=controls['cells'][name]['endpoint']['direct_RBF'];dd=max(abs(rd[k]-st[k])for k in rd);need(dd<=1e-10,'direct RBF parity');strongpar.append(dd);m['direct_RBF']={'ion_mare':rd['Ion_MARE'],'ioff_log_mae':rd['Ioff_log_MAE']}
                gates={};diagnostic={}
                for arm in (*ARMS,'classical_total'):
                    gates[arm]={a+'_'+k:bool(m[arm][k]<=1.05*m[a][k]) for a,ks in [('restricted',(*END,*PROXY)),('direct_RBF',END)] for k in ks}
                for a in ('direct3','depth_poly9','classical_total'):
                    diagnostic[a]={k:bool(m['geometry_poly9'][k]<=1.05*m[a][k])for k in (*END,*PROXY)}
                cells[name]={'train':640,'held':160,'metrics':m,'diagnostics':diag,'closure':closure,'no_harm_gates':gates,'structured_vs_controls_noharm':diagnostic};print(name,json.dumps(cells[name],allow_nan=False),flush=True)
                q=Path(__file__).resolve().parent/'partial_safe.tmp';q.write_text(json.dumps(cells,indent=2,allow_nan=False));os.replace(q,q.with_suffix('.json'))
        need(len(log)==18 and set(log)==set(allowed.values()),'unexpected read count');need(before=={str(p):sha(p)for p in paths},'input mutation');groups={'depth4':[k for k in cells if k.endswith(('_low','_high'))],'hash4':[k for k in cells if k.endswith(('_random','_random_new'))],'all8':list(cells)};means={};group_gates={};structure_effect={}
        for gr,names in groups.items():
            m={a:{k:float(np.mean([cells[n]['metrics'][a][k]for n in names]))for k in cells[names[0]]['metrics'][a]}for a in (*ARMS,'classical_total','restricted','direct_RBF')};means[gr]=m
            group_gates[gr]={arm:{a+'_'+k:bool(m[arm][k]<=.95*m[a][k])for a in ('restricted','direct_RBF') for k in END}for arm in (*ARMS,'classical_total')}
            structure_effect[gr]={a:{k:float(m['geometry_poly9'][k]/m[a][k]-1.)for k in (*END,*PROXY)}for a in ('direct3','depth_poly9','classical_total')}
        cell_pass={a:sum(sum(cells[n]['no_harm_gates'][a].values())for n in cells)for a in (*ARMS,'classical_total')};final_gate={a:bool(cell_pass[a]==72 and all(group_gates['all8'][a].values()))for a in cell_pass}
        out={'scope':'Three physical log-total residuals, exact zero-anchor and preserved shares/nominal intrinsic; supplied WAC TRAIN only; actual observed endpoints vs noisy CP proxies, no independent circuit/official score/optimum.','tabm':importlib.metadata.version('tabm'),'torch':torch.__version__,'config':dict(k=K,width=WIDTH,inner_epochs=EPOCHS,n_blocks=2,dropout=0.,lr=.002,weight_decay=.0003,batch_size=64),'cells':cells,'means':means,'group_improvement_gates':group_gates,'gate_count':cell_pass,'gate_total':72,'research_gate':final_gate,'geometry_structure_relative_vs_controls':structure_effect,'parity_max':{'restricted':max(par),'direct_RBF':max(strongpar)},'adopted':False};print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
    finally:pd.read_csv=reader
if __name__=='__main__':main()
