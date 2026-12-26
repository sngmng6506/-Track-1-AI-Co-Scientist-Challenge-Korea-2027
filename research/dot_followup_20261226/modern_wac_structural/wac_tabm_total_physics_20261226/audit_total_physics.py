import os, sys, json, hashlib, time, importlib.metadata
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
P=Path('track1_private').resolve()
sys.path.insert(0,str(P/'wac_tabm_locked'))
import audit as A
from audit import np,pd,torch,tabm,prior,oc,b,c,KEYS,GEO,OTHER,END,PRIO,decode,encode,metrics,mask,direct,score,need,sha
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp
EPOCHS,BATCH,K,WIDTH,LAYERS=64,128,8,32,2
LR,WD=.002,.0003
LAM=(0.,.1,1.)
GROUPS=tuple([[KEYS.index(k) for k in g] for g in [('Rc','Rv','Rx'),('Cint',),('Cgc','Cfr','Cis')]])
def totals(z):return np.column_stack([logsumexp(z[:,g],axis=1) for g in GROUPS])
CORE=[KEYS.index(k) for k in ('Vt0','dibl','n','K')]
assert CORE == prior.FROZEN

def log_endpoint(rs,core,gate,derivative=True,iters=24):
    vt,di,n,drive=[core[:,i,None] for i in range(4)]
    cp={'Vt0':vt,'dibl':di,'n':n,'K':drive,'Rs':rs}
    I=c.ids(cp,gate,c.VDD,iters=iters)
    need(np.isfinite(I).all() and np.all(I>0),'positive exact endpoint')
    y=np.log10(I)
    if not derivative:return y
    gd=gate-I*rs;dd=c.VDD-2*I*rs
    need(np.all(dd>0),'drain root outside smooth branch')
    a=n*c.PHIT;u=(gd-vt+di*dd)/a
    q=a*np.logaddexp(0.,u);sig=np.exp(-np.logaddexp(0.,-u))
    vs=.06+.25*q;r=dd/vs
    shp=r/(1+r**1.8)**(1./1.8);dshp=(1+r**1.8)**(-1.-1./1.8)
    dq=drive*(shp-.25*q*dshp*dd/vs**2)
    s=dq*sig*(1+2*di)+2*drive*q*dshp/vs
    den=1+rs*s
    need(np.all(np.isfinite(den)) and np.all(den>0),'implicit derivative denominator')
    g=-s/(np.log(10.)*den)
    need(np.isfinite(g).all(),'implicit derivative finite')
    return y,g

class Endpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx,rs,core,gate):
        y,g=log_endpoint(rs.detach().numpy(),core.detach().numpy(),gate)
        ctx.save_for_backward(torch.from_numpy(g))
        return torch.from_numpy(y)
    @staticmethod
    def backward(ctx,grad):
        g,=ctx.saved_tensors
        return grad*g,None,None

def make_core(z):
    u=np.exp(z[:,CORE]);u[:,2]+=1
    return u

def check(z):
    z=z[:32]
    core=make_core(z)
    r=np.log(np.exp(z[:,[KEYS.index(k)for k in ('Rc','Rv','Rx')]]).sum(axis=1))[:,None]
    t=torch.tensor(r,requires_grad=True)
    cp={k:np.exp(z[:,i])[:,None] for i,k in enumerate(KEYS)};cp['n']+=1;cp['Rs']=t.exp().detach().numpy()
    directY=c.extract(cp);out={}
    for name,gate in [('Ion',c.VDD),('Ioff',0.)]:
        y=Endpoint.apply(t.exp(),torch.tensor(core),gate)
        parity=float(np.max(np.abs(y.detach().numpy()-np.log10(directY[name]))))
        need(parity<=5e-14,'exact endpoint parity')
        g=torch.autograd.grad(y.sum(),t)[0].numpy()
        h=.01
        fd=(log_endpoint(np.exp(r+h),core,gate,False,48)-log_endpoint(np.exp(r-h),core,gate,False,48))/(2*h)
        ae=np.abs(g-fd);den=np.maximum(np.abs(fd),np.abs(g))
        need(np.all((ae<=1e-6)|(ae<=.05*den)),'train-only implicit log-Rs FD mismatch')
        out[name]={'parity_max_abs_log10':parity,'fd_max_abs_decades_per_log_Rs':float(ae.max()),
                   'fd_max_relative_where_derivative_gt_1e-6':float(np.max(np.divide(ae,den,out=np.zeros_like(ae),where=den>1e-6))),
                   'checked_train_rows':len(r),'fd_log_step':h,'fd_check_root_iters':48,'forward_root_iters':24}
    return out

def fit(zbt,zbh,zt,Xt,Xh,wt,wh,tr,lam,seed):
    sx=StandardScaler().fit(Xt);x=sx.transform(Xt);xh=sx.transform(Xh)
    feat=lambda x,w:torch.tensor(np.column_stack([x,2*w-1]),dtype=torch.float32)
    xf,xv=feat(x,wt),feat(xh,wh);wf=torch.tensor(wt,dtype=torch.float32);wv=torch.tensor(wh,dtype=torch.float32)
    residual=totals(zt)-totals(zbt);sc=residual.std(axis=0)
    need(np.isfinite(sc).all() and np.all(sc>0),'train CP scales')
    y=torch.tensor(residual/sc,dtype=torch.float32)
    core=make_core(zbt);coreT=torch.tensor(core)
    zR=torch.tensor(totals(zbt)[:,0])
    scR=float(sc[0])
    obs=tr[['Ion','Ioff']].to_numpy();need(np.isfinite(obs).all() and np.all(obs>0),'observed endpoints positive')
    obs=np.log10(obs)
    nominal=c.extract(decode(zbt,tr.W.to_numpy()))
    nominal=np.log10(np.column_stack([nominal['Ion'],nominal['Ioff']]))
    scl=np.maximum(1e-5,np.sqrt(((nominal-obs)**2).mean(axis=0)))
    obsT,sclT=torch.tensor(obs),torch.tensor(scl)
    torch.manual_seed(seed)
    m=tabm.TabM.make(n_num_features=xf.shape[1],d_out=len(GROUPS),arch_type='tabm',k=K,n_blocks=LAYERS,d_block=WIDTH,dropout=0.)
    opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD)
    rng=torch.Generator().manual_seed(seed+100);start=time.monotonic();steps=0;m.train()
    def cp_pred(x,w):
        u=m(x)
        need(u.shape==(len(x),K,len(GROUPS)),'TabM shape')
        return u*w[:,None,None]
    def calc(ii,phys):
        u=cp_pred(xf[ii],wf[ii])
        lcp=torch.nn.functional.smooth_l1_loss(u,y[ii,None,:].expand_as(u),beta=.5)
        if not phys:return lcp,None
        rs=torch.exp(zR[ii,None]+u[:,:,0].double()*scR)
        pred=torch.stack([Endpoint.apply(rs,coreT[ii],g) for g in (c.VDD,0.)],dim=-1)
        lobs=(((pred-obsT[ii,None,:])/sclT)**2).mean()
        return lcp,lobs
    for _ in range(EPOCHS):
        for ii in torch.randperm(len(xf),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True);lcp,lobs=calc(ii,lam>0)
            loss=lcp if lam==0 else lcp+lam*lobs
            need(torch.isfinite(loss),'nonfinite training loss')
            loss.backward();opt.step();steps+=1
    m.eval()
    with torch.no_grad():
        lcp,lobs=calc(torch.arange(len(xf)),True)
        corr=cp_pred(xv,wv).mean(dim=1).numpy().astype(np.float64)*sc
        z0=cp_pred(feat(xh,np.zeros(len(xh))),torch.zeros(len(xh),dtype=torch.float32)).mean(1).numpy()
    need(np.array_equal(z0,np.zeros_like(z0)),'exact zero-depth correction')
    z=zbh.copy()
    for j,g in enumerate(GROUPS):z[:,g]+=corr[:,j,None]
    need(np.max(np.abs(totals(z)-(totals(zbh)+corr)))<=1e-14,'three-total log closure')
    for g in GROUPS:
        need(np.max(np.abs((z[:,g]-logsumexp(z[:,g],axis=1)[:,None])-(zbh[:,g]-logsumexp(zbh[:,g],axis=1)[:,None])))<=1e-14,'nominal share log closure')
    need(np.array_equal(z[:,CORE],zbh[:,CORE]) and np.isfinite(z).all(),'frozen core/finite prediction')
    return z,dict(cp_SmoothL1_beta_half=float(lcp),total_log_closure_le_1e_14=True,nominal_share_log_closure_le_1e_14=True,endpoint_scaled_MSE=float(lobs),endpoint_train_scales_decades=list(map(float,scl)),steps=steps,
                  parameters=sum(q.numel() for q in m.parameters()),wall_s=time.monotonic()-start,zero_depth_exact=True,core_frozen_exact=True)

def measure(z,te):
    cp=decode(z,te.W.to_numpy())
    pr=c.extract(cp)
    need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2.)) and all(np.isfinite(pr[k]).all() and np.all(pr[k]>0)for k in ('Ion','Ioff','Ieff')),'invalid CP-current')
    truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy())
    ans=metrics(cp,te,truth)
    need(all(np.isfinite(v) and v>=0 for v in ans.values()),'invalid scores')
    return ans

def main():
    need(importlib.metadata.version('tabm')=='0.0.3','official TabM 0.0.3')
    old=json.loads((P/'wac_offset_transfer'/'aggregate.json').read_text())
    controls=json.loads((P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json').read_text())
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior source parity')
    ck=P/'task1_vt_offset'/'checkpoint_private'
    allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values(),Path(c.__file__),Path(__file__).resolve(),Path(__file__).resolve().parent/'LOCK.md']
    before={str(p):sha(p) for p in paths}
    reader=pd.read_csv;read_log=[]
    def guarded(path,*a,**kw):
        f=Path(path).resolve();need(f in set(allowed.values()),'unexpected CSV read')
        read_log.append(f);return reader(path,*a,**kw)
    pd.read_csv=guarded
    cells={}
    try:
        nominal,_,_=oc.load(ck)
        for pi,p in enumerate('np'):
            d=pd.read_csv(allowed[p])
            need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any() and d.wac.between(0,1).all(),'WAC input contract')
            geom=d[GEO].copy();zb=prior.predict_nominal(nominal,geom,p);X=b.feature_raw(geom);depth=d.wac.to_numpy()
            for vi,view in enumerate(prior.PANELS):
                h=mask(d,view,p);t=~h;tr=d.loc[t];te=d.loc[h];name=p+'_'+view
                need((t.sum(),h.sum())==(640,160) and set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy())),'outer split contract')
                train_ix=np.flatnonzero(t)
                def inner_key(j):
                    key=hashlib.sha256(f'ASK-WAC-TABM-NESTED-v1:{p}:{view}:{d.design_id.iloc[j]}'.encode()).digest()
                    if view=='low':return (float(depth[j]),key)
                    if view=='high':return (-float(depth[j]),key)
                    return (key,)
                order=sorted(train_ix,key=inner_key)
                v=np.zeros(len(d),bool);v[order[:128]]=True;u=t&~v
                need(u.sum()==512 and v.sum()==128 and not np.any(v&h),'inner split')
                trI=d.loc[u];va=d.loc[v]
                zI=encode({k:trI[k].to_numpy() for k in KEYS})
                zT=encode({k:tr[k].to_numpy() for k in KEYS})
                grad=check(zb[u])
                zi=prior.apply_wac(zb[u],zb[v],zI,X[u],X[v],depth[u],depth[v])
                mrI=measure(zi,va)
                seed=2026122611450+1000*pi+100*vi
                inner={}
                rank=[]
                for lam in LAM:
                    z,diag=fit(zb[u],zb[v],zI,X[u],X[v],depth[u],depth[v],trI,lam,seed)
                    m=measure(z,va)
                    ratios={k:m[k]/max(mrI[k],1e-12) for k in (*END,*PRIO)}
                    composite=float(.4*ratios[END[0]]+.4*ratios[END[1]]+.2*np.mean([ratios[k] for k in PRIO])+.5*np.mean([max(ratios[k]-1.05,0.) for k in PRIO]))
                    need(np.isfinite(composite),'inner composite finite')
                    rank.append((composite,lam))
                    inner[str(lam)]={'metrics':m,'diagnostics':diag,'inner_extended_score':composite}
                selected=min(rank)[1]
                zr=prior.apply_wac(zb[t],zb[h],zT,X[t],X[h],depth[t],depth[h])
                mr=measure(zr,te);delta=max(abs(mr[k]-old['cells'][name]['metrics']['restricted_offset'][k]) for k in mr)
                need(delta<=1e-13,'restricted comparator parity')
                dP,_=direct(tr,te[GEO+['wac']]);rd=score(te[['Ion','Ioff']].to_numpy(),dP[-1])
                dr=max(abs(rd[k]-controls['cells'][name]['endpoint']['direct_RBF'][k]) for k in rd)
                need(dr<=1e-10,'direct RBF comparator parity')
                md={'ion_mare':rd['Ion_MARE'],'ioff_log_mae':rd['Ioff_log_MAE']}
                z0,diag0=fit(zb[t],zb[h],zT,X[t],X[h],depth[t],depth[h],tr,0.,seed+2000)
                if selected==0:zs,diags=z0,diag0
                else:zs,diags=fit(zb[t],zb[h],zT,X[t],X[h],depth[t],depth[h],tr,selected,seed+2000)
                m0,ms=measure(z0,te),measure(zs,te)
                gates=lambda m:dict({f'vs_restricted_{k}':bool(m[k]<=1.05*mr[k]) for k in (*END,*PRIO)},**{f'vs_direct_RBF_{k}':bool(m[k]<=1.05*md[k])for k in END})
                cells[name]={'train':640,'held':160,'inner_train':512,'inner_held':128,'gradient_train_only':grad,'inner_restricted':mrI,'inner':inner,'selected_lambda':selected,
                             'restricted':mr,'direct_RBF':md,'CP_only':m0,'selected':ms,'diagnostic_control':diag0,'diagnostic_selected':diags,
                             'parity':{'restricted':delta,'direct_RBF':dr},'gates_CP_only':gates(m0),'gates_selected':gates(ms)}
                print('CELL',name,json.dumps(cells[name],allow_nan=False),flush=True)
                tmp=Path(__file__).resolve().parent/'partial_safe.tmp';tmp.write_text(json.dumps(cells,indent=2,allow_nan=False));os.replace(tmp,tmp.with_suffix('.json'))
        need(set(read_log)==set(allowed.values()) and len(read_log)==2,'unexpected access')
        need(before=={str(p):sha(p) for p in paths},'source/input mutation')
    finally:pd.read_csv=reader
    gs={'all8':list(cells),'depth4':[k for k in cells if k.endswith(('_low','_high'))],'hash4':[k for k in cells if k.endswith(('_random','_random_new'))]}
    means={};gates={}
    for group,ns in gs.items():
        means[group]={arm:{k:float(np.mean([cells[n][arm][k] for n in ns])) for k in cells[ns[0]][arm]} for arm in ('restricted','direct_RBF','CP_only','selected')}
        gates[group]={arm:{f'{base}_{k}':bool(means[group][arm][k]<=.95*means[group][base][k])for base in ('restricted','direct_RBF')for k in END} for arm in ('CP_only','selected')}
    gate_count={a:sum(sum(v['gates_'+a].values())for v in cells.values()) for a in ('CP_only','selected')}
    ag={'scope':'Nested exploratory WAC TRAIN-only three-total TabM Huber residual + observed endpoint loss interaction; historical outer views reused, no independent circuit truth, optimum, or official score.',
        'config':dict(epoch=EPOCHS,batch=BATCH,k=K,width=WIDTH,n_blocks=LAYERS,lr=LR,weight_decay=WD,dropout=0.,lambdas=LAM,seed_start=2026122611450,seed_outer_offset=2000,cp_loss="SmoothL1(beta=.5)",targets=["Rs","Cint","Cside"],inner_depth_aligned=True),
        'tabm_version':importlib.metadata.version('tabm'),'torch':torch.__version__,'cells':cells,'groups':means,'pooled_gates':gates,
        'cell_no_harm_count':gate_count,'cell_no_harm_total':72,
        'research_gate':bool(gate_count['selected']==72 and all(gates['all8']['selected'].values())),'adopted':False}
    print('AGGREGATE',json.dumps(ag,allow_nan=False),flush=True)
if __name__=='__main__':main()
