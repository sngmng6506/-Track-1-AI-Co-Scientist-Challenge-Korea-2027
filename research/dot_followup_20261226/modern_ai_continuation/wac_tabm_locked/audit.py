import os,sys,json,hashlib,copy,time,importlib.metadata
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
import torch,tabm
from sklearn.preprocessing import StandardScaler
P=Path('track1_private').resolve()
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery'),str(P/'wac_depth_hold')]
import wac_offset_transfer as prior
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask
from wac_depth import direct,score
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
EPOCHS,BATCH,K,WIDTH,LAYERS=64,64,8,32,2
LR,WDECAY=.002,.0003
OTHER=[i for i in range(len(KEYS)) if i not in prior.FROZEN]
END=('ion_mare','ioff_log_mae')
PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
def need(x,m):
    if not bool(x):raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def forward(m,x,w):
    u=m(x)
    need(u.shape==(len(x),K,len(OTHER)),'official TabM output shape')
    return u*w[:,None,None]
def loss(m,x,w,t):return ((forward(m,x,w)-t[:,None,:])**2).mean()
def gradient_check(m,x,w,t):
    mc=copy.deepcopy(m).double();x=x[:4].double();w=w[:4].double();t=t[:4].double()
    mc.eval();l=loss(mc,x,w,t);l.backward();errors=[]
    for p in mc.parameters():
        need(p.grad is not None and torch.isfinite(p.grad).all(),'missing/nonfinite gradients')
        i=int(p.grad.abs().argmax().item());true=float(p.grad.reshape(-1)[i]);h=1e-6
        with torch.no_grad():
            q=p.view(-1);a=float(q[i]);q[i]=a+h
            plus=float(loss(mc,x,w,t));q[i]=a-h
            minus=float(loss(mc,x,w,t));q[i]=a
        num=(plus-minus)/(2*h);errors.append(abs(true-num)/(1+abs(true)+abs(num)))
    need(max(errors)<1e-5,'train gradient check');return max(errors)
def fit(zbt,zbh,zt,Xt,Xh,wt,wh,seed):
    sx=StandardScaler().fit(Xt);x=sx.transform(Xt);xh=sx.transform(Xh)
    feat=lambda x,w:torch.tensor(np.column_stack([x,2*w-1]),dtype=torch.float32)
    xtr,xte=feat(x,wt),feat(xh,wh)
    dwtr=torch.tensor(wt,dtype=torch.float32);dwte=torch.tensor(wh,dtype=torch.float32)
    residual=(zt-zbt)[:,OTHER];sc=residual.std(axis=0)
    need(np.all(np.isfinite(sc)) and np.all(sc>0),'residual scales');y=torch.tensor(residual/sc,dtype=torch.float32)
    torch.manual_seed(seed)
    m=tabm.TabM.make(n_num_features=xtr.shape[1],d_out=len(OTHER),arch_type='tabm',k=K,n_blocks=LAYERS,d_block=WIDTH,dropout=0.)
    grad_err=gradient_check(m,xtr,dwtr,y);opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WDECAY)
    rng=torch.Generator().manual_seed(seed+100);begin=time.monotonic();steps=0;m.train()
    for epoch in range(EPOCHS):
        for ii in torch.randperm(len(xtr),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True);l=loss(m,xtr[ii],dwtr[ii],y[ii]);need(torch.isfinite(l),'nonfinite training loss');l.backward();opt.step();steps+=1
    m.eval()
    with torch.no_grad():
        tr_loss=float(loss(m,xtr,dwtr,y));corrections=forward(m,xte,dwte).mean(dim=1).cpu().numpy().astype(np.float64)*sc
        zero=forward(m,feat(xh,np.zeros(len(xh))),torch.zeros(len(xh),dtype=torch.float32)).mean(dim=1).numpy();need(np.array_equal(zero,np.zeros_like(zero)),'exact zero-depth closure')
    z=zbh.copy();z[:,OTHER]+=corrections;need(np.array_equal(z[:,prior.FROZEN],zbh[:,prior.FROZEN]),'frozen intrinsic identity')
    need(np.isfinite(z).all() and np.all((np.exp(z[:,0])>1e-9)&(np.exp(z[:,0])<2.)),'invalid encoded CP')
    return z,dict(train_member_mse=tr_loss,train_steps=steps,parameters=sum(p.numel() for p in m.parameters()),gradient_rel_abs_error=grad_err,train_wall_s=time.monotonic()-begin,zero_depth_exact=True,intrinsic_exact=True)
def main():
    need(importlib.metadata.version('tabm')=='0.0.3','wrong official tabm release')
    old=json.loads((P/'wac_offset_transfer'/'aggregate.json').read_text());controls=json.loads((P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json').read_text())
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior sources differ');ck=P/'task1_vt_offset'/'checkpoint_private'
    allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'};paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values()]
    before={str(p):sha(p) for p in paths};reader=pd.read_csv;read_log=[]
    def guarded(path,*a,**kw):
        resolved=Path(path).resolve();need(resolved in set(allowed.values()),'unexpected CSV data access');read_log.append(resolved);return reader(path,*a,**kw)
    pd.read_csv=guarded
    try:
        nom,_,_=oc.load(ck);cells={};parity=[];strong_parity=[]
        for pi,p in enumerate('np'):
            d=pd.read_csv(allowed[p]);need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any(),'WAC contract');need(d.wac.between(0,1).all(),'depth contract')
            geom=d[GEO].copy();zb=prior.predict_nominal(nom,geom,p);X=b.feature_raw(geom);depth=d.wac.to_numpy()
            for vi,lab in enumerate(prior.PANELS):
                h=mask(d,lab,p);t=~h;tr=d.loc[t];te=d.loc[h];name=p+'_'+lab
                need((t.sum(),h.sum())==(640,160),'split size');need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy())),'split leak')
                zt=encode({k:tr[k].to_numpy() for k in KEYS});zr=prior.apply_wac(zb[t],zb[h],zt,X[t],X[h],depth[t],depth[h]);direct_pred,_=direct(tr,te[GEO+['wac']]);z,diag=fit(zb[t],zb[h],zt,X[t],X[h],depth[t],depth[h],20261226+4*pi+vi)
                truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy());cp=decode(z,te.W.to_numpy());pr=c.extract(cp);need(all(np.isfinite(pr[k]).all() and (pr[k]>0).all() for k in ('Ion','Ioff','Ieff')),'invalid CP-current')
                mr=metrics(decode(zr,te.W.to_numpy()),te,truth);mv=metrics(cp,te,truth);ref=old['cells'][name]['metrics']['restricted_offset'];delta=max(abs(mr[k]-ref[k])for k in mr);need(delta<=1e-13,'restricted parity');parity.append(delta)
                rd=score(te[['Ion','Ioff']].to_numpy(),direct_pred[-1]);st=controls['cells'][name]['endpoint']['direct_RBF'];delta=max(abs(rd[k]-st[k])for k in rd);need(delta<=1e-10,'direct RBF parity');strong_parity.append(delta)
                md={'ion_mare':rd['Ion_MARE'],'ioff_log_mae':rd['Ioff_log_MAE']};need(all(np.isfinite(x) and x>=0 for a in (mv,mr,md) for x in a.values()),'invalid scores')
                gates={'vs_restricted_'+k:bool(mv[k]<=1.05*mr[k]) for k in (*END,*PRIO)};gates.update({'vs_direct_RBF_'+k:bool(mv[k]<=1.05*md[k])for k in END})
                cells[name]={'train':int(t.sum()),'held':int(h.sum()),'restricted':mr,'direct_RBF':md,'TabM':mv,'diagnostics':diag,'no_harm_gates':gates};print(name,json.dumps(cells[name],allow_nan=False),flush=True)
        need(set(read_log)==set(allowed.values()) and len(read_log)==2,'unexpected input reads');need(before=={str(p):sha(p) for p in paths},'input mutation')
        groups={'depth4':[k for k in cells if k.endswith(('_low','_high'))],'hash4':[k for k in cells if k.endswith(('_random','_random_new'))],'all8':list(cells)};means={};group_gates={}
        for gr,names in groups.items():
            m={a:{k:float(np.mean([cells[n][a][k] for n in names])) for k in cells[names[0]][a]} for a in ('restricted','direct_RBF','TabM')};means[gr]=m;group_gates[gr]={a+'_'+k:bool(m['TabM'][k]<=.95*m[a][k])for a in ('restricted','direct_RBF') for k in END}
        cell_pass=sum(sum(v['no_harm_gates'].values())for v in cells.values());overall=all(group_gates['all8'].values()) and cell_pass==8*9
        out={'scope':'Official TabM 0.0.3, frozen WAC residual diagnostic, reused supplied WAC TRAIN only; no independent circuit labels, optimum or official score.','version':importlib.metadata.version('tabm'),'torch':torch.__version__,'config':dict(k=K,width=WIDTH,layers=LAYERS,epochs=EPOCHS,batch=BATCH,lr=LR,weight_decay=WDECAY,dropout=0.,seed_start=20261226),'gates_all8':group_gates['all8'],'diagnostic_group_gates':group_gates,'groups':means,'cells':cells,'parity_max':{'restricted':max(parity),'direct_RBF':max(strong_parity)},'cell_no_harm_pass':cell_pass,'cell_no_harm_total':8*9,'research_gate':overall,'adopted':False};print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
    finally:pd.read_csv=reader
if __name__=='__main__':main()
