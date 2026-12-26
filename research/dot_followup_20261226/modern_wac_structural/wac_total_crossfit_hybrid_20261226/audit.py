"""Prelocked 3-total anchored classical + cross-fitted residual TabM on WAC TRAIN."""
import os,sys,json,hashlib,time,importlib.metadata,importlib.util,collections
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
import torch,tabm
from sklearn.preprocessing import StandardScaler
P=Path('track1_private').resolve();HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery'),str(P/'wac_depth_hold')]
import wac_offset_transfer as prior
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask
from wac_depth import direct,score
CFILE=P/'wac_matched_total_classical_20261226'/'audit.py'
spec=importlib.util.spec_from_file_location('matched_total_classical',CFILE)
classic=importlib.util.module_from_spec(spec);spec.loader.exec_module(classic)
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
BATCH,K,WID,BLOCKS=128,8,32,2
LR,WD=.002,.0003
BASES=((.1,None),(.1,.01));EPOCHS=(0,64,128)
GROUPS=tuple([KEYS.index(k) for k in x] for x in [('Rc','Rv','Rx'),('Cint',),('Cgc','Cfr','Cis')])
END=('ion_mare','ioff_log_mae');PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
def need(x,m):
    if not bool(x):raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,out):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def totals(z):return np.column_stack([logsumexp(z[:,g],axis=1) for g in GROUPS])
def combine(z0,corr):
    need(corr.shape==(len(z0),len(GROUPS)),'correction shape')
    z=z0.copy()
    for i,g in enumerate(GROUPS):z[:,g]+=corr[:,i,None]
    dt=float(np.max(np.abs(totals(z)-(totals(z0)+corr))))
    ds=max(float(np.max(np.abs((z[:,g]-logsumexp(z[:,g],axis=1)[:,None])-(z0[:,g]-logsumexp(z0[:,g],axis=1)[:,None])))) for g in GROUPS)
    need(dt<=1e-14 and ds<=1e-14 and np.array_equal(z[:,prior.FROZEN],z0[:,prior.FROZEN]) and np.isfinite(z).all(),'total/share/core closure')
    return z,{'total_log_closure_abs':dt,'share_log_closure_abs':ds,'intrinsic_exact':True}
def truth(df):
    return c.finalize({k:df[k].to_numpy() for k in KEYS},df.W.to_numpy())
def measure(z,df,t):
    cp=decode(z,df.W.to_numpy());q=c.extract(cp)
    need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2.)) and all(np.isfinite(q[k]).all() and (q[k]>0).all() for k in ('Ion','Ioff','Ieff')),'invalid current/CP')
    m=metrics(cp,df,t);need(all(np.isfinite(v) and v>=0 for v in m.values()),'invalid scores')
    return m
def selscore(m,ref):
    r={k:m[k]/max(ref[k],1e-12) for k in END+PRIO}
    return float(.4*r[END[0]]+.4*r[END[1]]+.2*np.mean([r[k] for k in PRIO])+.5*np.mean([max(r[k]-1.05,0.) for k in PRIO]))
def basefit(bt,bh,zt,Xt,Xh,wt,wh,base):
    ctx=classic.prepare(bt,bh,zt,Xt,Xh,wt,wh)
    return classic.fit(ctx,BASES[base])
def oof_classical(bt,zt,Xt,wt,ids,p,lab,phase,base):
    n=len(bt);need(n in (512,640) and len(set(ids))==n,'crossfit input rows')
    order=sorted(range(n),key=lambda i:hashlib.sha256(f'ASK-WAC-TOTAL-STACK-v1:{p}:{lab}:{phase}:{ids[i]}'.encode()).digest())
    fold=np.empty(n,int);fold[order]=np.arange(n)%4
    seen=np.zeros(n,int);pred=np.empty((n,len(GROUPS)));fd=[]
    start=time.monotonic()
    for fi in range(4):
        h=fold==fi;t=~h
        need((h.sum(),t.sum())==(n//4,3*n//4),'crossfit counts')
        need(set(ids[h]).isdisjoint(ids[t]),'crossfit id leak')
        z,d=basefit(bt[t],bt[h],zt[t],Xt[t],Xt[h],wt[t],wt[h],base)
        pred[h]=totals(z)-totals(bt[h]);seen[h]+=1
        fd.append({'train':int(t.sum()),'validation':int(h.sum()),'zero_depth_exact':d['zero_depth_exact'],'total_log_closure_abs':d['total_log_closure_abs'],'share_log_closure_abs':d['share_log_closure_abs'],'intrinsic_exact':d['intrinsic_exact']})
    need(np.array_equal(seen,np.ones(n,int)) and np.isfinite(pred).all(),'OOF coverage')
    residual=totals(zt)-totals(bt)-pred
    need(np.isfinite(residual).all(),'OOF residual finite')
    return residual,{'covered':int(seen.sum()),'min_coverage':int(seen.min()),'max_coverage':int(seen.max()),'folds':fd,'wall_s':time.monotonic()-start,
        'mean_oof_log_total_abs_error':float(np.mean(np.abs(residual)))}
def stack_fit(bt,bh,zt,Xt,Xh,wt,wh,ids,p,lab,phase,base,seed,miles,callback):
    # Classical OOF target uses exactly one fit excluding each training row.
    residual,xf=oof_classical(bt,zt,Xt,wt,ids,p,lab,phase,base)
    classical,cd=basefit(bt,bh,zt,Xt,Xh,wt,wh,base)
    basecorr=totals(classical)-totals(bh)
    start=time.monotonic();closure=[]
    def deliver(ep,add):
        # Apply total correction once to frozen nominal, preserving shares.
        z,d=combine(bh,basecorr+add);closure.append(d)
        callback(ep,z)
    if 0 in miles:deliver(0,np.zeros((len(bh),len(GROUPS))))
    if max(miles)==0:
        return classical,{'crossfit':xf,'classical':cd,'neural_steps':0,'neural_parameters':0,'zero_depth_exact':True,'prediction_closure':closure,'neural_wall_s':time.monotonic()-start}
    sx=StandardScaler().fit(Xt);x=sx.transform(Xt);xh=sx.transform(Xh)
    feat=lambda a,w:torch.tensor(np.column_stack([a,2*w-1]),dtype=torch.float32)
    xt,xv=feat(x,wt),feat(xh,wh)
    dwtr=torch.tensor(wt,dtype=torch.float32);dwte=torch.tensor(wh,dtype=torch.float32)
    sc=residual.std(axis=0);need(np.all(np.isfinite(sc)) and np.all(sc>0),'OOF residual scales')
    y=torch.tensor(residual/sc,dtype=torch.float32)
    torch.manual_seed(seed)
    m=tabm.TabM.make(n_num_features=xt.shape[1],d_out=3,arch_type='tabm',k=K,n_blocks=BLOCKS,d_block=WID,dropout=0.)
    opt=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD);rng=torch.Generator().manual_seed(seed+100)
    fwd=lambda x,w:m(x)*w[:,None,None]
    for ep in range(1,max(miles)+1):
        m.train()
        for ii in torch.randperm(len(xt),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            u=fwd(xt[ii],dwtr[ii]);need(u.shape==(len(ii),K,3),'TabM shape')
            l=torch.nn.functional.smooth_l1_loss(u,y[ii,None,:].expand_as(u),beta=.5)
            need(torch.isfinite(l),'nonfinite loss');l.backward();opt.step()
        if ep not in miles:continue
        m.eval()
        with torch.no_grad():
            correction=fwd(xv,dwte).mean(dim=1).numpy().astype(np.float64)*sc
            zero=fwd(feat(xh,np.zeros(len(xh))),torch.zeros(len(xh),dtype=torch.float32)).mean(dim=1).numpy()
        need(np.array_equal(zero,np.zeros_like(zero)) and cd['zero_depth_exact'],'combined zero depth closure')
        deliver(ep,correction)
    return classical,{'crossfit':xf,'classical':cd,'neural_steps':max(miles)*((len(xt)+BATCH-1)//BATCH),
        'neural_parameters':sum(q.numel() for q in m.parameters()),'zero_depth_exact':True,'prediction_closure':closure,'neural_wall_s':time.monotonic()-start}
def run_cell(d,zb,X,depth,p,pi,lab,vi,old,controls,matchold):
    h=mask(d,lab,p);t=~h;tr=d.loc[t];te=d.loc[h];name=p+'_'+lab
    need((t.sum(),h.sum())==(640,160),'outer rows')
    need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy())),'outer leak')
    zt=encode({k:tr[k].to_numpy() for k in KEYS});bt=zb[t];xt=X[t];wt=depth[t];ids=tr.design_id.to_numpy()
    def rank(i):
        h=hashlib.sha256(f'ASK-WAC-TABM-NESTED-v1:{p}:{lab}:{ids[i]}'.encode()).digest()
        if lab=='low':return float(wt[i]),h
        if lab=='high':return -float(wt[i]),h
        return (h,)
    order=sorted(range(len(tr)),key=rank);v=np.zeros(len(tr),bool);v[order[:128]]=True;a=~v
    need((a.sum(),v.sum())==(512,128) and set(ids[a]).isdisjoint(ids[v]),'inner split leak')
    if lab=='low':need(wt[v].max()<=wt[a].min(),'low inner tail')
    if lab=='high':need(wt[v].min()>=wt[a].max(),'high inner tail')
    xv=tr.loc[v];ti=truth(xv)
    mrI=measure(prior.apply_wac(bt[a],bt[v],zt[a],xt[a],xt[v],wt[a],wt[v]),xv,ti)
    search=[];seed=2026122613020+1000*pi+100*vi
    for base in range(2):
        ev=[]
        def record(ep,z):
            m=measure(z,xv,ti);s=selscore(m,mrI);need(np.isfinite(s),'invalid selection score')
            ev.append({'epoch':ep,'score':s,'metrics':m})
        zbase,diag=stack_fit(bt[a],bt[v],zt[a],xt[a],xt[v],wt[a],wt[v],ids[a],p,lab,'inner',base,seed,EPOCHS,record)
        for e in ev:e['base']=base
        search.append({'base':base,'epochs':ev,'diag':diag})
    win=min([e for g in search for e in g['epochs']],key=lambda e:(e['score'],e['epoch'],e['base']))
    base,ep=win['base'],win['epoch']
    print(name,'SELECT',base,ep,win['score'],flush=True)
    # Outer held labels become visible only after the inner choice/refit.
    final={}
    def store(ep,z):final['z']=z
    zbase,diag=stack_fit(bt,zb[h],zt,xt,X[h],wt,depth[h],ids,p,lab,'outer',base,seed+2000,(ep,),store)
    z=final['z'];th=truth(te);mv=measure(z,te,th);mb=measure(zbase,te,th)
    if ep==0:need(max(abs(mv[k]-mb[k]) for k in mv)<=1e-13,'epoch0 comparator parity')
    zfix,dfix=basefit(bt,zb[h],zt,xt,X[h],wt,depth[h],0)
    mf=measure(zfix,te,th);ref=matchold['cells'][name]['fixed_ridge'];fp=max(abs(mf[k]-ref[k]) for k in mf);need(fp<=1e-13,'fixed total Ridge parity')
    zr=prior.apply_wac(bt,zb[h],zt,xt,X[h],wt,depth[h]);mr=measure(zr,te,th)
    ref=old['cells'][name]['metrics']['restricted_offset'];rp=max(abs(mr[k]-ref[k]) for k in mr);need(rp<=1e-13,'restricted parity')
    dd,_=direct(tr,te[GEO+['wac']]);rd=score(te[['Ion','Ioff']].to_numpy(),dd[-1]);rr=controls['cells'][name]['endpoint']['direct_RBF']
    dp=max(abs(rd[k]-rr[k]) for k in rd);need(dp<=1e-10,'direct RBF parity')
    md={'ion_mare':rd['Ion_MARE'],'ioff_log_mae':rd['Ioff_log_MAE']};need(all(np.isfinite(q) and q>=0 for q in md.values()),'invalid direct score')
    gates={**{'vs_restricted_'+k:bool(mv[k]<=1.05*mr[k]) for k in END+PRIO},**{'vs_direct_RBF_'+k:bool(mv[k]<=1.05*md[k]) for k in END}}
    bg={k:bool(mv[k]<=1.05*mb[k]) for k in END+PRIO}
    return {'train':640,'held':160,'inner_fit':512,'inner_val':128,'inner_validation':'depth_tail' if lab in ('low','high') else 'hash',
      'inner_restricted':mrI,'inner_search':search,'selected_base':base,'selected_epoch':ep,'restricted':mr,'direct_RBF':md,
      'fixed_3total_ridge':mf,'chosen_classical':mb,'hybrid':mv,'diagnostics':diag,'fixed_classical_diagnostics':dfix,
      'parity':{'restricted':rp,'direct_RBF':dp,'fixed_3total_ridge':fp},'no_harm_gates':gates,'vs_chosen_classical_no_harm':bg}
def summarize(cells):
    need(len(cells)==8,'incomplete')
    groups={'all8':list(cells),'depth4':[k for k in cells if k.endswith(('_low','_high'))],'hash4':[k for k in cells if k.endswith(('_random','_random_new'))]}
    means={};gg={};inner={}
    for gr,names in groups.items():
        m={a:{k:float(np.mean([cells[n][a][k] for n in names])) for k in cells[names[0]][a]} for a in ('restricted','direct_RBF','fixed_3total_ridge','chosen_classical','hybrid')}
        means[gr]=m;gg[gr]={a+'_'+k:bool(m['hybrid'][k]<=.95*m[a][k]) for a in ('restricted','direct_RBF','chosen_classical','fixed_3total_ridge') for k in END}
        inner[gr]={f'base{base}_epoch{ep}':float(np.mean([cells[n]['inner_search'][base]['epochs'][ei]['score'] for n in names])) for base in range(2) for ei,ep in enumerate(EPOCHS)}
    picks=collections.Counter(f"base{v['selected_base']}_epoch{v['selected_epoch']}" for v in cells.values())
    gcore={k:v for k,v in gg['all8'].items() if k.startswith(('restricted_','direct_RBF_'))}
    n=sum(sum(v['no_harm_gates'].values()) for v in cells.values())
    nb=sum(sum(v['vs_chosen_classical_no_harm'].values()) for v in cells.values())
    out={'scope':'Official TabM 0.0.3 actual supplied WAC TRAIN CP residual, crossfit 4 folds only train partition, prior reused outer held views, no independent circuit score or design choice.',
         'version':importlib.metadata.version('tabm'),'torch':torch.__version__,'bases':BASES,'epochs':EPOCHS,'config':{'k':K,'width':WID,'blocks':BLOCKS,'dropout':0.,'lr':LR,'wd':WD,'loss':'huber','beta':.5,'batch':BATCH},
         'groups':means,'inner_scores':inner,'selected_counts':dict(picks),'gates_all8':gcore,'diagnostic_group_gates':gg,
         'cell_no_harm_pass':n,'cell_no_harm_total':72,'vs_chosen_classical_no_harm_pass':nb,'vs_chosen_classical_no_harm_total':56,
         'research_gate':bool(all(gcore.values()) and n==72),'cells':cells,'adopted':False}
    atomic(HERE/'aggregate.json',out);print('COMPLETE',json.dumps({k:v for k,v in out.items() if k!='cells'},allow_nan=False),flush=True)
def main():
    need(importlib.metadata.version('tabm')=='0.0.3','wrong release')
    oldp=P/'wac_offset_transfer'/'aggregate.json';controlp=P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json';matchp=CFILE.parent/'aggregate.json'
    old=json.loads(oldp.read_text());controls=json.loads(controlp.read_text());matchold=json.loads(matchp.read_text())
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior source mismatch')
    ck=P/'task1_vt_offset'/'checkpoint_private';allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values(),oldp,controlp,matchp,CFILE,HERE/'LOCK.md',Path(__file__).resolve()]
    before={str(q):sha(q) for q in paths};dest=HERE/'partial_private.json'
    if dest.exists():
        part=json.loads(dest.read_text());need(part['private_bindings']==before,'resume bindings');cells=part['cells']
    else:cells={}
    reader=pd.read_csv;reads=[]
    def guard(path,*a,**kw):
        res=Path(path).resolve();need(res in set(allowed.values()),'unexpected CSV read');reads.append(res);return reader(path,*a,**kw)
    pd.read_csv=guard
    try:
        nom,_,_=oc.load(ck)
        for pi,p in enumerate('np'):
            d=pd.read_csv(allowed[p]);need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any(),'WAC contract');need(d.wac.between(0,1).all(),'depth contract')
            geom=d[GEO].copy();zb=prior.predict_nominal(nom,geom,p);X=b.feature_raw(geom);depth=d.wac.to_numpy()
            for vi,lab in enumerate(prior.PANELS):
                name=p+'_'+lab
                if name in cells:continue
                q=run_cell(d,zb,X,depth,p,pi,lab,vi,old,controls,matchold);cells[name]=q
                need(before=={str(q):sha(q) for q in paths},'input/source mutation')
                atomic(dest,{'complete':len(cells)==8,'private_bindings':before,'cells':cells})
                print(name,'CHECKPOINT',len(cells),q['selected_base'],q['selected_epoch'],q['hybrid']['ion_mare'],q['hybrid']['ioff_log_mae'],sum(q['no_harm_gates'].values()),flush=True)
        need(set(reads)==set(allowed.values()) and len(reads)==2,'unexpected reads')
        need(before=={str(q):sha(q) for q in paths},'input/source mutation')
        summarize(cells)
    finally:pd.read_csv=reader
if __name__=='__main__':main()
