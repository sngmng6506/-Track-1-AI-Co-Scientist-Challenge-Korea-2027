"""Prelocked matched aggregate-only TabM depth-symmetric sample weighting on WAC TRAIN."""
import os,sys,json,hashlib,time,importlib.metadata,collections
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata
import torch,tabm
from sklearn.preprocessing import StandardScaler
P=Path('track1_private').resolve()
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery'),str(P/'wac_depth_hold')]
import wac_offset_transfer as prior
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask
from wac_depth import direct,score
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
BATCH=128
GRID=[(8,32,2,0.,.002,.0003,'mse',256),(8,32,2,0.,.002,.0003,'huber',256),(8,64,2,.1,.002,.003,'mse',256),(8,64,2,.1,.002,.003,'huber',256)]
FIELD=('k','width','blocks','dropout','lr','weight_decay','loss','max_epochs')
GROUPS=tuple([[KEYS.index(k) for k in g] for g in [('Rc','Rv','Rx'),('Cint',),('Cgc','Cfr','Cis')]])
def totals(z):return np.column_stack([logsumexp(z[:,g],axis=1) for g in GROUPS])
END=('ion_mare','ioff_log_mae')
PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
EPOCHS=(64,128,256)
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(dst,out):
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,allow_nan=False,indent=2))
    os.replace(tmp,dst)
def truth(df):
    return c.finalize({k:df[k].to_numpy() for k in KEYS},df.W.to_numpy())
def eval_metrics(z,df,target):
    cp=decode(z,df.W.to_numpy());pr=c.extract(cp)
    need(all(np.isfinite(pr[k]).all() and (pr[k]>0).all() for k in ('Ion','Ioff','Ieff')),'invalid CP-current')
    m=metrics(cp,df,target)
    need(all(np.isfinite(v) and v>=0 for v in m.values()),'invalid metrics')
    return m
def select_score(m,ref):
    r={k:m[k]/max(ref[k],1e-12) for k in (*END,*PRIO)}
    return .4*r[END[0]]+.4*r[END[1]]+.2*np.mean([r[k] for k in PRIO])+.5*np.mean([max(r[k]-1.05,0.) for k in PRIO])
def fit(zbt,zbh,zt,Xt,Xh,wt,wh,seed,cfg,milestones,callback,weighted):
    k,width,blocks,drop,lr,wd,losstype,_=cfg
    sx=StandardScaler().fit(Xt);x=sx.transform(Xt);xh=sx.transform(Xh)
    feat=lambda x,w:torch.tensor(np.column_stack([x,2*w-1]),dtype=torch.float32)
    xt,xv=feat(x,wt),feat(xh,wh)
    dwtr=torch.tensor(wt,dtype=torch.float32);dwte=torch.tensor(wh,dtype=torch.float32)
    residual=totals(zt)-totals(zbt);sc=residual.std(axis=0)
    need(np.all(np.isfinite(sc)) and np.all(sc>0),'invalid scales')
    target_sd=sc.copy()
    sc=np.full_like(sc,np.sqrt(np.mean(sc**2)))
    ranks=rankdata(wt,method='average');qt=(ranks-.5)/len(wt)
    raw=1.+2.*abs(2.*qt-1.)
    weights=raw/raw.mean() if weighted else np.ones(len(wt))
    need(np.all(np.isfinite(weights)) and np.min(weights)>0 and abs(weights.mean()-1.)<1e-14,'sample weight contract')
    sample_weight=torch.tensor(weights,dtype=torch.float32)
    y=torch.tensor(residual/sc,dtype=torch.float32)
    torch.manual_seed(seed)
    m=tabm.TabM.make(n_num_features=xt.shape[1],d_out=len(GROUPS),arch_type='tabm',k=k,n_blocks=blocks,d_block=width,dropout=drop)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=wd);rng=torch.Generator().manual_seed(seed+100)
    fwd=lambda x,w: m(x)*w[:,None,None]
    start=time.monotonic()
    for ep in range(1,max(milestones)+1):
        m.train()
        for ii in torch.randperm(len(xt),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            u=fwd(xt[ii],dwtr[ii])
            need(u.shape==(len(ii),k,len(GROUPS)),'official TabM output shape')
            ey=y[ii,None,:].expand_as(u)
            need(losstype=='huber','fixed Huber only')
            if weighted:
                l=(torch.nn.functional.smooth_l1_loss(u,ey,beta=.5,reduction='none').mean(dim=(1,2))*sample_weight[ii]).mean()
            else:l=torch.nn.functional.smooth_l1_loss(u,ey,beta=.5)
            need(torch.isfinite(l),'nonfinite loss');l.backward();opt.step()
        if ep not in milestones:continue
        m.eval()
        with torch.no_grad():
            corr=fwd(xv,dwte).mean(dim=1).numpy().astype(np.float64)*sc
            zero=fwd(feat(xh,np.zeros(len(xh))),torch.zeros(len(xh),dtype=torch.float32)).mean(dim=1).numpy()
        need(np.array_equal(zero,np.zeros_like(zero)),'zero depth closure')
        z=zbh.copy()
        for j,g in enumerate(GROUPS): z[:,g]+=corr[:,j,None]
        need(np.max(np.abs(totals(z)-(totals(zbh)+corr)))<=1e-14,'aggregate log closure')
        for g in GROUPS:
            need(np.max(np.abs((z[:,g]-logsumexp(z[:,g],axis=1)[:,None])-(zbh[:,g]-logsumexp(zbh[:,g],axis=1)[:,None])))<=1e-14,'nominal share closure')
        need(np.array_equal(z[:,prior.FROZEN],zbh[:,prior.FROZEN]),'frozen intrinsic identity')
        need(np.isfinite(z).all() and np.all((np.exp(z[:,0])>1e-9)&(np.exp(z[:,0])<2.)),'invalid encoded CP')
        callback(ep,z)
    return {'parameters':sum(p.numel() for p in m.parameters()),'train_wall_s':time.monotonic()-start,
            'target_sd':target_sd.tolist(),'applied_scale':sc.tolist(),'weight_mean':float(weights.mean()),'weight_min':float(weights.min()),'weight_max':float(weights.max()),'zero_depth_exact':True,'intrinsic_exact':True,'total_log_closure_le_1e-14':True,'share_log_closure_le_1e-14':True,'train_steps':max(milestones)*((len(xt)+BATCH-1)//BATCH)}
def run_cell(d,zb,X,depth,p,pi,lab,vi,old,controls,extended):
    h=mask(d,lab,p);t=~h;tr=d.loc[t];te=d.loc[h];name=p+'_'+lab
    need((t.sum(),h.sum())==(640,160),'outer split size')
    need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy())),'outer split leak')
    zt=encode({k:tr[k].to_numpy() for k in KEYS});bt=zb[t];xt=X[t];wt=depth[t]
    historical=extended['cells'][name]
    need(historical['config']==dict(zip(FIELD,GRID[1])) and historical['epoch']==256,'archive config parity')
    cfg=GRID[1];ep=256;seed=2026122611450+1000*pi+100*vi+2000
    final={};diags={}
    for mode,weighted in (('unweighted',False),('depth_weighted',True)):
        def store(ep,z):final[mode]=z
        diags[mode]=fit(bt,zb[h],zt,xt,X[h],wt,depth[h],seed,cfg,[ep],store,weighted)
    need(np.array_equal(diags['unweighted']['target_sd'],diags['depth_weighted']['target_sd']),'target scales mismatch')
    held_truth=truth(te)
    ms=eval_metrics(final['unweighted'],te,held_truth);mv=eval_metrics(final['depth_weighted'],te,held_truth)
    epd=max(abs(ms[k]-historical['shared_RMS'][k]) for k in ms)
    need(epd<=1e-13,'unweighted historical replay mismatch')
    zr=prior.apply_wac(bt,zb[h],zt,xt,X[h],wt,depth[h]);mr=eval_metrics(zr,te,held_truth)
    ref=old['cells'][name]['metrics']['restricted_offset'];dp=max(abs(mr[x]-ref[x]) for x in mr)
    need(dp<=1e-13,'restricted parity')
    direct_pred,_=direct(tr,te[GEO+['wac']]);rd=score(te[['Ion','Ioff']].to_numpy(),direct_pred[-1])
    st=controls['cells'][name]['endpoint']['direct_RBF'];sp=max(abs(rd[x]-st[x]) for x in rd)
    need(sp<=1e-10,'direct RBF parity')
    md={'ion_mare':rd['Ion_MARE'],'ioff_log_mae':rd['Ioff_log_MAE']}
    gates={'vs_restricted_'+x:bool(mv[x]<=1.05*mr[x]) for x in (*END,*PRIO)}
    gates.update({'vs_direct_RBF_'+x:bool(mv[x]<=1.05*md[x]) for x in END})
    ablate={x:bool(mv[x]<=1.05*ms[x]) for x in (*END,*PRIO)}
    return {'train':640,'held':160,'seed':seed,'config':dict(zip(FIELD,cfg)),'epoch':ep,
         'restricted':mr,'direct_RBF':md,'unweighted':ms,'depth_weighted':mv,'diagnostics':diags,
         'parity':{'restricted':dp,'direct_RBF':sp,'unweighted':epd},'no_harm_gates':gates,'weight_no_harm':ablate}
def summarize(cells):
    need(len(cells)==8,'incomplete panel results')
    groups={'depth4':[n for n in cells if n.endswith(('_low','_high'))],'hash4':[n for n in cells if n.endswith(('_random','_random_new'))],'low2':[n for n in cells if n.endswith('_low')],'high2':[n for n in cells if n.endswith('_high')],'all8':list(cells)}
    means={};gg={};ag={}
    for gr,names in groups.items():
        m={a:{k:float(np.mean([cells[n][a][k] for n in names])) for k in cells[names[0]][a]} for a in ('restricted','direct_RBF','unweighted','depth_weighted')}
        means[gr]=m;gg[gr]={a+'_'+k:bool(m['depth_weighted'][k]<=.95*m[a][k]) for a in ('restricted','direct_RBF') for k in END}
        ag[gr]={'ion_improve10':bool(m['depth_weighted']['ion_mare']<=.90*m['unweighted']['ion_mare']),'ioff_nonharm5':bool(m['depth_weighted']['ioff_log_mae']<=1.05*m['unweighted']['ioff_log_mae'])}
    passes=sum(sum(v['no_harm_gates'].values()) for v in cells.values())
    abpasses=sum(sum(v['weight_no_harm'].values()) for v in cells.values());lowpass=sum(sum(cells[n]['no_harm_gates'].values()) for n in groups['low2'])
    out={'scope':'Official TabM 0.0.3 matched three-total depth-symmetric weighting, local WAC TRAIN only; no circuit/score claim. Reused development panels.',
         'targets':['log total Rs residual','log Cint residual','log total Cside residual'],'batch':BATCH,'epoch':256,
         'version':importlib.metadata.version('tabm'),'torch':torch.__version__,'groups':means,
         'gates_all8':gg['all8'],'diagnostic_group_gates':gg,'weight_ablation_gates':ag,
         'cell_no_harm_pass':passes,'cell_no_harm_total':72,'research_gate':bool(all(gg['all8'].values()) and passes==72),
         'weight_no_harm_pass':abpasses,'weight_no_harm_total':56,'low_depth_strong_no_harm_pass':lowpass,'low_depth_strong_no_harm_total':18,'weight_relevance_gate':bool(ag['depth4']['ion_improve10'] and ag['all8']['ioff_nonharm5'] and abpasses==56 and lowpass==18),
         'cells':cells,'adopted':False}
    atomic(HERE/'aggregate.json',out)
    print('COMPLETE',json.dumps({k:v for k,v in out.items() if k!='cells'},allow_nan=False),flush=True)
def main():
    need(importlib.metadata.version('tabm')=='0.0.3','wrong release')
    oldp=P/'wac_offset_transfer'/'aggregate.json';controlp=P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json'
    extp=P/'wac_tabm_total_scale_ablation_20261226'/'aggregate.json';old=json.loads(oldp.read_text());controls=json.loads(controlp.read_text());extended=json.loads(extp.read_text())
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior source mismatch')
    ck=P/'task1_vt_offset'/'checkpoint_private'
    allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values(),oldp,controlp,extp,HERE/'LOCK.md',Path(__file__).resolve()]
    before={str(p):sha(p) for p in paths}
    dest=HERE/'partial_private.json'
    if dest.exists():
        partial=json.loads(dest.read_text());need(partial['private_bindings']==before,'resume binding mismatch');cells=partial['cells']
    else:cells={}
    reader=pd.read_csv;read_log=[]
    def guarded(path,*a,**kw):
        resolved=Path(path).resolve();need(resolved in set(allowed.values()),'unexpected CSV input');read_log.append(resolved)
        return reader(path,*a,**kw)
    pd.read_csv=guarded
    try:
        nom,_,_=oc.load(ck)
        for pi,p in enumerate('np'):
            d=pd.read_csv(allowed[p]);need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any(),'WAC input contract')
            need(d.wac.between(0,1).all(),'depth contract')
            geom=d[GEO].copy();zb=prior.predict_nominal(nom,geom,p);X=b.feature_raw(geom);depth=d.wac.to_numpy()
            for vi,lab in enumerate(prior.PANELS):
                name=p+'_'+lab
                if name in cells:continue
                v=run_cell(d,zb,X,depth,p,pi,lab,vi,old,controls,extended);cells[name]=v
                need(before=={str(p):sha(p) for p in paths},'private input/source mutation')
                atomic(dest,{'complete':len(cells)==8,'private_bindings':before,'cells':cells})
                print(name,'CHECKPOINT',len(cells),v['depth_weighted']['ion_mare'],v['depth_weighted']['ioff_log_mae'],sum(v['no_harm_gates'].values()),sum(v['weight_no_harm'].values()),v['parity'],flush=True)
        need(set(read_log)==set(allowed.values()) and len(read_log)==2,'unexpected reads')
        need(before=={str(p):sha(p) for p in paths},'input mutation')
        summarize(cells)
    finally:pd.read_csv=reader
if __name__=='__main__':main()
