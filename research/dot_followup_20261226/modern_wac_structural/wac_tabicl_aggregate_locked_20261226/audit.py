import os,sys,json,hashlib,time,resource,importlib.metadata,socket,gc
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='2'
os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1';sys.dont_write_bytecode=True
def blocked(*a,**k):raise RuntimeError('Network disabled for local ICL')
socket.create_connection=blocked
_old_connect=socket.socket.connect;_old_connect_ex=socket.socket.connect_ex
def local_connect(self,*a,**k):
    if self.family in (socket.AF_INET,socket.AF_INET6):return blocked()
    return _old_connect(self,*a,**k)
def local_connect_ex(self,*a,**k):
    if self.family in (socket.AF_INET,socket.AF_INET6):return blocked()
    return _old_connect_ex(self,*a,**k)
socket.socket.connect=local_connect;socket.socket.connect_ex=local_connect_ex
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.special import logsumexp
from tabicl import TabICLRegressor
from sklearn.preprocessing import StandardScaler
P=Path('track1_private').resolve();HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery'),str(P/'wac_depth_hold')]
import wac_offset_transfer as prior
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask
from wac_depth import direct,score
torch.set_num_threads(2);torch.set_num_interop_threads(1)
CHECKPOINT=P/'modern_tabular_env'/'weights'/'tabicl-regressor-v2-20260212.ckpt';EXPECTED='0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'
GROUPS=tuple([[KEYS.index(k) for k in g] for g in [('Rc','Rv','Rx'),('Cint',),('Cgc','Cfr','Cis')]]);END=('ion_mare','ioff_log_mae');PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
PILOT=(('n','low'),('p','high'));REST=tuple((p,lab) for p in 'np' for lab in prior.PANELS if (p,lab) not in PILOT)
def need(x,m):
    if not bool(x):raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def totals(z):return np.column_stack([logsumexp(z[:,g],axis=1) for g in GROUPS])
def atomic(dst,out):
    tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(out,allow_nan=False,indent=2));os.replace(tmp,dst)
def fit(zbt,zbh,zt,Xt,Xh,wt,wh):
    sx=StandardScaler().fit(Xt);x=sx.transform(Xt);xh=sx.transform(Xh)
    feat=lambda a,w:np.column_stack([a,2*w-1]).astype(np.float32)
    xtr=feat(x,wt);queries=np.concatenate([feat(xh,wh),feat(xh,np.zeros(len(xh)))])
    y=totals(zt)-totals(zbt);begin=time.monotonic();cor=[];head_times=[]
    for j in range(len(GROUPS)):
        start=time.monotonic()
        m=TabICLRegressor(n_estimators=2,norm_methods=['none','power'],feat_shuffle_method='latin',batch_size=1,kv_cache=False,model_path=CHECKPOINT,allow_auto_download=False,device='cpu',use_amp=False,use_fa3=False,random_state=20261226,n_jobs=2,verbose=False)
        m.fit(xtr,y[:,j]);u=np.asarray(m.predict(queries,output_type='mean'),dtype=np.float64)
        need(u.shape==(2*len(xh),) and np.isfinite(u).all(),'invalid local output')
        delta=u[:len(xh)]-u[len(xh):];need(np.array_equal(u[len(xh):]-u[len(xh):],np.zeros(len(xh))),'zero closure');need(np.max(abs(delta[wh==0.]),initial=0.)<=1e-12,'actual depth0 duplicate closure');delta[wh==0.]=0.;cor.append(delta)
        head_times.append(time.monotonic()-start);del m;gc.collect();print('HEAD',j+1,'seconds',round(head_times[-1],3),flush=True)
    z=zbh.copy();corr=np.column_stack(cor)
    for j,g in enumerate(GROUPS):z[:,g]+=corr[:,j,None]
    need(np.max(abs(totals(z)-(totals(zbh)+corr)))<=1e-14,'aggregate log closure')
    for g in GROUPS:need(np.max(abs((z[:,g]-logsumexp(z[:,g],axis=1)[:,None])-(zbh[:,g]-logsumexp(zbh[:,g],axis=1)[:,None])))<=1e-14,'nominal share closure')
    need(np.array_equal(z[:,prior.FROZEN],zbh[:,prior.FROZEN]),'frozen intrinsic identity');need(np.isfinite(z).all() and np.all((np.exp(z[:,0])>1e-9)&(np.exp(z[:,0])<2.)),'invalid encoded CP')
    return z,dict(heads=len(GROUPS),head_wall_s=head_times,total_wall_s=time.monotonic()-begin,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,zero_depth_exact=True,intrinsic_exact=True,total_log_closure_le_1e_14=True,share_log_closure_le_1e_14=True)
def main():
    need(importlib.metadata.version('tabicl')=='2.2.1','wrong official tabicl release');need(sha(CHECKPOINT)==EXPECTED,'checkpoint checksum');need(len(GROUPS)==3,'unexpected total CP count')
    old=json.loads((P/'wac_offset_transfer'/'aggregate.json').read_text());controls=json.loads((P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json').read_text())
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior sources differ');ck=P/'task1_vt_offset'/'checkpoint_private';allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'};paths=[CHECKPOINT,ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values(),P/'wac_offset_transfer'/'aggregate.json',P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json',HERE/'LOCK.md',Path(__file__).resolve()]
    before={str(p):sha(p) for p in paths};reader=pd.read_csv;read_log=[]
    def guarded(path,*a,**kw):
        resolved=Path(path).resolve();need(resolved in set(allowed.values()),'unexpected CSV data access');read_log.append(resolved);return reader(path,*a,**kw)
    pd.read_csv=guarded
    try:
        nom,_,_=oc.load(ck);cells={};parity=[];strong_parity=[];data={}
        for p in 'np':
            d=pd.read_csv(allowed[p]);need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any(),'WAC contract');need(d.wac.between(0,1).all(),'depth contract')
            geom=d[GEO].copy();data[p]=(d,prior.predict_nominal(nom,geom,p),b.feature_raw(geom),d.wac.to_numpy())
        def one(p,lab):
            d,zb,X,depth=data[p];h=mask(d,lab,p);t=~h;tr=d.loc[t];te=d.loc[h];name=p+'_'+lab
            need((t.sum(),h.sum())==(640,160),'split size');need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy())),'split leak');print('CELL START',name,flush=True)
            zt=encode({k:tr[k].to_numpy() for k in KEYS});zr=prior.apply_wac(zb[t],zb[h],zt,X[t],X[h],depth[t],depth[h]);direct_pred,_=direct(tr,te[GEO+['wac']]);z,diag=fit(zb[t],zb[h],zt,X[t],X[h],depth[t],depth[h]);truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy());cp=decode(z,te.W.to_numpy());pr=c.extract(cp);need(all(np.isfinite(pr[k]).all() and (pr[k]>0).all() for k in ('Ion','Ioff','Ieff')),'invalid CP-current')
            mr=metrics(decode(zr,te.W.to_numpy()),te,truth);mv=metrics(cp,te,truth);ref=old['cells'][name]['metrics']['restricted_offset'];delta=max(abs(mr[k]-ref[k])for k in mr);need(delta<=1e-13,'restricted parity');parity.append(delta)
            rd=score(te[['Ion','Ioff']].to_numpy(),direct_pred[-1]);st=controls['cells'][name]['endpoint']['direct_RBF'];delta=max(abs(rd[k]-st[k])for k in rd);need(delta<=1e-10,'direct RBF parity');strong_parity.append(delta)
            md={'ion_mare':rd['Ion_MARE'],'ioff_log_mae':rd['Ioff_log_MAE']};need(all(np.isfinite(x) and x>=0 for a in (mv,mr,md) for x in a.values()),'invalid scores');gates={'vs_restricted_'+k:bool(mv[k]<=1.05*mr[k]) for k in (*END,*PRIO)};gates.update({'vs_direct_RBF_'+k:bool(mv[k]<=1.05*md[k])for k in END})
            cells[name]={'train':int(t.sum()),'held':int(h.sum()),'restricted':mr,'direct_RBF':md,'TabICLv2':mv,'diagnostics':diag,'no_harm_gates':gates};need(before=={str(p):sha(p) for p in paths},'input mutation');atomic(HERE/'partial_private.json',{'complete':len(cells)==8,'private_bindings':before,'cells':cells});print(name,json.dumps(cells[name],allow_nan=False),flush=True)
        for pair in PILOT:one(*pair)
        pilot_names=[p+'_'+lab for p,lab in PILOT];pilot_pass=sum(sum(cells[n]['no_harm_gates'].values()) for n in pilot_names);pilot_gate=pilot_pass==18;print('PILOT',json.dumps(dict(pass_count=pilot_pass,total=18,expand=pilot_gate)),flush=True)
        if pilot_gate:
            for pair in REST:one(*pair)
        need(set(read_log)==set(allowed.values()) and len(read_log)==2,'unexpected input reads');need(before=={str(p):sha(p) for p in paths},'input mutation');groups={'pilot2':pilot_names}
        if pilot_gate:groups.update(depth4=[k for k in cells if k.endswith(('_low','_high'))],hash4=[k for k in cells if k.endswith(('_random','_random_new'))],all8=list(cells))
        means={};group_gates={}
        for gr,names in groups.items():
            m={a:{k:float(np.mean([cells[n][a][k] for n in names])) for k in cells[names[0]][a]} for a in ('restricted','direct_RBF','TabICLv2')};means[gr]=m;group_gates[gr]={a+'_'+k:bool(m['TabICLv2'][k]<=.95*m[a][k])for a in ('restricted','direct_RBF') for k in END}
        cell_pass=sum(sum(v['no_harm_gates'].values())for v in cells.values());overall=bool(len(cells)==8 and all(group_gates['all8'].values()) and cell_pass==72)
        out={'scope':'Official TabICLv2 2.2.1 public BSD-3 generic pretrained model; three-total local WAC TRAIN ICL only, fixed nominal and shares; no independent circuit labels, chosen depth or official score.','targets':['log total Rs residual','log Cint residual','log total Cside residual'],'version':importlib.metadata.version('tabicl'),'torch':torch.__version__,'checkpoint_sha256':EXPECTED,'config':dict(n_estimators=2,batch_size=1,kv_cache=False,n_jobs=2,random_state=20261226,zero_anchor='m(x,w)-m(x,0)'), 'pilot_gate':pilot_gate,'pilot_no_harm_pass':pilot_pass,'pilot_no_harm_total':18,'expanded':pilot_gate,'diagnostic_group_gates':group_gates,'groups':means,'cells':cells,'parity_max':{'restricted':max(parity),'direct_RBF':max(strong_parity)},'cell_no_harm_pass':cell_pass,'cell_no_harm_total':len(cells)*9,'research_gate':overall,'adopted':False};atomic(HERE/'aggregate.json',out);print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
    finally:pd.read_csv=reader
if __name__=='__main__':main()
