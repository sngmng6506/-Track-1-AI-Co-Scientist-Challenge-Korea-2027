"""Fixed geometry support-pool raw portfolio; conditional and helper model diagnostics only."""
import os,sys,time,json,hashlib,contextlib,io
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np
HERE=Path(__file__).resolve().parent; P=HERE.parent
sys.path[:0]=[str(P/q) for q in ('delivery','latent_kernel','task1_vt_offset','practical','logic_risk_engine','logic_supported_search','logic_fixed_shortlist_mc','logic_tsh_minus_support')]
import hybrid_checkpoint_export as H
import offset_checkpoint_export as O
import search as S
import engine as E
import fixed_mc as F
import tsh_support as TS
from mbcfet_kit import compact as c
from scipy.stats import norm
CAP=np.array([2.3,2.4,3.,3/1.35,2.645])*1e-9
TGT=.008;EPS=1e-12;GRID=np.linspace(.25,.50,5)
SCREEN=(2026122644,2026122645);FRESH=(2026122648,2026122649);MC=(2026122640,2026122641,2026122642,2026122643)
KEYS=S.KEYS
START=time.perf_counter()
def log(*a):print(*a,round(time.perf_counter()-START,3),flush=True)
def need(a,msg): 
    if not bool(a):raise RuntimeError(msg)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,obj):
    (HERE/path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def simple(v):
    v=np.asarray(v,float);return {'min':float(v.min()),'median':float(np.median(v)),'max':float(v.max()),'mean':float(v.mean())} if len(v) else None
def safe_multi(m,x,v,z,caps,chunk=12):
    out=np.full((len(x),len(caps)),np.nan);invalid=0
    for j in range(0,len(x),chunk):
        sl=slice(j,min(j+chunk,len(x)))
        try:out[sl]=E.risks_multi(m,x[sl],v[sl],z,caps,chunk=chunk,fast=True).T
        except (AssertionError,ValueError,FloatingPointError):
            for i in range(sl.start,sl.stop):
                try:out[i]=E.risks_multi(m,x[i:i+1],v[i:i+1],z,caps,chunk=1,fast=True).T[0]
                except (AssertionError,ValueError,FloatingPointError):invalid+=1
    return out
def raw_p99_status(L,D,ref,target):
    good=L<=target; joint=good.all(0); allsame=good.all((0,1))
    return {'members_all_seed_both_model':int(allsame.sum()),'both_models_per_tape_counts':joint.sum(1).tolist(),'each_tape_any_both':bool(joint.any(1).all())}
def main():
    need(not (HERE/'PRIVATE_FROZEN_PORTFOLIO.npz').exists(),'previous lock exists; never overwrite')
    pool=P/'logic_supported_pool/private_pool.npz';lead=P/'logic_priority_candidate/private_frozen_candidate.npz'
    pool_h=sha(pool);lead_h=sha(lead)
    with np.load(pool,allow_pickle=False) as z:
        X=z['x'].copy();need(list(z['keys'])==KEYS,'keys')
    with np.load(lead,allow_pickle=False) as z:
        Lx=z['x'].copy();Lv=z['Vth0'].copy();need(list(z['keys'])==KEYS,'lead keys')
        ls=float(z['support_cap']);ld=float(z['speed_cap_ps']);lc=str(z['class_label'].item())
    need(X.shape==(256,8) and Lx.shape==(1,8) and Lv.shape==(1,),'input shape')
    need(len(np.unique(X,axis=0))==256 and np.isfinite(X).all(),'pool duplicates')
    limits=np.array([c.BOUNDS['W' if k in ('Wn','Wp') else k] for k in KEYS]);scale=np.diff(limits,axis=1).ravel()
    need(np.all((X>=limits[:,0])&(X<=limits[:,1])) and c.process_ok({k:X[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')}).all(),'legal pool')
    need(np.all((Lx>=limits[:,0])&(Lx<=limits[:,1])) and c.process_ok({k:Lx[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')}).all(),'legal lead')
    rr={**c.SPEC['reference_device'],**c.SPEC['reference_logic']}
    Rx=np.array([[rr[k] for k in KEYS]]);Rv=np.array([rr['Vth0']])
    hpath=P/'latent_kernel/checkpoint_private';opath=P/'task1_vt_offset/checkpoint_private'
    need(sha(hpath/H.BASE_NAME)==sha(opath/O.BASE_NAME),'base checkpoint mismatch')
    hm,hmeta,_=H.load(hpath);om,ometa,_=O.load(opath)
    need(hmeta['train_sha256']==ometa['train_sha256'] and hm.avt_mode==om.avt_mode=='kit_area','model provenance')
    models=[hm,om];names=['B_RBF','offset_RBF'];ns=[S.lock_ns(m) for m in models]
    Z=S.nodes(10,271207);Sx=ns[1]['support'](X);SL=float(ns[1]['support'](Lx)[0])
    need((Sx<=.75+EPS).all() and (Sx<=.35).sum()==192 and SL<=ls+EPS,'support count mismatch')
    refdelay=np.array([q['delay'](Rx,Rv)[0] for q in ns])
    parity=[]
    for m,q in zip(models,ns):
        a=safe_multi(m,Lx,Lv,Z,CAP)
        for j,cap in enumerate(CAP):
            q['leakcap']=float(cap);b=q['risk'](Lx,Lv,Z)[0];parity.append(abs(float(a[0,j]-b)))
    need(max(parity)<=1e-12,'cache parity failure')
    log('loaded / parity',max(parity))
    R=[];D=[]
    for v0 in GRID:
        v=np.full(len(X),v0)
        R.append(safe_multi(om,X,v,Z,CAP[:2]))
        D.append(S.safe_apply(ns[1]['delay'],X,v))
        log('grid',v0,'finite',int(np.isfinite(R[-1]).all(1).sum()))
    R=np.stack(R,axis=1);D=np.stack(D,axis=1)
    root=[];pilot=[]
    leadsame=np.array([np.array_equal(x,Lx[0]) for x in X])
    for j in range(2):
        valid=np.isfinite(R[:,:,j]).all(1)&np.isfinite(D).all(1)
        mono=ns[1]['monotonic'](R[:,:,j])&ns[1]['monotonic'](D,False)
        good=valid&mono&(R[:,:,j]<=TGT).any(1)&~leadsame
        idx=np.flatnonzero(good);first=np.argmax(R[idx,:,j]<=TGT,axis=1)
        lo=GRID[np.maximum(first-1,0)].copy();hi=GRID[first].copy();act=first>0;okay=np.ones(len(idx),bool);calls=0
        for it in range(12):
            ii=np.flatnonzero(act&okay)
            if not len(ii):break
            mid=(hi[ii]+lo[ii])/2
            a=safe_multi(om,X[idx[ii]],mid,Z,CAP[j:j+1])[:,0]
            okay[ii[~np.isfinite(a)]]=False
            yes=np.isfinite(a)&(a<=TGT);no=np.isfinite(a)&~yes
            hi[ii[yes]]=mid[yes];lo[ii[no]]=mid[no];calls+=len(ii)
            if it in (3,7,11):log('root cap',j,'iter',it+1,'calls',calls)
        a=safe_multi(om,X[idx],hi,Z,CAP[j:j+1])[:,0]
        b=safe_multi(om,X[idx],lo,Z,CAP[j:j+1])[:,0]
        d=S.safe_apply(ns[1]['delay'],X[idx],hi)
        ok=okay&np.isfinite(a)&np.isfinite(b)&np.isfinite(d)&(a<=TGT)&((~act)|(b>TGT))
        for i in np.flatnonzero(ok):
            root.append({'idx':int(idx[i]),'cap':j,'v':float(hi[i]),'pilot_delay':float(d[i]),'support':float(Sx[idx[i]])})
        pilot.append({'cap_nA':float(CAP[j]*1e9),'grid_finite':int(valid.sum()),'grid_finite_monotone':int((valid&mono).sum()),'bracketed':len(idx),'lower_endpoint':int((first==0).sum()),'bisection_calls':calls,'root_verified':int(ok.sum()),'root_B':int((ok&(Sx[idx]<=.35)).sum()),'pilot_best_delay_ps':float(d[ok].min()) if ok.any() else None})
    write('pilot_aggregate.json',{'scope':'initial grid+root only; no portfolio selected','pilot':pilot,'parity_max':max(parity),'matching_old_lead_shape_count':int(leadsame.sum()),'seconds':time.perf_counter()-START})
    log('pilot roots',len(root))
    def ranking(cap, B=False, avoid=(),rows=root,key='pilot_delay'):
        return sorted([r for r in rows if r['cap']==cap and (not B or r['support']<=.35) and r['idx'] not in avoid],key=lambda r:(r[key],r['idx']))
    def far(cap,selected,rows,key='pilot_delay',ref=None):
        avoid={r['idx'] for r in selected};anchor=np.vstack([Lx]+[X[r['idx']:r['idx']+1] for r in selected])
        def dist(r):return float(np.linalg.norm((anchor-X[r['idx']])/scale,axis=1).min())
        z=ranking(cap,False,avoid,rows,key)
        z=[r for r in z if (r[key]<ref if ref is not None else True)]
        return sorted(z,key=lambda r:(-dist(r),r[key],r['idx']))
    coarse=[]
    for cap,B in [(1,False),(0,True),(1,True)]:
        q=ranking(cap,B,{r['idx'] for r in coarse})
        if q:coarse.append(q[0])
    picks={(r['idx'],r['cap']):r for cap in range(2) for B in [False,True] for r in ranking(cap,B)[:6]}
    for r in far(0,coarse,root,ref=float(refdelay[1]))[:6]:picks[(r['idx'],r['cap'])]=r
    picked=[picks[k] for k in sorted(picks)]
    need(len(picked)<=30,'shortlist budget')
    sx=X[[r['idx'] for r in picked]] if picked else np.empty((0,8));sv=np.array([r['v'] for r in picked])
    if len(picked):
        rrisk=np.array([[safe_multi(m,sx,sv,S.nodes(12,seed),CAP) for seed in SCREEN] for m in models])
        dd=np.array([S.safe_apply(q['delay'],sx,sv) for q in ns])
    else:rrisk=np.empty((2,2,0,len(CAP)));dd=np.empty((2,0))
    qualified=[]
    for k,r in enumerate(picked):
        finite=np.isfinite(rrisk[:,:,k]).all() and np.isfinite(dd[:,k]).all()
        r['screen_finite']=bool(finite);r['screen_pass']=bool(finite and (rrisk[:,:,k,r['cap']]<=.01).all())
        if r['screen_pass']:
            r['screen_delay']=float(dd[:,k].max())
            r['screen_faster_than_each_ref']=bool((dd[:,k]<refdelay).all())
            qualified.append(r)
    selections=[];slots=[]
    for cap,B,slot in [(1,False,'fast_24_all'),(0,True,'fast_23_B'),(1,True,'fast_24_B')]:
        q=ranking(cap,B,{r['idx'] for r in selections},qualified,key='screen_delay')
        if q:selections.append(q[0]);slots.append(slot)
    q=far(0,selections,[r for r in qualified if r['screen_faster_than_each_ref']],key='screen_delay')
    if q:selections.append(q[0]);slots.append('diverse_23')
    useX=np.vstack([Lx]+[X[r['idx']:r['idx']+1] for r in selections]);useV=np.r_[Lv,[r['v'] for r in selections]]
    n=len(useX);need(n<=5 and len(np.unique(useX,axis=0))==n,'geometry duplicate')
    usup=ns[1]['support'](useX);cls=[lc]+['B' if r['support']<=.35 else 'A' for r in selections]
    sc=np.array([ls]+[.35 if a=='B' else .75 for a in cls[1:]])
    dc=np.array([ld]+[6.85 if a=='B' else 6.6 for a in cls[1:]])
    targets=np.array([2.3]+[2.3 if r['cap']==0 else 2.4 for r in selections])
    portfolio=HERE/'PRIVATE_FROZEN_PORTFOLIO.npz'
    np.savez(portfolio,x=useX,Vth0=useV,keys=np.array(KEYS),slots=np.array(['old_lead']+slots),targets=targets,classes=np.array(cls),support_caps=sc,speed_caps=dc)
    ph=sha(portfolio)
    write('screen_aggregate.json',{'scope':'screen before any fresh holdout','pilot':pilot,'shortlist':len(picked),'finite':sum(r['screen_finite'] for r in picked),'qualified':len(qualified),'selected_slots':slots,'selected_n':n,'missing_slots':4-len(slots),'screen_qualified_cap_counts':[sum(r['cap']==i for r in qualified) for i in range(2)],'ref_delay_proxy_ps':refdelay.tolist(),'shape_range_normalized_pairwise_distance':simple([np.linalg.norm((useX[a]-useX[b])/scale) for a in range(n) for b in range(a+1,n)]),'previous_saved_input_unchanged':sha(pool)==pool_h and sha(lead)==lead_h,'seconds':time.perf_counter()-START})
    log('PORTFOLIO LOCKED',n,slots)
    # Only after exact private portfolio frozen: fresh QMC + actual nonlinear furnished model helper.
    qf=np.array([[safe_multi(m,useX,useV,S.nodes(12,seed),CAP) for seed in FRESH] for m in models]);dproxy=np.array([q['delay'](useX,useV) for q in ns])
    need(np.isfinite(qf).all() and np.isfinite(dproxy).all(),'fresh QMC invalid: HOLD')
    strict=(qf[:,:,:,3]<=S.OLD_TARGET).all((0,1))&(dproxy<=dc[None,:]).all(0)&(usup<=sc)
    modelraw=(qf[:,:,:,2]<=.01).all((0,1))
    modeltarget=np.array([(qf[:,:,i,0 if targets[i]==2.3 else 1]<=.01).all() for i in range(n)])
    qmc_summary={'strict_joint_count':int(strict.sum()),'raw_joint_count':int(modelraw.sum()),'target_joint_count':int(modeltarget.sum()),'new_strict_joint_count':int(strict[1:].sum()),'new_raw_joint_count':int(modelraw[1:].sum()),'new_target_joint_count':int(modeltarget[1:].sum()),'worst_by_cap_all_members':[simple(qf[:,:,:,k].max((0,1))) for k in range(len(CAP))],'old_lead_strict':bool(strict[0]),'all_models_support_pass':int((usup<=sc).sum()),'all_model_speed_proxy_pass':int((dproxy<=dc[None,:]).all(0).sum()),'proxy_delay_worst_model':simple(dproxy.max(0)),'support_exit':simple(usup)}
    write('qmc_aggregate.json',qmc_summary);log('fresh qmc complete',qmc_summary['strict_joint_count'])
    # Nominal support diagnostic only; no outcomes used to select.
    params=TS.setup();nn=TS.measure(useX,useV,params);nn8=(nn['n',8]<=1+EPS)&(nn['p',8]<=1+EPS)
    qmc_summary['nominal_both_NN8_count']=int(nn8.sum());qmc_summary['nominal_both_NN8_new_count']=int(nn8[1:].sum())
    def dev(x,v):
        g=dict(zip(KEYS,x));wn=float(g.pop('Wn'));wp=float(g.pop('Wp'));g['Vth0']=float(v)
        need(all(c.BOUNDS[k][0]<=g[k]<=c.BOUNDS[k][1] for k in g) and c.process_ok(g) and all(c.BOUNDS['W'][0]<=w<=c.BOUNDS['W'][1] for w in (wn,wp)),'nominal geometry invalid')
        return g,wn,wp
    designs=[dev(x,v) for x,v in zip(useX,useV)];ref=dev(Rx[0],Rv[0])
    actual={};tapes={}
    for name,m in zip(names,models):
        rec=[];refs=[]
        for seed in MC:
            b=F.run(m,*ref,seed)
            if seed not in tapes:tapes[seed]=b['tape_sha256']
            need(tapes[seed]==b['tape_sha256'],'tape mismatch reference')
            a=[F.run(m,*g,seed) for g in designs]
            need(all(z['tape_sha256']==tapes[seed] for z in a),'tape mismatch candidate')
            refs.append(b);rec.append(a)
            log('MC',name,seed,'raw pass',sum(z['p99_leak_nA']<=3 for z in a))
        actual[name]={'rows':rec,'refs':refs}
    need(len(set(tapes.values()))==4 and sha(portfolio)==ph and sha(pool)==pool_h and sha(lead)==lead_h,'immutable provenance')
    L=np.array([[[z['p99_leak_nA'] for z in row]for row in actual[m]['rows']] for m in names])
    D=np.array([[[z['p99_fo3_ps'] for z in row]for row in actual[m]['rows']] for m in names])
    RD=np.array([[z['p99_fo3_ps'] for z in actual[m]['refs']] for m in names]);G=100*(1-D/RD[:,:,None])
    CNT=np.array([[[z['counts'] for z in row]for row in actual[m]['rows']] for m in names])
    scenario={}
    for mult in [1.,1.08,1.13,1.20,1.25,3/2.3]:
        raw=L*mult<=3
        best=np.array([[np.max(G[i,j,raw[i,j]]) if raw[i,j].any() else np.nan for j in range(4)] for i in range(2)])
        joint=raw.all(0);jbest=[]
        for j in range(4):
            jj=np.flatnonzero(joint[j])
            jbest.append(float(G[:,j,jj].min(0).max()) if len(jj) else None)
        oldok=raw[:,:,0]; oldgain=G[:,:,0]
        paired=(np.isfinite(best)&oldok)
        wins=paired&(best>oldgain+1e-10)
        scenario[str(mult)]={'same_member_all_tapes_both_model_count':int(raw.all((0,1)).sum()),'any_member_both_models_per_tape':joint.any(1).tolist(),'joint_worst_model_best_gain_pct_by_tape':jbest,'portfolio_valid_model_tapes':int(np.isfinite(best).sum()),'lead_valid_model_tapes':int(oldok.sum()),'lead_and_portfolio_valid_model_tapes':int(paired.sum()),'portfolio_strictly_faster_model_tapes_where_lead_valid':int(wins.sum()),'portfolio_rescues_model_tapes_where_lead_invalid':int((np.isfinite(best)&~oldok).sum()),'paired_gain_improvement_pp_stats':simple((best-oldgain)[paired]),'portfolio_worst_valid_gain_pct':float(np.nanmin(best)) if np.isfinite(best).any() else None,'old_lead_worst_valid_gain_pct':float(oldgain[oldok].min()) if oldok.any() else None}
    targetpass=(L<=targets[None,None,:]).all((0,1))
    rawpass=(L<=3).all((0,1))
    emstress=(CNT[:,:,:,0]<=2).all((0,1));emspeed=(D<=dc[None,None,:]).all((0,1))
    public={'scope':'fixed support-pool portfolio, model-only official-style sample objective; no adoption, raw not safety','pilot':pilot,'screen':json.loads((HERE/'screen_aggregate.json').read_text()),'fresh_qmc':qmc_summary,'mc':{'members':n,'candidate_calls':n*8,'candidate_memberships':n*8*2000,'ref_calls':8,'ref_memberships':16000,'fresh_tapes':4,'same_seed_paired':True,'raw_all_model_tapes_member_count':int(rawpass.sum()),'intended_target_all_model_tapes_member_count':int(targetpass.sum()),'new_raw_all_model_tapes_member_count':int(rawpass[1:].sum()),'new_target_all_model_tapes_member_count':int(targetpass[1:].sum()),'old_lead_raw_all':bool(rawpass[0]),'old_lead_target_all':bool(targetpass[0]),'new_empirical_stress_and_speed_all_count':int((emstress[1:]&emspeed[1:]).sum()),'strict_old_conditional_count':int(strict.sum()),'new_strict_old_conditional_count':int(strict[1:].sum()),'new_member_worst_paired_gain_stats':simple(G[:,:,1:].min((0,1))) if n>1 else None,'old_lead_worst_paired_gain_pct':float(G[:,:,0].min()),'target_2_3_all':raw_p99_status(L,D,RD,2.3),'target_2_4_all':raw_p99_status(L,D,RD,2.4),'scenario':scenario,'leak_p99_nA_all':simple(L.ravel()),'delay_p99_ps_all':simple(D.ravel())},'seconds':time.perf_counter()-START,'decision':'HOLD; no promotion, actual evaluator missing'}
    write('PRIVATE_MC_METRICS.json',actual);write('aggregate.json',public)
    log('COMPLETE',n,'strict',int(strict.sum()),'raw',int(rawpass.sum()),'target',int(targetpass.sum()))
if __name__=='__main__':main()
