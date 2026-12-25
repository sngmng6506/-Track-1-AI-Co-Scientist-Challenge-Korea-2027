"""Risk-first fixed support pool experiment; no scoring simulator, no adoption."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse,ast,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc,norm

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ('practical','latent_kernel','task1_vt_offset')]
import offset_circuit_model as O
import hybrid_circuit_model as H
from mbcfet_kit import compact as c
from mbcfet_kit.variation import G
SRC=ROOT/'practical'/'conditional_logic.py'
KEYS=[k for k in c.DEV_KEYS if k!='Vth0']+['Wn','Wp']
SIG=np.array([G['Lg_nm'],G['Tsh_nm'],G['W_nm'],G['Tis_nm'],G['Vth_V']])
OLD_TARGET=.001090908
SEARCH_TARGET=.0007
CAPS={'stress':3e-9/1.35,'raw':3e-9,'sensitivity':2.645e-9}
CLASSES={'A':(.75,6.60),'B':(.35,6.85)}
SEEDS=(271208,271220)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def need(x,msg):
    if not bool(x):raise ValueError(msg)
def nodes(m,seed):
    u=qmc.Sobol(5,scramble=True,seed=seed).random_base2(m)
    need(np.all((u>0)&(u<1)),'Sobol endpoint')
    return norm.ppf(u)*SIG[None,:]
def lock_ns(model):
    need(sha(SRC)=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286','original conditional source changed')
    wanted={'shape_dict','cond_batch','risk','delay','support','monotonic'}
    tree=ast.parse(SRC.read_text());tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
    need({n.name for n in tree.body}==wanted,'source functions changed')
    ns={'np':np,'c':c,'G':G,'ndtr':ndtr,'model':model,'keys':KEYS,'sig':SIG,'z99':norm.ppf(.99),'leakcap':CAPS['stress']}
    exec(compile(tree,str(SRC),'exec'),ns)
    return ns

def safe_apply(fn,x,v,*extra,chunk=24):
    """Isolate any invalid candidate instead of dropping an entire valid batch."""
    y=np.full(len(x),np.nan)
    for j in range(0,len(x),chunk):
        sl=slice(j,min(j+chunk,len(x)))
        try:
            y[sl]=fn(x[sl],v[sl],*extra)
        except (ValueError,AssertionError):
            for i in range(sl.start,sl.stop):
                try:y[i]=fn(x[i:i+1],v[i:i+1],*extra)[0]
                except (ValueError,AssertionError):pass
    return y

def cached_tail(ni,p,cap):
    y=2*cap-ni; w=c.VDD-2*y*p['Rs']; u=-y*p['Rs']
    result=np.zeros_like(y);result[y<=0]=1
    active=(y>0)&(w>0)
    if active.any():
        zz=y[active];uu=u[active];ww=w[active];base={k:p[k][active] for k in ('Vt0','dibl','n','K')}
        def fn(shift):return c.id_int({**base,'Vt0':base['Vt0']+shift},uu,ww)-zz
        lo=np.full(len(zz),-.2);hi=np.full(len(zz),.2);flo=fn(lo);fhi=fn(hi)
        upper=np.ones(len(zz));low=flo<=0;upper[low]=ndtr(-.2/G['Vth_V']);both=(flo>0)&(fhi<=0)
        for _ in range(24):
            mid=(lo+hi)/2;positive=fn(mid)>0
            lo=np.where(both&positive,mid,lo);hi=np.where(both&~positive,mid,hi)
        upper[both]=ndtr(hi[both]/G['Vth_V']);result[active]=upper
    need(np.isfinite(result).all() and np.all((result>=0)&(result<=1)),'invalid probability')
    return result.mean(1)

def fixed_all_caps(ns,x,v,Z):
    z={k:Z[:,j][None,:] for j,k in enumerate(('dLg','dTsh','dW','dTis'))}
    # A modest batch to cap memory; isolate candidate validation failures.
    out=np.full((len(x),len(CAPS)),np.nan)
    def one(x,v):
        n=ns['model'](ns['shape_dict'](x,v,'Wn'),'n',{**z,'dVt':Z[:,4][None,:]})
        p=ns['model'](ns['shape_dict'](x,v,'Wp'),'p',z)
        ni=c.ids(n,0,c.VDD)
        return np.column_stack([cached_tail(ni,p,cap) for cap in CAPS.values()])
    for j in range(0,len(x),8):
        sl=slice(j,min(j+8,len(x)))
        try:out[sl]=one(x[sl],v[sl])
        except (ValueError,AssertionError):
            for i in range(sl.start,sl.stop):
                try:out[i:i+1]=one(x[i:i+1],v[i:i+1])
                except (ValueError,AssertionError):pass
    return out

def main():
    pa=argparse.ArgumentParser();pa.add_argument('pool',type=Path);a=pa.parse_args()
    start=time.perf_counter()
    raw=np.load(a.pool,allow_pickle=False);x=np.asarray(raw['x'],float)[:256]
    if 'keys' in raw:need(list(raw['keys'])==KEYS,'pool key order')
    need(x.ndim==2 and x.shape[1]==len(KEYS) and 0<len(x)<=256 and np.isfinite(x).all(),'pool shape')
    need(len(np.unique(x,axis=0))==len(x),'duplicate pool entries')
    bounds=np.array([c.BOUNDS['W' if k in ('Wn','Wp') else k] for k in KEYS])
    need(np.all((x>=bounds[:,0])&(x<=bounds[:,1])),'nominal bounds')
    need(np.all(c.process_ok({k:x[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')})),'nominal process rule')
    mo=O.fit_model('kit_area');ns=lock_ns(mo);S=ns['support'](x)
    need(np.isfinite(S).all() and np.all(S<=.75+1e-12),'pool support contract')
    n=len(x);Z=nodes(10,271207);grid=np.linspace(.25,.50,5)
    rs=[];ds=[]
    for v0 in grid:
        v=np.full(n,v0)
        rs.append(safe_apply(ns['risk'],x,v,Z));ds.append(safe_apply(ns['delay'],x,v))
        print('grid',v0,'valid',int(np.isfinite(rs[-1]).sum()),'safe',int((rs[-1]<=SEARCH_TARGET).sum()),'elapsed',time.perf_counter()-start,flush=True)
    R=np.array(rs).T;D=np.array(ds).T
    valid=np.isfinite(R).all(1)&np.isfinite(D).all(1)
    mono_r=ns['monotonic'](R);mono_d=ns['monotonic'](D,False)
    good=valid&mono_r&mono_d&(R<=SEARCH_TARGET).any(1)
    idx=np.flatnonzero(good)
    first=np.argmax(R[idx]<=SEARCH_TARGET,axis=1);sel=x[idx]
    hi=grid[first].copy();lo=grid[np.maximum(first-1,0)].copy();active=first>0
    okay=np.ones(len(idx),bool);bisections=0
    if len(idx):
        for _ in range(12):
            ii=np.flatnonzero(active&okay)
            if not len(ii):break
            mid=(hi[ii]+lo[ii])/2
            p=safe_apply(ns['risk'],sel[ii],mid,Z)
            okay[ii[~np.isfinite(p)]]=False
            yes=np.isfinite(p)&(p<=SEARCH_TARGET);no=np.isfinite(p)&~yes
            hi[ii[yes]]=mid[yes];lo[ii[no]]=mid[no]
            bisections+=len(ii)
        A=safe_apply(ns['risk'],sel,hi,Z);d=safe_apply(ns['delay'],sel,hi)
        verified=okay&np.isfinite(A)&np.isfinite(d)&(A<=SEARCH_TARGET)
        # Lower value must fail unless root is legal lower endpoint.
        lower=safe_apply(ns['risk'],sel,lo,Z)
        verified &= (~active)|(np.isfinite(lower)&(lower>SEARCH_TARGET))
    else:A=np.empty(0);d=np.empty(0);verified=np.empty(0,bool)
    summary={};picks=set()
    for cl,(sl,dl) in CLASSES.items():
        v=verified&(S[idx]<=sl)
        ii=np.flatnonzero(v);rank=ii[np.lexsort((idx[ii],d[ii]))];take=rank[:12]
        picks.update(map(int,take));summary[cl]={'root_verified_support':int(v.sum()),'root_coarse_speed_guard_pass':int((v&(d<=dl)).sum()),'min_delay_ps_coarse':float(np.min(d[v]))if v.any()else None,'shortlist':len(take)}
    pick=np.array(sorted(picks),int);fx=sel[pick];fv=hi[pick];fs=S[idx[pick]]
    private=HERE/'private_shortlist.npz'
    np.savez(private,x=fx,Vth0=fv,keys=np.array(KEYS),pool_index=idx[pick])
    out={'scope':'private supplied-model support-first candidate search, no actual MC/score or adoption','source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'pool_sha256':sha(a.pool),'original_conditional_sha256':sha(SRC),'pool_rows':n,'grid_points':len(grid),'grid_valid':int(valid.sum()),'grid_risk_monotone':int((valid&mono_r).sum()),'grid_delay_monotone':int((valid&mono_d).sum()),'bracketed':len(idx),'lower_endpoint':int((first==0).sum()),'bisection_evaluations':bisections,'verified_root':int(verified.sum()),'shortlist_union':len(pick),'classes':summary,'search_target':SEARCH_TARGET,'old_stress_target':OLD_TARGET,'verification_seeds':SEEDS}
    print('coarse',json.dumps(out),flush=True)
    if not len(pick):
        out.update(status='NO_SHORTLIST',seconds=time.perf_counter()-start)
    else:
        rec={};parity={}
        for name,model in [('offset_RBF',mo),('B_RBF',H.fit_model('kit_area'))]:
            nv=lock_ns(model);delays=safe_apply(nv['delay'],fx,fv);risks=[]
            for seed in SEEDS:
                ZZ=nodes(12,seed)
                a=fixed_all_caps(nv,fx,fv,ZZ);risks.append(a)
                if seed==SEEDS[0]:
                    nv['leakcap']=CAPS['raw']
                    okay=np.flatnonzero(np.isfinite(a).all(1))
                    need(len(okay)>0,'all independent points invalid')
                    j=okay[0];old=nv['risk'](fx[j:j+1],fv[j:j+1],ZZ)[0]
                    parity[name]=float(abs(old-a[j,1]));need(parity[name]<1e-12,'cached parity against locked risk')
                print('verification',name,seed,'finite',int(np.isfinite(a).all(1).sum()),'elapsed',time.perf_counter()-start,flush=True)
            rec[name]=(delays,np.stack(risks,1))
        out['cached_parity']=parity
        out['verification']={}
        both_valid=np.ones(len(pick),bool);both_stress=np.ones(len(pick),bool)
        for name,(delays,rr) in rec.items():
            valid=np.isfinite(delays)&np.isfinite(rr).all((1,2));stress=(rr[:,:,0]<=OLD_TARGET).all(1)&valid
            both_valid &= valid;both_stress &= stress
            out['verification'][name]={'valid':int(valid.sum()),'stress_both_seed_pass':int(stress.sum()),'raw_both_seed_pass':int((valid&(rr[:,:,1]<=.01).all(1)).sum()),'sensitivity_both_seed_pass':int((valid&(rr[:,:,2]<=.01).all(1)).sum())}
            for j,cap in enumerate(CAPS):
                f=rr[valid,:,j]
                out['verification'][name][cap+'_minimax_risk']=float(f.max(1).min()) if len(f) else None
                out['verification'][name][cap+'_mean_of_seed_means']=float(f.mean()) if len(f) else None
        for cl,(sl,dl) in CLASSES.items():
            # Re-assess ALL shortlist union only if in class support; class lists overlapped by design.
            support=fs<=sl;speed=np.ones(len(pick),bool);raw_pass=np.ones(len(pick),bool);sensitive_pass=np.ones(len(pick),bool)
            for delays,rr in rec.values():
                speed &= np.isfinite(delays)&(delays<=dl);raw_pass&=np.isfinite(rr[:,:,1]).all(1)&(rr[:,:,1]<=.01).all(1);sensitive_pass&=np.isfinite(rr[:,:,2]).all(1)&(rr[:,:,2]<=.01).all(1)
            robust=support&both_valid&speed&both_stress
            worst_d=np.maximum(rec['offset_RBF'][0],rec['B_RBF'][0])
            summary[cl].update(independent_eligible_support=int(support.sum()),independent_both_valid=int((support&both_valid).sum()),both_model_seed_stress_pass=int((support&both_valid&both_stress).sum()),both_model_speed_pass=int((support&both_valid&speed).sum()),both_model_seed_raw_speed_pass=int((support&both_valid&speed&raw_pass).sum()),both_model_seed_scenario_speed_pass=int((support&both_valid&speed&sensitive_pass).sum()),strict_robust_pass=int(robust.sum()),best_robust_worst_model_delay_ps=float(worst_d[robust].min())if robust.any()else None,best_stress_stable_worst_model_delay_ps=float(worst_d[support&both_valid&both_stress].min())if (support&both_valid&both_stress).any()else None)
        out.update(status='COMPLETE',strict_robust_pass_any_class=any(z['strict_robust_pass']>0 for z in summary.values()),seconds=time.perf_counter()-start)
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False),flush=True)

if __name__=='__main__':main()
