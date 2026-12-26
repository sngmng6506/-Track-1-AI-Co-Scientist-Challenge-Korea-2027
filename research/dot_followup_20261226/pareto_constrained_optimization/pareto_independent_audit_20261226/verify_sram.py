"""Independent Task5 multiobjective study audit. Existing private receipts only; no MC/fit.
Public output consists only of counts, error maxima, and aggregate metrics.
"""
import csv,json,hashlib,itertools,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from scipy.stats import qmc
from metrics import hypervolume,nondominated
B=Path('track1_private').resolve(); P=B/'sram_pareto_search_20261226'
KIT=next(Path('track1_in/extracted').iterdir()); keys=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0']
S=json.loads((KIT/'data/spec.json').read_text()); box=np.array([S['bounds'][k] for k in keys]); ref_sram=S['reference_sram'];A0=2*45*(2*max(ref_sram['W_PD'],ref_sram['W_PG'])+2*ref_sram['W_PU']+3*28)*1e-6
REF=np.array([0.,0.,30.]);strict=np.array([8.,8.,31.]); scale=np.array([5.,20.,20.,10.]); tol=1e-11
C=json.loads((P/'PRIVATE_PILOT.json').read_text()); public=json.loads((P/'public_summary.json').read_text());rows=C['rows']; methods=['sobol','pareto']
with open(B/'sram_reserve_export_20261226'/'PRIVATE_H5H_RESERVE_task5_sram_NOT_SUBMISSION.csv') as f:
    anchors=np.array([[float(d[k]) for k in keys] for d in csv.DictReader(f)])
assert anchors.shape==(5,7)
assert C['protocol_sha256']==hashlib.sha256((P/'LOCK.md').read_bytes()).hexdigest()

def logtr(x):
    z=np.array(x,float,copy=True); z[..., [0,1,2,3,4,7]]=np.log(z[..., [0,1,2,3,4,7]]);return z
par={}
for p in 'np':
    tr=logtr(pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=keys+['W'])[keys+['W']].to_numpy(float));assert tr.shape==(1200,8)
    mu=tr.mean(0); sd=tr.std(0);z=(tr-mu)/sd;tree=KDTree(z); dist=tree.query(z,k=2)[0][:,1];q90=np.quantile(dist,.9);par[p]=mu,sd,tree,q90

def area(x): return 100*(1-2*45*(2*max(x[8],x[9])+2*x[7]+3*28)*1e-6/A0)
def decode(q):
    g0=anchors[min(int(q[0]*5),4)]; rad=.12*(box[:,1]-box[:,0]);lo=np.maximum(box[:,0],g0-rad);hi=np.minimum(box[:,1],g0+rad);g=lo+q[1:8]*(hi-lo)
    target=(ref_sram['W_PU']+max(ref_sram['W_PD'],ref_sram['W_PG'])+1.5*28)*(1-.05*q[8])-1.5*28
    l=max(15,target-25);h=min(25,target-15)
    if l>h:return None,'role_interval'
    pu=l+(h-l)*q[9];mx=target-pu;small=15+(mx-15)*q[11];pd,pg=(mx,small) if q[10]<.5 else (small,mx); x=np.r_[g,pu,pd,pg]
    if x[7:].min()<15-1e-12 or x[7:].max()>25+1e-12:return None,'width'
    if not ((g>=box[:,0])&(g<=box[:,1])).all() or 45-g[0]-2*g[3]-2<10:return None,'geom'
    a=area(x)
    if not -1e-12<=a<=5+1e-12:return None,'area'
    ds=[]
    for j,p in [(7,'p'),(8,'n'),(9,'n')]:
        mu,sd,t,q90=par[p];ds.append(float(t.query((logtr(np.r_[g,x[j]])-mu)/sd)[0]/q90))
    n=max(ds)
    if n>1+1e-12:return None,'support'
    return (x,a,n),None

def get_accepted(stream,n,seen):
    accepted=[];reject={}
    while len(accepted)<n:
        q=next(stream);y,why=decode(q)
        if y is not None:
            x,a,nr=y;k=x.tobytes()
            if k in seen:why='duplicates'
            else:seen.add(k);accepted.append(q);continue
        reject[why]=reject.get(why,0)+1
        assert sum(reject.values())+len(accepted)<8192
    return accepted,reject

def cmp(qs,records):
    assert len(qs)==len(records)
    for q,row in zip(qs,records):
        assert np.array_equal(q,row['q']),'latent sequence mismatch'
        (x,a,nr),why=decode(q);assert why is None
        # area can differ by algebraic floating order only.
        assert np.allclose(x,row['x'],atol=1e-13,rtol=0) and abs(a-row['area'])<tol and abs(nr-row['nn_max'])<tol

def dom(a,b):
    if a['valid']!=b['valid']:return a['valid']
    if not a['valid']:return False
    if a['raw']!=b['raw']:return a['raw']
    if not a['raw'] and a['violation']!=b['violation']:return a['violation']<b['violation']
    return all(x>=y for x,y in zip(a['objective'],b['objective'])) and any(x>y for x,y in zip(a['objective'],b['objective']))

def ranks(records,I):
    # Different implementation: repeatedly peel front using explicit ordered-pair tests.
    R={};Crowd={};cur=list(I);k=0
    while cur:
        front=[i for i in cur if all(i==j or not dom(records[j],records[i]) for j in cur)];assert front
        for i in front:R[i]=k;Crowd[i]=0.
        if len(front)<=2:
            for i in front:Crowd[i]=np.inf
        else:
            for j in range(4):
                f=sorted(front,key=lambda i:records[i]['objective'][j]);lo=records[f[0]]['objective'][j];hi=records[f[-1]]['objective'][j]
                if hi<=lo:continue
                Crowd[f[0]]=Crowd[f[-1]]=np.inf
                for a,b,c in zip(f[:-2],f[1:-1],f[2:]):Crowd[b]+=(records[c]['objective'][j]-records[a]['objective'][j])/(hi-lo)
        cur=[i for i in cur if i not in front];k+=1
    return R,Crowd

def evo(records,pop,rng):
    r,c=ranks(records,pop)
    def tour():return min(map(int,rng.choice(pop,size=2,replace=True)),key=lambda i:(r[i],-c[i],i))
    while True:
        x=np.array(records[tour()]['q']);y=np.array(records[tour()]['q']);z=rng.random(12);q=z*x+(1-z)*y;mask=rng.random(12)<.35;q+=rng.normal(0,.13,12)*mask
        yield 1-np.abs(np.mod(q,2)-1)

def choose(rr):
    feas=[i for i,x in enumerate(rr) if x['raw']];take=[]
    while len(take)<min(5,len(feas)+len(take)) and feas:
        if not take:key=lambda i:(rr[i]['area'],-i)
        elif len(take)==1:key=lambda i:(min(rr[i]['objective'][1:]),rr[i]['area'],-i)
        else:key=lambda i:(min(np.linalg.norm(np.array(rr[i]['objective'])-rr[j]['objective']) for j in take),rr[i]['area'],-i)
        i=max(feas,key=key);take.append(i);feas.remove(i)
    if len(take)<5:take.extend(sorted([i for i in range(len(rr)) if i not in take],key=lambda i:(rr[i]['violation'],-rr[i]['area'],i))[:5-len(take)])
    return take

# Reconstruct each accepted sequence with independent KDTree support and rank implementation.
stream=iter(qmc.Sobol(12,scramble=True,seed=2026122697).random_base2(13));seen=set();init,rj0=get_accepted(stream,16,seen);seen1=seen.copy();nxt,rj1=get_accepted(stream,48,seen);cmp(init+nxt,rows['sobol']);cmp(init,rows['pareto'][:16]);assert rows['sobol'][:16]==rows['pareto'][:16]
assert C['stats']['sobol']['accepted']==64
assert C['stats']['sobol']['proposed']==64+sum(rj0.values())+sum(rj1.values())
for k in set(rj0)|set(rj1):assert C['stats']['sobol'].get(k,0)==rj0.get(k,0)+rj1.get(k,0)
parej=rj0.copy();rng=np.random.default_rng(2026122698);rr=rows['pareto'];population=list(range(16))
for j in range(16,64,16):
    qq,rj=get_accepted(evo(rr,population,rng),16,seen1);cmp(qq,rr[j:j+16]);
    for k,v in rj.items():parej[k]=parej.get(k,0)+v
    pool=population+list(range(j,j+16));r,c=ranks(rr,pool);population=sorted(pool,key=lambda i:(r[i],-c[i],i))[:16]
assert C['stats']['pareto']['accepted']==64 and C['stats']['pareto']['proposed']==64+sum(parej.values())
for k,v in parej.items():assert C['stats']['pareto'].get(k,0)==v

# Recount metrics, constraints, and exact feasible HV independently.
tape=set();errs=[];checks=0
for m in methods:
    R=rows[m];assert len(R)==64 and len({tuple(x['x']) for x in R})==64
    for z in R:
        res=z['results'];assert len(res)==2 and z['valid']==all(v['valid'] for v in res)
        assert z['valid']
        v=np.array([t['metric'] for t in res]);assert v.shape==(2,3) and np.isfinite(v).all()
        tape.update(t['tape'] for t in res);assert all(0<=t['box_exit']<=256 for t in res)
        a=area(z['x']);val=v.min(0);obj=np.r_[a,val-REF]/scale
        assert abs(a-z['area'])<tol and np.allclose(val,z['worst_metrics'],rtol=0,atol=tol)
        assert np.allclose(obj,z['objective'],rtol=0,atol=tol) and z['raw']==bool((v>=REF).all())
        assert abs(np.maximum(-obj[1:],0).sum()-z['violation'])<tol
        checks+=1
    assert choose(R)==C['sel'][m]
    for n in [16,32,48,64]:
        st=public['curves'][m][str(n)];F=[x for x in R[:n] if x['raw']]; obj=np.array([x['objective'] for x in F]).reshape(-1,4); hv=hypervolume(obj);front=int(nondominated(obj).sum());best=max([x['area'] for x in F]+[0.]);stc=sum(x['area']>=2.5-1e-12 and x['raw'] and (np.array(x['worst_metrics'])>=strict).all() for x in R[:n]);assert st['evaluated']==n and st['valid']==n and st['raw_feasible']==len(F) and st['pareto_raw_count']==front and st['strict_both_modes_area_old']==stc
        assert abs(hv-st['hv'])<=tol and abs(best-st['best_area_pct'])<=tol;errs.append(abs(hv-st['hv']))
assert len(tape)==1 and public['actual_helper_calls']==224 and public['charged_calls_per_arm']==128 and public['actual_draws']==224*256
A,Z=[public['curves'][m]['64'] for m in ['pareto','sobol']];gate=A['valid']==Z['valid']==64 and A['raw_feasible']>0 and (A['best_area_pct']>=Z['best_area_pct']+.5 or (Z['hv']>0 and A['hv']>=Z['hv']*1.25 and A['best_area_pct']>=Z['best_area_pct']));assert gate==public['pilot_gate']
out={'pilot_arithmetic_and_generation_verified':True,'accepted_candidate_memberships':checks,'common_initial_rows_exact':16,'charged_calls_per_arm':128,'actual_helper_calls':224,'actual_draws':224*256,'valid_model_tape_count':len(tape),'independent_HV_checks':len(errs),'HV_max_abs_difference':max(errs),'portfolio_selection_checks':2,'pilot_gate_verified':bool(gate),'input_only_support_recomputed':128*3,'actual_box_and_contact_check_rows':128,'no_new_model_calls':True}

if (P/'PRIVATE_HOLDOUT.json').exists() and public.get('holdout'):
    H=json.loads((P/'PRIVATE_HOLDOUT.json').read_text());pH=public['holdout'];U=H['uni'];I=H['inds'];M=H['modes'];Sds=H['seeds'];R=H['records'];N=len(U);assert N==len({tuple(z['x']) for z in U})
    assert len(R)==N*3*4 and pH['calls']==len(R) and pH['draws']==len(R)*2000
    for m in methods:assert len(I[m])==5 and len(set(I[m]))==5 and [U[j]['x'] for j in I[m]]==[rows[m][j]['x'] for j in C['sel'][m]]
    if not all(x['valid'] for x in R):assert pH['gate']=='HOLD_INVALID'; out['holdout_valid']=False
    else:
        v=np.array([x['metric'] for x in R]).reshape(N,3,4,3);Ts=np.array([x['tape'] for x in R]).reshape(N,3,4);assert (Ts==Ts[0,0][None,None]).all(); assert len(set(Ts[0,0]))==4 and tape.isdisjoint(Ts[0,0])
        assert Sds==[2026122692,2026122693,2026122694,2026122695]
        modes=[M.index('full_geometry_residual'),M.index('upper_marginal_nested_bc_p95_scenario')]; ag={}
        for m in methods:
            z=v[I[m]];ar=np.array([U[i]['area'] for i in I[m]]);raw=(z>=REF).all(-1);st=(z>=strict).all(-1);p=raw[:,modes].all(1);best=np.where(p,ar[:,None],0).max(0)
            ag[m]={'raw_preferred_by_tape':p.sum(0).tolist(),'raw_preferred_any_tapes':int(p.any(0).sum()),'raw_preferred_fixed_all_four':int(p.all(1).sum()),'best_area_by_tape_pct':best.tolist(),'best_area_mean_pct':float(best.mean()),'best_area_worst_pct':float(best.min()),'all12_raw':int(raw.all((1,2)).sum()),'all12_strict':int(st.all((1,2)).sum()),'old_guard_count':int((st.all((1,2))&(ar>=2.5-1e-12)).sum())}
            for k,vv in ag[m].items():assert np.allclose(vv,pH['policies'][m][k],rtol=0,atol=tol),(m,k)
        a,b=ag['pareto'],ag['sobol'];passgate=a['raw_preferred_any_tapes']>=b['raw_preferred_any_tapes'] and a['best_area_worst_pct']>=b['best_area_worst_pct']+.5 and a['all12_strict']>=b['all12_strict'];assert ('PASS_CONDITIONAL_ONLY' if passgate else 'HOLD_CONFIRMATION_STOP')==pH['gate']
        out.update(holdout_valid=True,holdout_raw_summary_verified=True,holdout_lock_binding_rows=10,holdout_unique_rows=N,holdout_calls=len(R),holdout_draws=len(R)*2000,holdout_new_tape_count=4,holdout_gate=pH['gate'])
print(json.dumps(out,indent=2,allow_nan=False))
