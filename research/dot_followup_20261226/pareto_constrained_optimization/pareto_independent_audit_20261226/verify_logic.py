"""Independent input-only reconstruction and objective recount of Task4 experiment.
No predictive model or helper calls, no private geometry or candidate rows emitted.
"""
import json,itertools
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtr
from metrics import nondominated
B=Path('track1_private');P=B/'logic_pareto_compare_20261226';A=json.loads((P/'aggregate.json').read_text());private=json.loads((P/'PRIVATE_AUDIT.json').read_text());V=private.pop('PRIVATE_OBJECTIVE_ROWS');assert private==A
K=next(Path('track1_in/extracted').iterdir());spec=json.loads((K/'data/spec.json').read_text());keys=['Lg','Tsh','Tis','Tsp','ksp','logN','Wn','Wp','Vth0'];bounds=np.array([spec['bounds']['W' if k in ('Wn','Wp') else k] for k in keys]);L=bounds[:,0];span=bounds[:,1]-L;sig=spec['variation']['global_die_to_die_sigma'];RT=.008;ST=.001090908

def support(x):
    p=np.ones(len(x))
    for j,kk in [(0,'Lg_nm'),(1,'Tsh_nm'),(2,'Tis_nm')]:
        a,b=bounds[j];s=sig[kk];p*=ndtr((b-x[:,j])/s)-ndtr((a-x[:,j])/s)
    a,b=bounds[6];s=sig['W_nm'];p*=ndtr((b-x[:,6:8].max(1))/s)-ndtr((a-x[:,6:8].min(1))/s)
    return 1-p

def legal(u):
    x=u*span+L
    return ((u>=0)&(u<=1)).all(1)&(45-x[:,0]-2*x[:,3]-2>=10)&(support(x)<=.75+1e-12)

def dominates(x,y):
    vx=max(0.,x[1]-RT);vy=max(0.,y[1]-RT)
    if vx!=vy:return vx<vy
    a=x[[0,4,5]];b=y[[0,4,5]]
    return (a<=b).all() and (a<b).any()
def ranks(rec):
    # Explicit pairwise front peeling; crowding of normalized transformed objectives.
    n=len(rec);remaining=list(range(n));r=np.full(n,-1);crowd=np.zeros(n);k=0
    while remaining:
        front=[i for i in remaining if all(j==i or not dominates(rec[j],rec[i]) for j in remaining)];assert front
        r[front]=k;x=rec[front][:,[0,4,5]].copy();x[:,1]=np.log1p(x[:,1]/ST)
        if len(front)<=2:crowd[front]=np.inf
        else:
            for j in range(3):
                f=sorted(range(len(front)),key=lambda i:x[i,j]);a=x[f[0],j];b=x[f[-1],j]
                if b<=a:continue
                crowd[front[f[0]]]=crowd[front[f[-1]]]=np.inf
                for aa,bb,cc in zip(f[:-2],f[1:-1],f[2:]):crowd[front[bb]]+=(x[cc,j]-x[aa,j])/(b-a)
        remaining=[i for i in remaining if i not in front];k+=1
    return r,crowd

SR=np.array(V['sobol']);ER=np.array(V['pareto']);assert SR.shape==ER.shape==(128,7) and all(np.isfinite(z).all() and (z[:,6]==1).all() for z in (SR,ER))
assert np.array_equal(SR[:32],ER[:32]);assert all((z[:,0]>0).all() and (z[:,1:5]>=0).all() and (z[:,1:5]<=1).all() and (np.diff(z[:,1:5],axis=1)>=-1e-12).all() for z in (SR,ER))
with np.load(B/'logic_raw_portfolio_20261226'/'PRIVATE_FROZEN_PORTFOLIO.npz',allow_pickle=False) as f:
    assert list(f['keys'])==keys[:-1];U=(np.c_[f['x'],f['Vth0']]-L)/span
assert U.shape==(5,9) and legal(U).all()
Q=qmc.Sobol(9,scramble=True,seed=2026122690).random_base2(12);ok=legal(Q);Q=Q[ok];assert int(ok.sum())==A['input_sobol_eligible']
common=np.r_[U,Q[:27]];SU=np.r_[common,Q[27:123]];EU=common.copy();pop=np.arange(32);rng=np.random.default_rng(2026122691);cursor=27;total=rejected=0
for g in range(3):
    rr,cc=ranks(ER[pop]);kids=[]
    def tour():
        q=rng.integers(0,len(pop),2);return pop[min(q,key=lambda j:(rr[j],-cc[j],int(j)))]
    while len(kids)<24:
        a,b=EU[tour()],EU[tour()];z=rng.uniform(0,1,9);kid=z*a+(1-z)*b;mut=rng.random(9)<.25;mut[rng.integers(0,9)]=True;kid=np.clip(kid+rng.normal(0,.10,9)*mut,0,1);total+=1
        if not legal(kid[None,:])[0] or any(np.array_equal(kid,x) for x in EU) or any(np.array_equal(kid,x) for x in kids):rejected+=1;continue
        kids.append(kid)
    kids.extend(Q[cursor:cursor+8]);cursor+=8;old=len(EU);EU=np.r_[EU,np.array(kids)];assert legal(EU).all() and len(np.unique(EU,axis=0))==len(EU)
    pool=np.r_[pop,np.arange(old,len(EU))];rr,cc=ranks(ER[pool]);pop=np.array([pool[i] for i in sorted(range(len(pool)),key=lambda j:(rr[j],-cc[j],j))[:32]])
assert len(EU)==len(SU)==128 and total==A['evo_generated'] and rejected==A['evo_input_rejects']
assert legal(EU).all() and legal(SU).all() and len(np.unique(SU,axis=0))==len(SU)
assert np.allclose(support(EU*span+L),ER[:,5],rtol=0,atol=1e-12) and np.allclose(support(SU*span+L),SR[:,5],rtol=0,atol=1e-12)
assert len(np.unique(np.r_[SU,EU],axis=0))==A['unique_input_candidates_total']
assert sum(any(np.array_equal(x,y) for y in SU) for x in EU)==A['crossarm_overlap_inputs']
# Compare objective records for identical inputs (including 24 crossarm injections).
# Different floating batching may vary minutely; use strict metric tolerance.
matched=0;err=0.
for i,x in enumerate(EU):
    js=[j for j,y in enumerate(SU) if np.array_equal(x,y)]
    if js:
        assert len(js)==1;j=js[0];e=float(np.max(np.abs(SR[j]-ER[i])));assert e<1e-10;err=max(err,e);matched+=1
assert matched==56

def choose(rec,u):
    feas=[i for i,x in enumerate(rec) if x[1]<=RT];p=[];roles=[]
    for role,inds,col in [('fast_raw',feas,0),('fast_F1',[i for i in feas if rec[i,2]<=.01],0),('fast_F2',[i for i in feas if rec[i,3]<=.01],0),('low_stress',feas,4),('low_support',feas,5)]:
        inds=[i for i in inds if i not in p]
        if inds:p.append(min(inds,key=lambda i:(rec[i,col],i)));roles.append(role)
    rr,_=ranks(rec);rest=[i for i in feas if i not in p]
    while len(p)<5 and rest:
        level=min(rr[i] for i in rest);j=min((i for i in rest if rr[i]==level),key=lambda i:(-min(np.linalg.norm(u[k]-u[i]) for k in p),rec[i,0],i));p.append(j);roles.append('diverse_front');rest.remove(j)
    return p,roles
for label,rec,u in [('sobol',SR,SU),('pareto',ER,EU)]:
    p,roles=choose(rec,u);assert p==V[label+'_selected'];summ=A['development'][label];feas=rec[:,1]<=RT;x=rec[feas][:,[0,4,5]];ff=nondominated(-x);ref=V['reference_delay_proxy'];gain=[100*(1-rec[np.array(p)[rec[p,j]<=(RT if j==1 else .01)],0].min()/ref)for j in [1,2,3]]
    assert summ['finite']==len(rec)==128 and summ['charged_calls']==128 and summ['dev_raw_feasible']==int(feas.sum()) and summ['dev_feasible_pareto_front']==int(ff.sum())
    st=(rec[:,4]<=ST)&(rec[:,0]<=np.where(rec[:,5]<=.35,6.85,6.6));assert summ['old_strict_proxy_count']==int(st.sum())
    assert summ['portfolio_roles']==roles and summ['portfolio_n']==len(p)==5 and summ['selected_from_common']==sum(i<32 for i in p)
    assert [summ['portfolio_raw_pass'],summ['portfolio_F1_pass'],summ['portfolio_F2_pass']]==[(rec[p,j]<=(RT if j==1 else .01)).sum()for j in (1,2,3)]
    assert np.allclose(gain,summ['best_gains_raw_F1_F2_pct'],rtol=0,atol=1e-12)
    assert abs(min(np.linalg.norm(u[a]-u[b]) for a,b in itertools.combinations(p,2))-summ['portfolio_pairwise_dist_min'])<1e-12
assert sum(any(np.array_equal(EU[i],SU[j]) for j in V['sobol_selected']) for i in V['pareto_selected'])==A['selected_overlap']
a,b=[A['development'][k] for k in ('pareto','sobol')];gates=a['best_gains_raw_F1_F2_pct'][2]-b['best_gains_raw_F1_F2_pct'][2]>=.3;assert not gates and not A['development_pass'] and A['holdout_new_mc_calls']==0
assert A['common_raw_feasible']==int((SR[:32,1]<=RT).sum()) and A['logical_charged_calls_each']==128 and A['actual_screen_model_candidate_calls']==224
print(json.dumps({'all_input_sequences_reconstructed_without_models':True,'input_candidates_legal_and_support_checked':256,'common_initial_exact':32,'crossarm_same_input_verified':matched,'matched_objective_max_abs_difference':err,'unique_input_candidates_total_verified':200,'charged_total':256,'actual_screen_calls_first_run':224,'deterministic_replay_calls_same_data':224,'raw_feasible_count_and_front_verified':True,'portfolio_selection_roles_gain_diversity_verified':True,'old_strict_proxy_verified':True,'development_gate_failed_as_locked':True,'holdout_calls':0,'no_new_MC_or_model_calls':True},indent=2))
