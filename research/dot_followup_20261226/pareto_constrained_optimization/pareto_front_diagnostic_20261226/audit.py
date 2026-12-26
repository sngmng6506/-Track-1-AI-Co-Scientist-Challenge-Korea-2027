"""Static archived-front audit; emits aggregate-only counts/ranges; no model or MC.
Run from workspace root with authorized archived H4j/H5h receipts; no candidate IDs printed.
"""
from pathlib import Path
import json
from itertools import combinations
import numpy as np
from scipy.stats import rankdata

ROOT=Path('track1_private') # authorized project-relative prior receipts
TOL=1e-12
TOTAL=20

def read(path):
    return json.loads(path.read_text())

def compositions(total,k):
    for cuts in combinations(range(1,total),k-1):
        yield np.diff((0,*cuts,total))/total

def normalize(x):
    spread=x.max(axis=0)-x.min(axis=0)
    return np.divide(x-x.min(axis=0),spread,out=np.zeros_like(x),where=spread>0)

def front(z):
    if len(z)==0:
        return set()
    # row i dominates target row j if all objectives non-worse by tolerance and at least one better
    return {j for j in range(len(z)) if not any(np.all(z[i]<=z[j]+TOL) and np.any(z[i]<z[j]-TOL) for i in range(len(z)))}

def best(scores):
    return set(np.flatnonzero(scores<=scores.min()+TOL))

def subset(z,x,mask,n_active):
    zz,xx=z[mask],x[mask]
    if len(zz)==0:
        return dict(rows=0,front_rows=0,weight_grid_size=n_active,grid_union_rows=0,grid_front_rows=0,front_uncovered_rows=0,grid_front_fraction=None,equal_normalized_count=0,equal_unscaled_count=0,equal_overlap=0)
    nd=front(zz)
    grid=set()
    for w in compositions(TOTAL,x.shape[1]):
        grid.update(best(zz@w))
    eq=best(zz.mean(axis=1)); unscaled=best(xx.mean(axis=1))
    return dict(rows=int(len(zz)),front_rows=len(nd),weight_grid_size=n_active,grid_union_rows=len(grid),grid_front_rows=len(grid&nd),front_uncovered_rows=len(nd-grid),grid_front_fraction=len(nd&grid)/len(nd),equal_normalized_count=len(eq),equal_unscaled_count=len(unscaled),equal_overlap=len(eq&unscaled))
def record(x,names,sign,checks):
    x=np.asarray(x,float); sign=np.asarray(sign,float); assert np.isfinite(x).all() and len(x)>1
    natural=x*sign
    z=normalize(x) # minimization
    pairs={}
    for i,j in combinations(range(x.shape[1]),2):
        diff1=np.array([z[a,i]-z[b,i] for a,b in combinations(range(len(x)),2)])
        diff2=np.array([z[a,j]-z[b,j] for a,b in combinations(range(len(x)),2)])
        unequal=(np.abs(diff1)>TOL)&(np.abs(diff2)>TOL)
        conflict=int(np.sum(unequal&(diff1*diff2<0)))
        concordant=int(np.sum(unequal&(diff1*diff2>0)))
        nonconst=np.std(z[:,i])>TOL and np.std(z[:,j])>TOL
        rho=float(np.corrcoef(rankdata(natural[:,i]),rankdata(natural[:,j]))[0,1]) if nonconst else None
        pairs[names[i]+'__'+names[j]]=dict(opposite_preference_pairs=conflict,concordant_preference_pairs=concordant,ties_or_near_ties=int(len(diff1)-conflict-concordant),spearman_natural_units=rho)
    n_active=len(list(compositions(TOTAL,x.shape[1])))
    return dict(objective_ranges={n:[float(natural[:,i].min()),float(natural[:,i].max())] for i,n in enumerate(names)},pairwise=pairs,subsets={k:subset(z,x,np.asarray(mask,bool),n_active) for k,mask in checks.items()})

def logic():
    p=ROOT/'logic_p99_headroom_ladder_20261226'
    agg=read(p/'public_safe.json'); ref=read(p/'PRIVATE_REFERENCE.json')
    carriers=('B_RBF','offset_RBF'); files=sorted(p.glob('PRIVATE_ARM_*.json'))
    assert len(files)==12
    tapes={m:[r['tape'] for r in ref['mc'][m]] for m in carriers}
    assert all(len(v)==4 and len(set(v))==4 for v in tapes.values()) and tapes[carriers[0]]==tapes[carriers[1]]
    a=[];strict=[];base=[]
    for f in files:
        j=read(f)
        row=[]
        for m in carriers:
            r=j['mc'][m]
            assert len(r)==4 and [x['tape'] for x in r]==tapes[m]
            row.append([[x['delay'],x['leak'],x['box_exit']/agg['mc_n_each']] for x in r])
        x=np.asarray(row,float); assert np.isfinite(x).all() and np.all(x[:,:,:2]>0) and np.all((x[:,:,2]>=0)&(x[:,:,2]<=1))
        a.append(x)
        s=j['summary']; strict.append(s['qmc']['caps']['stress']['all_cap_and_speed_and_support'])
        base.append(s['mc']['caps']['raw']['all_pass'])
        for col,key in enumerate(('p99_delay_ps','p99_leak_nA','box_exit_fraction')):
            assert abs(x[:,:,col].max()-s['mc'][key]['max'])<1e-10
    a=np.array(a); strict=np.array(strict,bool)
    names=['worst_p99_delay_ps','worst_p99_leak_nA','worst_box_exit_fraction']
    caps=agg['caps_nA']
    def views(a,both):
        flat=a.reshape(12,-1,3); x=flat.max(axis=1)
        checks={'all':np.ones(12,bool),'raw_all':(flat[:,:,1]<=caps['raw']).all(1),'F1_all':(flat[:,:,1]<=caps['factor_plus']).all(1),'F2_all':(flat[:,:,1]<=caps['factor_underestimate']+TOL).all(1)}
        if both: 
            checks['old_strict_joint']=strict
            assert np.array_equal(checks['raw_all'],base)
        return dict(delay_leak=record(x[:,:2],names[:2],[1,1],checks),delay_leak_support=record(x,names,[1,1,1],checks))
    return dict(rows=12,carriers=2,tapes=4,archived_candidate_memberships=96,view_joint=views(a,True),per_carrier={m:views(a[:,i],False) for i,m in enumerate(carriers)})

def sram():
    root=ROOT/'sram_pg_reserve_policy_20261226'; rec=read(root/'PRIVATE_panels.json'); p=read(root/'PRIVATE_POLICY_LOCK.json')
    assert len(rec)==84 and len(p['union'])==7
    modes=['full_geometry_residual','upper_marginal_nested_bc_p95_scenario','kit_area']
    area=np.array([float(r['saving'])*100 for r in p['union']])
    assert len(set(area))>=2 and np.all(area>0)
    a=np.empty((7,3,4,3)); seen=set(); tapes={}
    for r in rec:
        t=int(r['seed_index']); c=int(r['union_slot']); m=modes.index(r['mode'])
        assert t in range(4) and c in range(7) and r['valid'] and (c,m,t) not in seen
        seen.add((c,m,t))
        if t in tapes: assert tapes[t]==r['tape']
        else: tapes[t]=r['tape']
        a[c,m,t]=r['metrics']
    assert len(seen)==84 and len(set(tapes.values()))==4 and np.isfinite(a).all()
    names=['area_saving_pct','worst_RM6_mV','worst_WM6_mV','worst_median_Iread_uA']
    def view(a,all_three=False):
        flat=a.reshape(7,-1,3); m=flat.min(1); x=-np.column_stack((area,m))
        checks={'all':np.ones(7,bool),'raw_all':(m>=np.array([0,0,30])).all(1)}
        if all_three: checks['old_strict_joint']=(m>=np.array([8,8,31])).all(1)&(area>=2.5)
        return record(x,names,[-1]*4,checks)
    return dict(rows=7,modes=3,tapes=4,archived_candidate_memberships=84,view_primary=view(a[:,:2]),view_all_three=view(a,True),per_mode={m:view(a[:,i]) for i,m in enumerate(modes)})

def main():
    # Unit sanity: unsupported middle Pareto point not reached by positive weighted sum.
    X=np.array([[0,1],[.6,.6],[1,0],[1,1.]])
    Z=normalize(X); r=subset(Z,X,np.ones(4,bool),19)
    assert r['front_rows']==3 and r['grid_front_rows']==2
    out=dict(scope='Retrospective finite locked archive tradeoff diagnostic only; no new selection/model/MC/score/physical guarantee',weight_grid_integer_total=TOTAL,normalization_tol=TOL,task4_H4j=logic(),task5_H5h=sram(),new_model_calls=0,new_helper_calls=0,adopted=False)
    print(json.dumps(out,indent=2,allow_nan=False,sort_keys=True))
if __name__=='__main__': main()
