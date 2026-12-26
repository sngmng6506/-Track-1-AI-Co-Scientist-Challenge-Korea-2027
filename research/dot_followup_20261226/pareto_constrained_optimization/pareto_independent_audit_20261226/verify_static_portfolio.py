"""Independent array recalc of archived set-level selection; no model replay."""
import json,itertools
from pathlib import Path
import numpy as np
from metrics import nondominated
B=Path('track1_private');P=B/'pareto_portfolio_static_20261226'
A=json.loads((P/'aggregate.json').read_text());read=lambda d,p:json.loads((B/d/p).read_text())
mods=['full_geometry_residual','upper_marginal_nested_bc_p95_scenario','kit_area'];area=np.tile([2.5,1.25,1.5,1.75,2,2.25],5); v=np.full((30,3,4,3),np.nan);tapes={}
for r in read('sram_pg_intermediate_area_20261226','PRIVATE_panels.json'):
 for i,z in enumerate(r['records']):
  assert z['valid']; t=r['seed_index'];m=mods.index(r['mode']);c=r['cell']*6+i;assert np.isnan(v[c,m,t]).all();v[c,m,t]=z['metrics'];tapes.setdefault(t,set()).add(z['tape'])
assert np.isfinite(v).all() and all(len(t)==1 for t in tapes.values()) and len({next(iter(x)) for x in tapes.values()})==4
RAW=np.array([0,0,30]);ST=np.array([8,8,31]);sc=[(0,0),(4,1),(8,1)]

def all5(x):
    ok=(x[:,:2]>=RAW).all((1,2,3));groups=[np.flatnonzero(ok[6*c:6*c+6])+6*c for c in range(5)];C=np.array(list(itertools.product(*groups)))
    xx=x[C,:2].min(2);a=area[C];m=xx[...,:2].min(-1);i=xx[...,2]; ss=[np.where((m>=mm)&(i>=30+ii),a[:,:,None],0.).max(1) for mm,ii in sc];raw,mod,heavy=ss;c=np.where(i>=30,m,-1e6).max(1).min(1)
    obj=np.column_stack((mod.min(1),heavy.min(1),raw.min(1),c,mod.mean(1),raw.mean(1)))
    vv=np.unique(obj,axis=0);f=nondominated(vv)
    norm=x[C,:2,:,:2].min((2,3,4)).sum(1)
    totals=area[C].sum(1).round(12);bb=np.array([totals,norm]).T
    b=max(range(len(C)),key=lambda j:(*bb[j],-j));p=max(range(len(C)),key=lambda j:(*obj[j],totals[j],-j)); assert any(np.array_equal(obj[p],r) for r in vv[f]);return C[b],C[p],dict(enumerated_sets=len(C),unique_objective_vectors=len(vv),pareto_vector_count=int(f.sum()),eligible_rows=int(ok.sum()),lex_winner_objectives=obj[p])
def compare_front(z,rec):
    for k,vv in z.items():assert np.allclose(vv,rec[k],atol=1e-10,rtol=0),k

def held5(x,I,rec):
    xx=x[I,:2].min(1);mm=xx[...,:2].min(-1);ii=xx[...,2]
    for m,i in sc:
        ok=(mm>=m)&(ii>=30+i);z=rec[f'{m}mV_{i}uA'];a=np.where(ok,area[I,None],0).max(0)
        assert np.array_equal(ok.sum(0),z['passing_counts_by_tape']) and z['covered_tapes']==ok.any(0).sum() and np.allclose(a,z['best_area_by_tape_pct'],atol=1e-12)
    assert rec['fixed_all_tape_primary_raw']==int((xx>=RAW).all((1,2)).sum())
    assert rec['old_strict_full_guard_count']==int(((x[I]>=ST).all((1,2,3))&(area[I]>=2.5-1e-12)).sum())
b,p,z=all5(v);doc=A['Task5'];compare_front(z,doc['development_front']);locks=json.loads((P/'PRIVATE_H5_SELECTION.json').read_text());assert np.array_equal(b,locks['baseline']) and np.array_equal(p,locks['pareto'])
pol=read('sram_pg_reserve_policy_20261226','PRIVATE_POLICY_LOCK.json');h=[6*j['cell']+j['area_index'] for j in pol['union']];res=np.array([h[j] for j in pol['memberships']['reserve']]);assert set(b)=={h[j] for j in pol['memberships']['max_area']};assert doc['held_archive_selected_slots_covered']==len(set(p)&set(h))==3;assert not doc['held_archive_policy_fully_observed'] and doc['held_archive'] is None
for name,I in [('baseline',b),('pareto',p),('manual_reserve',res)]:held5(v,I,doc['development'][name])
for t in range(4):
    bb,pp,z=all5(v[:,:,np.arange(4)!=t]);f=doc['retrospective_loto_H5f'][t];compare_front(z,f['train_front'])
    for name,I in [('baseline',bb),('pareto',pp)]:held5(v[:,:,t:t+1],I,f['held'][name])

# H4 same-bank reconstruction exclusively H4j.
d='logic_p99_headroom_ladder_20261226';ref=read(d,'PRIVATE_REFERENCE.json')['mc'];cs=['B_RBF','offset_RBF'];g=['priority','conservative'];a=['anchor','2.05','2.2','2.3','2.4','2.55'];L=np.zeros((4,12,2));D=L.copy();R=np.zeros((4,2));T=np.empty((4,2),object);rows=[read(d,f'PRIVATE_ARM_{i}_{j}.json') for i in g for j in a]
for t in range(4):
 for j,carrier in enumerate(cs):
    r=ref[carrier][t];R[t,j]=r['delay'];T[t,j]=r['tape']
    for i,row in enumerate(rows):
       r=row['mc'][carrier][t];L[t,i,j]=r['leak'];D[t,i,j]=r['delay'];assert r['tape']==T[t,j]
assert (T[:,0]==T[:,1]).all() and len(set(T[:,0]))==4 and np.isfinite(D).all() and np.isfinite(L).all();L=L.max(2);G=(100*(1-D/R[:,None,:])).min(2);F=[1,1.13*1.08,1/(.87*.92)];doc=A['Task4'];lock=json.loads((P/'PRIVATE_H4_LOTO_SELECTION.json').read_text())
for t in range(4):
 x=L[np.arange(4)!=t];y=G[np.arange(4)!=t];eligible=np.flatnonzero((x<=3).all(0));C=np.array([j for j in itertools.combinations(eligible,5) if any(i<6 for i in j) and any(i>=6 for i in j)])
 l=x[:,C].transpose(1,0,2);g=y[:,C].transpose(1,0,2);obj=[]
 for f in F[::-1]:
    ok=f*l<=3;best=np.where(ok,g,-1000.).max(2);obj.extend([ok.any(2).sum(1),best.min(1)])
 obj=np.column_stack((*obj,(3/l).max(2).min(1)));v2=np.unique(obj,axis=0);front=nondominated(v2)
 totals=y.mean(0)[C].sum(1);b=max(range(len(C)),key=lambda i:(totals[i],-i));p=max(range(len(C)),key=lambda i:(*obj[i],totals[i],-i));f=doc['folds'][t];compare_front(dict(enumerated_sets=len(C),unique_objective_vectors=len(v2),pareto_vector_count=int(front.sum()),eligible_rows=len(eligible),lex_winner_objectives=obj[p]),f['train_front']);assert np.array_equal(C[b],lock[t]['base']) and np.array_equal(C[p],lock[t]['pare'])
 for n,j in [('baseline',b),('pareto',p)]:
    for k,fac in zip(['raw','F1','F2'],F):
      o=fac*L[t,C[j]]<=3;st=f['held'][n][k];gg=G[t,C[j]][o];assert st['covered_tapes']==int(o.any()) and st['passing_counts_by_tape']==[int(o.sum())]
      assert (not len(gg) and st['worst_best_gain_pct'] is None) or (len(gg) and abs(gg.max()-st['worst_best_gain_pct'])<1e-9)
print(json.dumps({'verified_H5_development_records':360,'H5_exact_selected_set_binding':True,'H5_missing_held_rows':2,'H5_independent_full_held_scoring':False,'H5_LOTO_folds_verified':4,'H4_same_bank_rows':12,'H4_LOTO_folds_verified':4,'H4_locked_selected_set_binding':True,'H4_exact_held_math_verified':True,'no_new_model_calls':True},indent=2))
