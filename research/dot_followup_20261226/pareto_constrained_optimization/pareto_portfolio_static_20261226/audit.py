#!/usr/bin/env python3
"""Read-only archive-based exhaustive portfolio comparison; no helper calls.
Private selection-lock JSON only when replay argument points to private directory.
No candidate IDs, coordinates, tape hashes or per-row metrics in stdout aggregate.
"""
from pathlib import Path
from itertools import combinations,product
import json,math,sys
import numpy as np
P=Path(sys.argv[1])
OUT=Path(sys.argv[2])
H5F="sram_pg_intermediate_area_20261226"
H5G="sram_pg_provisional_portfolio_20261226"
H5H="sram_pg_reserve_policy_20261226"
H4J="logic_p99_headroom_ladder_20261226"
MODES=("full_geometry_residual","upper_marginal_nested_bc_p95_scenario","kit_area")
CARRIERS=("B_RBF","offset_RBF")
A=np.array([2.5,1.25,1.5,1.75,2,2.25])
F=(1.,1.13*1.08,1/(.87*.92))
SCEN=((0,0),(4,1),(8,1))
RAW=np.array([0.,0.,30.])
STRICT=np.array([8.,8.,31.])
def read(d,n):return json.loads((P/d/n).read_text())
def nfloat(x):return float(x) if np.isfinite(x) else None
def close(a,b):return bool(np.allclose(a,b,atol=1e-9,rtol=0))
def freeze(name,x):
    f=OUT/name
    t=json.dumps(x,sort_keys=True,separators=(",",":"))+"\n"
    if f.exists():assert f.read_text()==t
    else:f.write_text(t)
def pareto(rows,vec):
    arr=np.asarray([vec[i] for i in range(len(rows))],float)
    u=np.unique(arr,axis=0)
    dom=np.zeros(len(u),bool)
    for i,v in enumerate(u):
        dom[i]=np.any((u>=v).all(axis=1)&(u>v).any(axis=1))
    front=u[~dom]
    i=max(range(len(rows)),key=lambda i:tuple(arr[i]))
    assert np.any((front==arr[i]).all(axis=1))
    # Check lex winner dominated by none of the actual candidate sets.
    assert not np.any((arr>=arr[i]).all(1)&(arr>arr[i]).any(1))
    return dict(enumerated_sets=len(rows),unique_objective_vectors=len(u),pareto_vector_count=len(front),pareto_objective_vectors=front.tolist(),lex_winner_objectives=arr[i].tolist()),tuple(arr[i])
def decode_h5f():
    rec=read(H5F,"PRIVATE_panels.json");s=read(H5F,"public_summary.json")
    assert len(rec)==60 and all(x["complete"] for x in rec)
    v=np.empty((30,3,4,3));seen=set();hashes={}
    for r in rec:
        m,t,c=MODES.index(r["mode"]),r["seed_index"],r["cell"]
        assert len(r["records"])==6
        for a,x in enumerate(r["records"]):
            assert x["valid"]
            k=(6*c+a,m,t)
            assert k not in seen
            seen.add(k);v[k]=x["metrics"]
            h=x["tape"]
            if t in hashes:assert hashes[t]==h
            else: hashes[t]=h
    assert len(seen)==360 and len(hashes)==len(set(hashes.values()))==4 and np.isfinite(v).all()
    for a,ar in enumerate(A):
        k=s["conditions"][str(ar/100)]; assert k["nominal_nn_supported"]==5
        good=(v[a::6,:2]>=RAW).all((1,2,3));assert int(good.sum())==k["supported_primary_raw_all8_cells"]
    return v,hashes
def eligible_h5(y):
    good=(y[:,:2]>=RAW).all((1,2,3))
    groups=[tuple(6*c+a for a in range(6) if good[6*c+a]) for c in range(5)]
    assert all(groups), "prespecified complete-five impossible"
    return list(product(*groups)),int(good.sum())
def h5_u(v,I):
    y=v[list(I)].min(axis=1) if v.shape[1]==2 else v[list(I),:2].min(axis=1)
    return y
def h5_obj(v,I,area):
    x=h5_u(v,I);ar=area[list(I)]
    margins=x[:,:,:2].min(2);curr=x[:,:,2]
    scores=[]
    for dm,di in SCEN:
        ok=(margins>=dm)&(curr>=30+di)
        scores.append(np.where(ok,ar[:,None],0).max(0))
    raw,mod,heavy=scores
    assert np.all((curr>=30).any(axis=0))
    ceiling=np.where(curr>=30,margins,-1e6).max(0).min()
    return (mod.min(),heavy.min(),raw.min(),ceiling,mod.mean(),raw.mean()),scores
def select_h5(v,area):
    sets,eligible=eligible_h5(v)
    V=[h5_obj(v,I,area)[0] for I in sets]
    key,win=pareto(sets,V)
    # Sets enumeration lex ensures first max on ties.
    pare=sets[max(range(len(sets)),key=lambda i:(*V[i],round(area[list(sets[i])].sum(),12)))]
    base=max(sets,key=lambda I:(round(area[list(I)].sum(),12),v[list(I),:2,:,:2].min((1,2,3)).sum()))
    assert h5_obj(v,pare,area)[0]==win
    key["eligible_rows"]=eligible
    return base,pare,key
def sum_h5(v,I,area):
    x=h5_u(v,I);ar=area[list(I)]
    m=x[:,:,:2].min(2);curr=x[:,:,2]
    result={}
    for dm,di in SCEN:
        ok=(m>=dm)&(curr>=30+di)
        score=np.where(ok,ar[:,None],0).max(0)
        result[f"{dm}mV_{di}uA"]={"covered_tapes":int(ok.any(0).sum()),"passing_counts_by_tape":ok.sum(0).tolist(),"best_area_by_tape_pct":score.tolist(),"worst_best_area_pct":float(score.min()),"mean_best_area_pct":float(score.mean())}
    strict=(v[list(I)]>=STRICT).all((1,2,3));all12raw=(v[list(I)]>=RAW).all((1,2,3))
    ceil=np.where(curr>=30,m,-np.inf).max(0).min()
    result.update(margin_ceiling_mV_at_read30=nfloat(ceil),selected_count=len(I),fixed_all_tape_primary_raw=int(((x>=RAW).all(2)).all(1).sum()),all_modes_tapes_raw_candidate_count=int(all12raw.sum()),old_strict_full_guard_count=int((strict&(ar>=2.5-1e-12)).sum()),area_histogram_pct={str(float(z)):int((ar==z).sum()) for z in sorted(set(ar))})
    return result
def h5_run():
    v,hashes=decode_h5f();area=np.tile(A,5);base,pare,front=select_h5(v,area)
    lock={"baseline":list(base),"pareto":list(pare)}
    freeze("PRIVATE_H5_SELECTION.json",lock)
    # Only now read held candidate list.
    hg=read(H5G,"PRIVATE_SELECTION_LOCK.json")["selection"]
    assert tuple(6*z["cell"]+z["area_index"] for z in hg)==base
    pol=read(H5H,"PRIVATE_POLICY_LOCK.json")
    hrows=[6*z["cell"]+z["area_index"] for z in pol["union"]]
    assert len(hrows)==len(set(hrows))
    assert {hrows[i] for i in pol["memberships"]["max_area"]}==set(base)
    reserve=tuple(hrows[i] for i in pol["memberships"]["reserve"])
    assert len(reserve)==5
    freeze("PRIVATE_H5_COMPARATOR.json",{"manual_reserve":list(reserve)})
    result={"development_front":front,
            "development":{n:sum_h5(v,I,area) for n,I in (("baseline",base),("pareto",pare),("manual_reserve",reserve))},
            "selected_overlap_with_baseline":len(set(base)&set(pare)),"selected_overlap_with_manual_reserve":len(set(reserve)&set(pare)),
            "held_archive_selected_slots_covered":len(set(pare)&set(hrows)),
            "held_archive_policy_fully_observed":set(pare)<=set(hrows)}
    if result["held_archive_policy_fully_observed"]:
        # Past held-bank rows only, not used for selection. Check exact tape separation.
        rr=read(H5H,"PRIVATE_panels.json");vv=np.empty((len(hrows),3,4,3));hs={};seen=set()
        for r in rr:
            k=(r["union_slot"],MODES.index(r["mode"]),r["seed_index"]);assert k not in seen and r["valid"];seen.add(k);vv[k]=r["metrics"]
            t=k[2]
            if t in hs:assert hs[t]==r["tape"]
            else:hs[t]=r["tape"]
        assert len(seen)==len(hrows)*12 and len(set(hs.values()))==4 and not set(hs.values())&set(hashes.values())
        hh=area[hrows];result["held_archive"]={n:sum_h5(vv,tuple(hrows.index(i) for i in I),hh) for n,I in (("baseline",base),("pareto",pare),("manual_reserve",reserve))}
        result["held_archive_tapes_verified_disjoint"]=True
    else:
        # No partial held score, LOTO diagnostic instead.
        result["held_archive"]=None
        result["retrospective_loto_H5f"]=[]
        for t in range(4):
            tr=[s for s in range(4) if s!=t];vb=v[:,:,tr]
            b,p,ff=select_h5(vb,area)
            result["retrospective_loto_H5f"].append(dict(train_front=ff,held={n:sum_h5(v[:,:,t:t+1],I,area) for n,I in (("baseline",b),("pareto",p))},selected_overlap=len(set(b)&set(p))))
    return result
def h4_bank():
    ref=read(H4J,"PRIVATE_REFERENCE.json")["mc"]
    refs=np.array([[ref[m][t]["delay"] for m in CARRIERS] for t in range(4)])
    rt=np.array([[ref[m][t]["tape"] for m in CARRIERS] for t in range(4)])
    rows=[read(H4J,f"PRIVATE_ARM_{g}_{a}.json") for g in ("priority","conservative") for a in ("anchor","2.05","2.2","2.3","2.4","2.55")]
    leak=np.array([[[r["mc"][m][t]["leak"] for m in CARRIERS] for r in rows] for t in range(4)])
    delay=np.array([[[r["mc"][m][t]["delay"] for m in CARRIERS] for r in rows] for t in range(4)])
    tapes=np.array([[[r["mc"][m][t]["tape"] for m in CARRIERS] for r in rows] for t in range(4)])
    assert (rt[:,0]==rt[:,1]).all() and len(set(rt[:,0]))==4 and (tapes==rt[:,None,:]).all()
    assert np.isfinite(leak).all() and np.isfinite(delay).all() and (leak>0).all() and (delay>0).all() and (refs>0).all()
    # Old strict qmc guard must remain separate and false for every reviewed arm.
    assert all(not r["summary"]["qmc"]["caps"]["stress"]["all_cap_and_speed_and_support"] for r in rows)
    # No H4k outcomes read or merged.
    return leak.max(2),(100*(1-delay/refs[:,None,:])).min(2)
def h4_obj(L,G,I):
    l,g=L[:,I],G[:,I]
    by=[]
    for f in F[::-1]:
        ok=f*l<=3;best=np.where(ok,g,-1000).max(1)
        by.extend([ok.any(1).sum(),best.min()])
    return (*by,(3/l).max(1).min())
def select_h4(L,G):
    elig=np.flatnonzero((L<=3).all(0)).tolist()
    sets=[I for I in combinations(elig,5) if any(c<6 for c in I) and any(c>=6 for c in I)]
    assert sets
    V=[h4_obj(L,G,I) for I in sets]
    front,win=pareto(sets,V);front["eligible_rows"]=len(elig)
    mean=G.mean(0)
    pare=sets[max(range(len(sets)),key=lambda i:(*V[i],sum(mean[j] for j in sets[i])))]
    base=max(sets,key=lambda I:sum(mean[j] for j in I))
    assert h4_obj(L,G,pare)==win
    return base,pare,front
def sum_h4(L,G,I):
    l,g=L[:,I],G[:,I]
    result={}
    for n,f in zip(("raw","F1","F2"),F):
        ok=f*l<=3;best=np.where(ok,g,-np.inf).max(1)
        result[n]={"covered_tapes":int(ok.any(1).sum()),"passing_counts_by_tape":ok.sum(1).tolist(),"best_relative_gain_pct_by_tape":[nfloat(z) for z in best],"worst_best_gain_pct":nfloat(best.min())}
    result["common_factor_headroom"]=float((3/l).max(1).min())
    result["old_strict_full_guard_count"]=0
    return result
def h4_run():
    L,G=h4_bank()
    out={"retrospective_loto_only":True,"H4k_not_combined":True,"H4k_rows_only_five":True,"folds":[]}
    locks=[]
    for t in range(4):
        tr=[s for s in range(4) if s!=t];b,p,front=select_h4(L[tr],G[tr])
        locks.append({"base":list(b),"pare":list(p)})
        out["folds"].append(dict(train_front=front,held={n:sum_h4(L[t:t+1],G[t:t+1],I) for n,I in (("baseline",b),("pareto",p))},selected_overlap=len(set(b)&set(p))))
    freeze("PRIVATE_H4_LOTO_SELECTION.json",locks)
    out["retrospective_pooled_diagnostics"]={}
    for n in ("baseline","pareto"):
        row={}
        for case in ("raw","F1","F2"):
            best=[x["held"][n][case]["best_relative_gain_pct_by_tape"][0] for x in out["folds"]]
            valid=[x for x in best if x is not None]
            row[case]={"covered_tapes":len(valid),"worst_gain_if_all_four_pass":min(valid) if len(valid)==4 else None,
                       "conditional_gain_mean_among_covered_tapes":float(np.mean(valid)) if valid else None}
        out["retrospective_pooled_diagnostics"][n]=row
    return out
if __name__=="__main__":
    out={"scope":"Static archived modeled metrics only; original old guard unchanged, no official scores or actual physical claim; held tape disjointness in H5 where complete; H4 retrospective LOTO only","model_calls":0,"training":0,"adoption":False,"Task5":h5_run(),"Task4":h4_run()}
    print(json.dumps(out,indent=2,allow_nan=False))
