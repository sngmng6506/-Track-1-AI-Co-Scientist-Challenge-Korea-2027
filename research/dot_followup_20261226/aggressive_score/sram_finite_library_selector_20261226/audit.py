"""Exact dev-only finite Task5 portfolio enumeration, fresh conditional on material gate."""
import sys,itertools,json,time,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent
D=P/'sram_pg_intermediate_area_20261226';O=P/'sram_pg_provisional_portfolio_20261226';R=P/'sram_pg_reserve_policy_20261226';M=P/'sram_reviewer_mixed_portfolio_20261226'
KIT=Path('track1_in/extracted/2_참가자_스타터키트').resolve()
sys.path.insert(0,str(P/'sram_reserve_export_20261226'))
import export_locked_reserve as ex
S=ex.SAVINGS;MODES=ex.MODES;PRIMARY=MODES[1:];RAW=ex.RAW;STRICT=ex.STRICT
def check(x,m):ex.require(bool(x),m)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(dst,o):q=dst.with_suffix('.tmp');q.write_text(json.dumps(o,allow_nan=False,indent=2));q.replace(dst)
def dev_matrix():
    records=read(D/'PRIVATE_panels.json');data=np.empty((6,3,4,5,3));seen=set();tapes={}
    for r in records:
        k,j,c=MODES.index(r['mode']),r['seed_index'],r['cell']
        check((k,j,c) not in seen and 0<=j<4 and 0<=c<5 and r['complete'] and len(r['records'])==6,'development record malformed')
        seen.add((k,j,c))
        for a,z in enumerate(r['records']):
            check(z['valid'],'invalid old development record')
            data[a,k,j,c]=z['metrics'];t=tapes.setdefault(j,z['tape']);check(t==z['tape'],'common-tape mismatch')
    check(len(seen)==60 and np.isfinite(data).all() and len(set(tapes.values()))==4,'development complete')
    return data
def main():
    t=time.monotonic()
    counts,bound=ex.check_locks([P/'sram_nonlinear_mc',D,O,R],P)
    lock=read(M/'PRIVATE_POLICY_LOCK.json') # memberships only; no fresh M outcomes opened
    for p,s in lock['private_bindings'].items():check(sha(p)==s,'frozen selection source binding')
    before={str(p):sha(p)for p in (D/'PRIVATE_panels.json',M/'PRIVATE_POLICY_LOCK.json',Path(__file__),H/'LOCK.md')}
    spec=read(KIT/'data/spec.json');sys.path.insert(0,str(KIT))
    from mbcfet_kit.compact import DEV_KEYS,BOUNDS,CPP,S_SP,sram_area,process_ok
    check(tuple(DEV_KEYS)==ex.DEV_KEYS,'kit key contract')
    z=np.load(P/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False);g=z['geometry'].copy();base=z['widths'].copy();z.close()
    check(g.shape==(5,7) and base.shape==(5,5) and len({tuple(x)for x in g})==5,'original controls')
    bounds=np.array([BOUNDS[k]for k in DEV_KEYS]);check(np.all((g>=bounds[:,0])&(g<=bounds[:,1])),'geometry bounds')
    check(process_ok(dict(zip(DEV_KEYS,g.T))).all(),'process legality')
    ref=spec['reference_sram'];area0=sram_area(ref['W_PU'],ref['W_PD'],ref['W_PG'])
    width=np.repeat(base[None,:,:],len(S),axis=0)
    for a,s in enumerate(S[1:],1):
        width[a,:,0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*S_SP)*(1-s)-width[a,:,2]-1.5*S_SP
    lo,hi=BOUNDS['W'];check(np.all((width>=lo)&(width<=hi)),'width legality')
    area=sram_area(width[:,:,2],width[:,:,1],width[:,:,0]);check(np.allclose(1-area/area0,np.asarray(S)[:,None],atol=1e-12,rtol=0),'area mismatch')
    support=ex.independent_support(KIT,g,width)
    keys=[(a,c)for a in range(6)for c in range(5)]
    check(len({np.r_[g[c],width[a,c]].astype('<f8').tobytes()for a,c in keys})==30,'exact duplicate rows')
    dev=dev_matrix();raw=(dev>=RAW).all(-1);strict=(dev>=STRICT).all(-1)
    joint=raw[:,1:].all(1) # shape 6,4,5
    check(joint.shape==(6,4,5),'joint axis')
    hist=read(D/'public_summary.json')['conditions']
    for a,s in enumerate(S):check(int((joint[a].all(0)&support[a]).sum())==hist[str(s)]['supported_primary_raw_all8_cells'],'historical dev parity')
    mx,res,r=ex.replay_selection(dev,support,g);check(res==lock['policies']['reserve'],'reserve dev reconstruction mismatch')
    current=[(x['area_index'],x['cell'])for x in lock['policies']['mixed']]
    check(len(current)==5 and len(set(current))==5 and len({c for a,c in current})==4,'current identity')
    exact_fallback=[k for k in current if S[k[0]]==.0125];check(len(exact_fallback)==1,'fallback ambiguity')
    fallback=exact_fallback[0];check(support[fallback] and joint[fallback[0],:,fallback[1]].all(),'fallback invalid')
    elig=[(a,c)for a,c in keys if support[a,c] and joint[a,:,c].any()]
    def metric(rows):
        passing=np.column_stack([joint[a,:,c] for a,c in rows]);areas=np.array([100*S[a]for a,c in rows])
        best=np.array([float(areas[q].max())if q.any() else 0. for q in passing])
        return dict(best_area_pct=best.tolist(),passing_counts=passing.sum(1).astype(int).tolist(),any_feasible_tapes=int(passing.any(1).sum()),
                    worst_best_area_pct=float(best.min()),mean_best_area_pct=float(best.mean()),min_passing_slots=int(passing.sum(1).min()),
                    total_passing_slots=int(passing.sum()),geometry_groups=len({c for a,c in rows}),
                    old_strict_full_guard_count=sum(int(S[a]>=.025-1e-12 and strict[a,:,:,c].all())for a,c in rows))
    def obj(m):return (m['worst_best_area_pct'],m['mean_best_area_pct'],m['min_passing_slots'],m['total_passing_slots'],m['geometry_groups'])
    cm=metric(current);envelope=metric([k for k in keys if support[k]])
    feasible=0;best=None;bestrows=None
    for subset in itertools.combinations([k for k in elig if k!=fallback],4):
        rows=sorted([fallback,*subset])
        if len({c for a,c in rows})<4:continue
        if not any(S[a]<=.015 and c!=fallback[1] and joint[a,:,c].all()for a,c in rows):continue
        m=metric(rows)
        if m['any_feasible_tapes']!=4:continue
        feasible+=1
        if best is None or obj(m)>obj(best) or (obj(m)==obj(best) and rows<bestrows):best=m;bestrows=rows
    check(best is not None and feasible>0,'no admissible set')
    def passgate(m):
        return bool(m['any_feasible_tapes']>=cm['any_feasible_tapes'] and m['worst_best_area_pct']>=cm['worst_best_area_pct']-1e-12 and
                (m['worst_best_area_pct']-cm['worst_best_area_pct']>=.25-1e-12 or m['mean_best_area_pct']-cm['mean_best_area_pct']>=.25-1e-12))
    levels={str(round(100*s,6)):{'evaluated_rows':5,'supported_rows':int(support[a].sum()),
        'primary_raw_row_tape_passes':int(joint[a].sum()),'primary_raw_any_tape_rows':int(joint[a].any(0).sum()),
        'primary_raw_all4_rows':int(joint[a].all(0).sum()),'primary_tapes_any_row':int(joint[a].any(1).sum()),
        'upper_marginal_p95_raw_row_tape_passes':int(raw[a,MODES.index('upper_marginal_nested_bc_p95_scenario')].sum()),'naive_raw_row_tape_passes':int(raw[a,MODES.index('kit_area')].sum()),'old_strict_area_guard_rows':int((strict[a].all((0,1))&(s>=.025-1e-12)).sum())}for a,s in enumerate(S)}
    gate=passgate(best);uppergate=passgate(envelope)
    check(not gate or uppergate,'upper bound consistency')
    out=dict(scope='development-only finite common-bank portfolio optimization; no new candidate, model fit or actual scorer. Earlier 288 static sets constrained individual raw-all8 and one per geometry; current allows partial pass.',development_helper_calls=360,draws_per_existing_call=2000,development_tape_count=4,library_actual_rows=30,
        supported_rows=int(support.sum()),partial_or_full_individual_eligible_rows=len(elig),individual_all4_primary_rows=int((joint.all(1)&support).sum()),
        enumerated_admissible_five_sets=feasible,current_mixed=cm,best_admissible_development=best,unrestricted_full_library_upper_envelope=envelope,
        area_level_evidence=levels,material_worst_improvement_pp=float(best['worst_best_area_pct']-cm['worst_best_area_pct']),
        material_mean_improvement_pp=float(best['mean_best_area_pct']-cm['mean_best_area_pct']),unrestricted_mean_improvement_upper_pp=float(envelope['mean_best_area_pct']-cm['mean_best_area_pct']),
        material_dev_gate=gate,unrestricted_upper_bound_gate=uppergate,old_strict_unchanged=True,adopted=False,official_score_verified=False,
        previous_fresh_outcomes_read=False,new_eval_calls=0,wall_s=time.monotonic()-t)
    check(before=={str(p):sha(p)for p in (D/'PRIVATE_panels.json',M/'PRIVATE_POLICY_LOCK.json',Path(__file__),H/'LOCK.md')},'inputs mutated')
    if gate:
        # Only conditional live fresh phase; persist private chosen identities for isolated runner.
        atomic(H/'PRIVATE_FROZEN_SELECTION.json',dict(rows=bestrows,current=current,dev_gate=True,private_bindings=before))
        out['decision']='DEV_MATERIAL_GATE_PASSED_FRESH_REQUIRED'
    else:out['decision']='STOP_NO_MATERIAL_DEV_GAIN' if uppergate else 'STOP_UNRESTRICTED_LIBRARY_UPPER_BOUND_FAILS'
    atomic(H/'aggregate_public_safe.json',out);print(json.dumps(out,allow_nan=False,indent=2))
if __name__=='__main__':main()
