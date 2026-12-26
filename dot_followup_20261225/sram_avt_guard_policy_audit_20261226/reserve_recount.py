"""Independent read-only reserve-vs-max final fixed policy selection, dedup and panel recount."""
from pathlib import Path
import json,numpy as np
from intermediate_recount import B,K,S,MODES,RAW,STRICT,check_geometry,tapehash,sha
P=B/'sram_pg_intermediate_area_20261226';Q=B/'sram_pg_provisional_portfolio_20261226';D=B/'sram_pg_reserve_policy_20261226';SEEDS=(2026122635,2026122636,2026122637,2026122638)
def select(spec):
    supp=check_geometry(spec);v=np.empty((6,3,4,5,3));ct=np.zeros((6,3,4,5),int)
    for row in json.load(open(P/'PRIVATE_panels.json')):
        j=MODES.index(row['mode']);k=row['seed_index'];c=row['cell'];assert row['complete']
        for a,z in enumerate(row['records']):assert z['valid'];v[a,j,k,c]=z['metrics'];ct[a,j,k,c]+=1
    assert (ct==1).all()
    raw=(v>=RAW).all(-1)[:,1:].all((1,2));lock=json.load(open(D/'PRIVATE_POLICY_LOCK.json'));prior=json.load(open(Q/'PRIVATE_SELECTION_LOCK.json'));assert lock['development_record_hash']==sha(P/'PRIVATE_panels.json') and lock['prior_max_area_shortlist_hash']==sha(Q/'PRIVATE_SELECTION_LOCK.json') and tuple(lock['fresh_seeds'])==SEEDS
    with np.load(B/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False) as f:X=f['geometry']
    assert len(np.unique(X,axis=0))==5 and all(supp.ravel())
    def obj(a,c):return {'area_index':a,'cell':c,'saving':S[a],'minimum_primary_margin_mV':float(v[a,1:,:,c,:2].min())}
    maxs=[sorted([obj(a,c) for a in range(6) if raw[a,c] and supp[a,c]],key=lambda q:(-q['saving'],-q['minimum_primary_margin_mV'],q['cell'],q['area_index']))[0] for c in range(5)];assert maxs==prior['selection']==lock['policies']['max_area']
    reserve=[];used=set()
    for a in (1,2):
        opts=[obj(a,c) for c in range(5) if c not in used and raw[a,c] and supp[a,c]];assert opts;z=sorted(opts,key=lambda q:(-q['minimum_primary_margin_mV'],q['cell'],q['area_index']))[0];reserve.append(z);used.add(z['cell'])
    reserve+=[z for z in maxs if z['cell'] not in used];assert reserve==lock['policies']['reserve']
    # Five seven-knob vectors exactly distinct; exact PG width strictly monotone by area at each fixed geometry.
    # Thus (old cell, area index) is a unique full nominal design key here, without exporting private values.
    union=[];lookup={};mem={}
    for policy,rr in [('max_area',maxs),('reserve',reserve)]:
        mem[policy]=[]
        for z in rr:
            k=(z['cell'],z['area_index']);
            if k not in lookup:lookup[k]=len(union);union.append(z)
            mem[policy].append(lookup[k])
        assert len({z['cell'] for z in rr})==5
    assert lock['union']==union and lock['memberships']==mem and len(union)<=10
    return union,mem

def main():
    spec=json.load(open(K/'spec.json'));union,mem=select(spec);out=json.load(open(D/'public_summary.json'));assert not out['invalid_calls'] and not out['adoption'] and tuple(out['fresh_seeds'])==SEEDS
    area=100*np.array([z['saving'] for z in union]);n=len(union);overlap=len(set(mem['max_area'])&set(mem['reserve']));assert out['union_rows']==n and out['policy_overlap_rows']==overlap
    limits=[line.split(maxsplit=1) for line in (D/'INPUT_LOCK.sha256').read_text().splitlines()];assert all(sha(D/f)==h for h,f in limits)
    # Old failed confirmation file must not be a locked selection input.
    assert not any('sram_pg_provisional_portfolio_20261226/PRIVATE_panels.json' in f or 'sram_pg_provisional_portfolio_20261226/public_summary.json' in f for _,f in limits)
    assert sha(D/'reserve_policy.py')==out['source_sha256'] and sha(D/'LOCK.md')==out['lock_sha256']
    prev=list(json.load(open(P/'public_summary.json'))['fresh_seeds'])+list(json.load(open(Q/'PRIVATE_SELECTION_LOCK.json'))['fresh_seeds'])
    assert not set(SEEDS)&set(prev)
    tape=[tapehash(spec,s) for s in SEEDS];assert len(set(tape))==4
    rows=json.load(open(D/'PRIVATE_panels.json'));ct=np.zeros((3,4,n),int);v=np.empty((3,4,n,3))
    for z in rows:
        j=MODES.index(z['mode']);k=z['seed_index'];i=z['union_slot'];assert z['valid'] and np.isfinite(z['metrics']).all() and z['tape']==tape[k] and 0<=z['box_exit']<=2000;v[j,k,i]=z['metrics'];ct[j,k,i]+=1
    assert (ct==1).all() and len(rows)==n*12==out['calls'] and out['modeled_draws']==n*12*2000
    raw=(v>=RAW).all(-1);strict=(v>=STRICT).all(-1)
    def stats(z,ar):
        best=[float(ar[x].max()) if x.any() else 0. for x in z]
        return {'passing_counts':[int(x.sum()) for x in z],'best_area_pct':best,'any_feasible_tapes':int(z.any(1).sum()),'zero_feasible_tapes':int((~z.any(1)).sum()),'worst_best_area_pct':min(best),'mean_best_area_pct':float(np.mean(best)),'fixed_cells_all_four':int(z.all(0).sum())}
    policies={}
    for k,I in mem.items():
        ar=area[I];r=raw[:,:,I];s=strict[:,:,I];pr=r[1:].all(0);st=s[1:].all(0);araw=r.all((0,1));astr=s.all((0,1));p={'selected_count':len(I),'area_histogram_pct':{str(round(float(a),6)):int((ar==a).sum()) for a in sorted(set(ar))},'by_model':{m:{'raw':stats(r[j],ar),'strict_circuit':stats(s[j],ar)} for j,m in enumerate(MODES)},'primary_joint_raw':stats(pr,ar),'primary_joint_strict_circuit':stats(st,ar),'primary_raw_all8':int(pr.all(0).sum()),'all12_raw_count':int(araw.sum()),'all12_strict_circuit_count':int(astr.sum()),'old_strict_full_guard_count':int((astr&(ar>=2.5-1e-12)).sum())};assert p==out['policies'][k];policies[k]=p
    a=np.array(policies['max_area']['primary_joint_raw']['best_area_pct']);b=np.array(policies['reserve']['primary_joint_raw']['best_area_pct']);converted=int(((a==0)&(b>0)).sum());lost=int(((a>0)&(b==0)).sum());meaningful=converted>0 and lost==0 and (b>0).sum()>(a>0).sum();r={'reserve_minus_max_area_pct':(b-a).tolist(),'formerly_zero_converted':converted,'formerly_positive_lost':lost,'meaningful_reliability_distinction':bool(meaningful)};assert r==out['paired_primary']
    gate='MODEL_ONLY_RESERVE_DISTINCTION_STOP' if meaningful else 'HOLD_NO_DISTINCTION_STOP';assert gate==out['gate']
    return {'scope':'Independent read-only fixed reserve-vs-max policy selection from original development only, dedup, paired fresh RNG digests and complete panel recount; no new model/helper execution or private values','prior_max_area_unchanged':True,'development_only_identity_selection':True,'unique_union_rows':n,'policy_overlap_rows':overlap,'input_locks_match':len(limits),'all_panel_slots_exactly_once':True,'all_rng_hashes_independently_match':True,'calls':len(rows),'modeled_draws':len(rows)*2000,'policies':policies,'paired_primary':r,'gate':gate,'adoption':False}
if __name__=='__main__':print(json.dumps(main(),indent=2,allow_nan=False))
