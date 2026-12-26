"""Read-only frozen Task5 paired-bank robustness stress, no model call."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent
F=P/'sram_reviewer_mixed_portfolio_20261226';A=P/'sram_pg_reserve_policy_20261226';E=P/'sram_reviewer_mixed_export_20261226'/'OWNER_ONLY_NOT_SUBMISSION'
MODES=('kit_area','full_geometry_residual','upper_marginal_nested_bc_p95_scenario');PRIMARY=MODES[1:]
MLOSS=(0.,1.,2.,4.,6.);ILOSS=(0.,1.,2.);RAW=np.array([0.,0.,30.]);STRICT=np.array([8.,8.,31.])
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(x,m): 
    if not bool(x):raise ValueError(m)
def atomic(p,o):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(o,allow_nan=False,indent=2));q.replace(p)
def matrix(records,modes,K):
    check(len(records)==len(modes)*4*K,'record cardinality')
    v=np.empty((len(modes),4,K,3));seen=set();tapes={}
    for r in records:
        i,j,k=modes.index(r['mode']),r['seed_index'],r['union_slot'];z=(i,j,k)
        check(z not in seen and r['valid'] and 0<=j<4 and 0<=k<K and 0<=r['box_exit']<=2000,'invalid/duplicate record')
        v[z]=r['metrics'];seen.add(z);t=tapes.setdefault(j,r['tape']);check(t==r['tape'],'paired tape mismatch')
    check(len(seen)==len(records) and np.isfinite(v).all() and len(set(tapes.values()))==4,'panel invalid')
    return v
def stats(x):
    v=np.asarray(x,float);check(v.size and np.isfinite(v).all(),'invalid slack')
    return dict(min=float(v.min()),median=float(np.median(v)),mean=float(v.mean()),max=float(v.max()))
def pass_summary(mask,areas):
    best=np.array([max(areas[t]) if t.any() else 0. for t in mask])
    return dict(passing_counts=mask.sum(1).astype(int).tolist(),best_area_pct=best.tolist(),any_feasible_tapes=int((best>0).sum()),
        mean_best_area_pct=float(best.mean()),worst_best_area_pct=float(best.min()),fixed_rows_all4=int(mask.all(0).sum()))
def view(v,modes,rows,mem):
    area=100*np.array([z['saving'] for z in rows]);cells=np.array([z['cell'] for z in rows])
    check(np.all(area<2.5-1e-12),'unexpected old strict admissible area')
    pi=[modes.index(x)for x in PRIMARY];vals=v[pi];margin=vals[...,:2].min((0,3));cur=(vals[...,2]-30).min(0)
    # Check equivalent joint-min thresholds against explicit paired mode subtraction.
    grid={};slack={};strict={};naive={}
    for name,I in mem.items():
        ar=area[I];groups=cells[I];m=margin[:,I];c=cur[:,I]
        check(len(I)==5 and len(set(groups))==(4 if name=='mixed' else 5),'geometry/row count')
        sr=vals[:,:,I,:];strict[name]=pass_summary((sr>=STRICT).all(-1).all(0),ar)
        if 'kit_area'in modes:naive[name]=pass_summary((v[modes.index('kit_area')][:,I,:]>=RAW).all(-1),ar)
        sg={'geometry_groups':len(set(groups)),
            'joint_min_margin_mV_all_candidate_tapes':stats(m),'joint_min_read_slack_uA_all_candidate_tapes':stats(c),
            'worst_all4_margin_mV_by_fixed_row_summary':stats(m.min(0)),'worst_all4_read_slack_uA_by_fixed_row_summary':stats(c.min(0)),
            'area_levels':{},'margin_capacity_at_read_loss_uA':{}}
        for a in sorted(set(ar)):
            q=np.isclose(ar,a,rtol=0,atol=1e-12)
            sg['area_levels'][str(round(a,6))]={'slots':int(q.sum()),'worst_across_modes_tapes_margin_mV':stats(m[:,q].min(0)),'worst_across_modes_tapes_read_slack_uA':stats(c[:,q].min(0))}
        for b in ILOSS:
            cap=[float(np.max(m[t,c[t]>=b])) if np.any(c[t]>=b) else None for t in range(4)]
            sg['margin_capacity_at_read_loss_uA'][str(b)]={'per_tape_max_joint_margin_mV_among_read_eligible_rows':cap,'worst_tape_capacity_mV':min(cap) if all(x is not None for x in cap) else None}
        slack[name]=sg
        grid[name]={}
        for a in MLOSS:
            for b in ILOSS:
                flag=(m>=a)&(c>=b);explicit=(sr-np.array([a,a,b])>=RAW).all(-1).all(0)
                check(np.array_equal(flag,explicit),'joint-min vs explicit threshold mismatch')
                base=pass_summary(flag,ar)
                loo=[]
                for grp in sorted(set(groups)):
                    keep=groups!=grp;check(keep.any(),'empty LOO')
                    loo.append(pass_summary(flag[:,keep],ar[keep]))
                base['leave_one_geometry_out']={'removals':len(loo),'worst_any_feasible_tapes_over_removals':min(x['any_feasible_tapes'] for x in loo),
                    'worst_mean_best_area_pct_over_removals':min(x['mean_best_area_pct']for x in loo),
                    'worst_worst_best_area_pct_over_removals':min(x['worst_best_area_pct']for x in loo),
                    'per_tape_worst_best_area_pct_over_removals':np.min(np.array([x['best_area_pct']for x in loo]),axis=0).tolist()}
                grid[name][f'{a:g}mV_{b:g}uA']=base
    pair={}
    for k in grid['mixed']:
        a=np.array(grid['reserve'][k]['best_area_pct']);b=np.array(grid['mixed'][k]['best_area_pct'])
        pair[k]=dict(mean_difference_pct=float((b-a).mean()),worst_difference_pct=float(b.min()-a.min()),mixed_wins_tapes=int((b>a).sum()),mixed_loses_tapes=int((b<a).sum()),
            reserve_positive_mixed_zero=int(((a>0)&(b==0)).sum()),reserve_zero_mixed_positive=int(((a==0)&(b>0)).sum()))
    return dict(grids=grid,paired=pair,joint_min_slack=slack,unperturbed_old_strict_circuit_diagnostic=strict,archived_naive_mode_raw=naive,old_full_strict_guard_pass_count=0)
def main():
    fl=read(F/'PRIVATE_POLICY_LOCK.json');al=read(A/'PRIVATE_POLICY_LOCK.json')
    receipt=read(E/'PRIVATE_REVIEWER_MIXED_BINDING_NOT_SUBMISSION.json')
    check(receipt['csv_sha256']==sha(E/'PRIVATE_REVIEWER_MIXED_task5_sram_NOT_SUBMISSION.csv'),'owner csv identity')
    referenced=receipt['private_source_digests']
    for f in (F/'PRIVATE_POLICY_LOCK.json',F/'PRIVATE_fresh_panels.json',F/'public_summary.json',F/'audit.py',F/'LOCK.md'):
        check(referenced[str(f.relative_to(P))]==sha(f),'owner receipt source binding')
    for p,s in fl['private_bindings'].items():check(sha(p)==s,'original fresh binding')
    check(len(fl['rows'])==6 and len(al['union'])==7,'union shape')
    # Map older exact row dictionaries to same two frozen policies, no selection.
    am={k:[al['union'].index(z)for z in policy] for k,policy in fl['policies'].items()}
    check(len(set(am['reserve']))==len(set(am['mixed']))==5,'old exact rows')
    check(fl['policies']['reserve']==al['policies']['reserve'],'reserve identity')
    fresh=matrix(read(F/'PRIVATE_fresh_panels.json'),PRIMARY,6);arch=matrix(read(A/'PRIVATE_panels.json'),MODES,7)
    for i,(u,meta) in enumerate(zip(fl['memberships']['mixed'],receipt['rows']),1):
        check(meta['rank']==i and meta['exact_locked_union_slot']==u,'receipt membership')
        check(len(meta['existing_primary_mode_seed_records'])==8,'receipt count')
        for j,r in enumerate(meta['existing_primary_mode_seed_records']):
            ix,sd=divmod(j,4);vv=fresh[ix,sd,u]
            check(r['model']==PRIMARY[ix] and r['seed']==fl['seeds'][sd] and np.array_equal(vv,np.array([r['RM6_mV'],r['WM6_mV'],r['median_Iread_uA']])),'receipt metric lineage')
    fv=view(fresh,PRIMARY,fl['rows'],fl['memberships']);av=view(arch,MODES,al['union'],am)
    old=read(F/'public_summary.json')
    for k in ('reserve','mixed'):
        b=fv['grids'][k]['0mV_0uA'];a=av['grids'][k]['0mV_0uA']
        for x in ('best_area_pct','passing_counts','any_feasible_tapes'):
            check(b[x]==old['policies'][k]['primary_joint_raw'][x] and a[x]==old['archive']['policies'][k]['primary_joint_raw'][x],'baseline aggregate parity')
    out=dict(scope='Read-only hypothetical simultaneous absolute margin/current loss sensitivity; existing model helper outputs, not actual scorer/confidence. No new calls.',
        margin_loss_mV=list(MLOSS),read_loss_uA=list(ILOSS),fixed_schemes=2,fresh_records=48,archived_records=84,
        receipt_rows_verified=5,receipt_primary_records_verified=40,new_simulation_calls=0,
        old_full_strict_guard_unchanged=True,naive_fresh_evaluated=False,fresh=fv,archive=av,adopted=False,submission_ready=False,official_score_verified=False)
    atomic(H/'aggregate_public_safe.json',out)
    print('COMPLETE fixed loss combinations per bank/policy',len(MLOSS)*len(ILOSS),'source records',48+84,'new calls 0')
if __name__=='__main__':main()
