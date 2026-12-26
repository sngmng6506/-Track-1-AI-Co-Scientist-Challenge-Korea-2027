"""Static independent nested-fidelity receipt/archived full-bank recount.
No model/helper import or simulation; no raw subset arrays retained in the audit,
so exact prefix status is checked arithmetically, not independently re-evaluated.
"""
import json,re
from pathlib import Path
import numpy as np
B=Path('track1_private');P=B/'sram_pareto_fidelity_audit_20261226';new=B/'sram_pareto_search_20261226';old=B/'sram_pg_reserve_policy_20261226';a=json.loads((P/'aggregate.json').read_text())
assert a['full_draws_per_call']==2000 and a['original_candidate_tape_pairs']==60
assert a['replay_helper_calls']==a['full_metric_vector_exact_matches']==a['full_tape_and_box_exit_exact_matches']==120
assert a['replayed_modeled_draw_memberships']==120*2000 and a['new_random_tapes']==0 and a['distinct_old_tape_banks']==2 and a['distinct_old_seed_tapes']==8
assert a['original_archives_unchanged'] and not a['adoption']
log=(P/'run.log').read_text();n=[int(x)for x in re.findall(r'VERIFIED_REPLAY_CALLS\s+(\d+)',log)];assert n==[20,40,60,80,100,120] and 'Traceback' not in log
primary=['full_geometry_residual','upper_marginal_nested_bc_p95_scenario'];assert a['paired_modes']==primary
thr=np.array([0.,0.,30.]); groups=['sobol','pareto','reserve']; count=0
H=json.loads((new/'PRIVATE_HOLDOUT.json').read_text());R=np.array(H['records'],dtype=object).reshape(10,3,4)
assert len(H['uni'])==10 and sorted(H['inds']['sobol']+H['inds']['pareto'])==list(range(10))
assert all(z['valid'] for z in H['records']);p=[H['modes'].index(m) for m in primary];tnew=np.array([r['tape'] for r in R.flat]).reshape(10,3,4);assert (tnew==tnew[0,0][None,None]).all()
v=np.array([r['metric'] for r in R.flat]).reshape(10,3,4,3)
vals={g:v[H['inds'][g]][:,p].transpose(0,2,1,3).reshape(20,2,3) for g in groups[:2]}
O=json.loads((old/'PRIVATE_POLICY_LOCK.json').read_text());rec=json.loads((old/'PRIVATE_panels.json').read_text());rr={};told={}
for r in rec:
    k=(r['union_slot'],r['mode'],r['seed_index']);assert k not in rr and r['valid'];rr[k]=r['metrics'];told.setdefault(r['seed_index'],set()).add(r['tape'])
assert len(rr)==84 and len(told)==4 and all(len(k)==1 for k in told.values())
assert len(set(tnew[0,0])|{next(iter(t))for t in told.values()})==8
vals['reserve']=np.array([[rr[i,m,j] for m in primary]for i in O['memberships']['reserve']for j in range(4)]);assert vals['reserve'].shape==(20,2,3)
assert all(np.isfinite(x).all() for x in vals.values())
fields=['n','full_positive','full_negative','subset_positive','tp','tn','fp','fn']

def eq(x,y):
    global count
    assert np.allclose(x,y,atol=1e-11,rtol=0),(x,y);count+=1

def confusion(c,N,pos):
    eq(c['n'],N);eq(c['full_positive'],pos);eq(c['full_negative'],N-pos)
    eq(c['tp']+c['fn'],pos);eq(c['tn']+c['fp'],N-pos);eq(c['tp']+c['fp'],c['subset_positive']);eq(c['tp']+c['tn']+c['fp']+c['fn'],N);eq(c['agreement'],(c['tp']+c['tn'])/N)
    for k,n,d in [('fp_rate_given_full_negative',c['fp'],N-pos),('fn_rate_given_full_positive',c['fn'],pos)]:
        if d==0:assert c[k] is None
        else:eq(c[k],n/d)

def verify_scope(g,data):
    n=len(data);full=data.min(1);positive=int((full>=thr).all(-1).sum());eq(g['candidate_tape_pairs'],n)
    for size in ['256','512','1024','2000']:
        z=g['prefix'][size];co=z['both_modes'];confusion(co,n,positive)
        for i,m in enumerate(primary):confusion(z['individual_modes'][m],n,int((data[:,i]>=thr).all(-1).sum()))
        fail=z['subset_component_failure_counts']; assert fail[0]==fail[2]==0;eq(fail[1],n-co['subset_positive'])
        ae=z['mean_abs_subset_minus_full_worst_mode_metrics'];bias=z['mean_subset_minus_full_worst_mode_metrics'];assert (np.array(ae)+1e-12>=np.abs(bias)).all()
        if size=='2000':
            assert co['fp']==co['fn']==0;eq(fail,(full<thr).sum(0));eq(ae,[0,0,0]);eq(bias,[0,0,0]);assert all(z['individual_modes'][m]['fp']==z['individual_modes'][m]['fn']==0 for m in primary)
    Bk=g['blocks256'];assert len(Bk['by_block'])==7 and Bk['by_block'][0]==g['prefix']['256']['both_modes']
    for z in Bk['by_block']:confusion(z,n,positive)
    allb=Bk['all_seven_blocks'];confusion(allb,n*7,positive*7)
    for k in fields:eq(allb[k],sum(z[k] for z in Bk['by_block']))
    fail=Bk['subset_component_failure_counts'];assert fail[0]==fail[2]==0;eq(fail[1],n*7-allb['subset_positive'])
    assert (np.array(Bk['mean_abs_subset_minus_full_worst_mode_metrics'])+1e-12>=np.abs(Bk['mean_subset_minus_full_worst_mode_metrics'])).all()
    return positive
ps={g:verify_scope(a['groups'][g],vals[g])for g in groups};ps['pooled']=verify_scope(a['pooled'],np.concatenate([vals[g] for g in groups]));assert ps==dict(sobol=0,pareto=0,reserve=13,pooled=13)
for size in ['256','512','1024','2000']:
    z=a['pooled']['prefix'][size];gs=[a['groups'][g]['prefix'][size] for g in groups]
    for k in fields:
        eq(z['both_modes'][k],sum(v['both_modes'][k]for v in gs))
        for m in primary:eq(z['individual_modes'][m][k],sum(v['individual_modes'][m][k]for v in gs))
    for k in ['mean_subset_minus_full_worst_mode_metrics','mean_abs_subset_minus_full_worst_mode_metrics']:eq(z[k],np.mean([v[k]for v in gs],0))
    eq(z['subset_component_failure_counts'],np.sum([v['subset_component_failure_counts']for v in gs],0))
z=a['pooled']['blocks256'];gs=[a['groups'][g]['blocks256']for g in groups]
for k in fields:
    eq(z['all_seven_blocks'][k],sum(v['all_seven_blocks'][k]for v in gs))
    for i in range(7):eq(z['by_block'][i][k],sum(v['by_block'][i][k]for v in gs))
for k in ['mean_subset_minus_full_worst_mode_metrics','mean_abs_subset_minus_full_worst_mode_metrics']:eq(z[k],np.mean([v[k]for v in gs],0))
eq(z['subset_component_failure_counts'],np.sum([v['subset_component_failure_counts']for v in gs],0))
P0=a['pooled']['prefix'];sizes=['256','512','1024'];fp=[P0[i]['both_modes']['fp'] for i in sizes];fn=[P0[i]['both_modes']['fn'] for i in sizes];wm=[P0[i]['mean_abs_subset_minus_full_worst_mode_metrics'][1]for i in sizes]
assert fp==[5,2,2] and fn==[1,1,2];assert np.allclose(wm,[11.537753132482795,4.865171228172476,2.5502867051594964],rtol=0,atol=1e-12)
assert 7*256==1792 and 2000-1792==208
print(json.dumps(dict(scope='static independent source/receipt and archived full-bank arithmetic; no subset arrays or new MC',aggregate_arithmetic_checks=count,archive_full_candidate_tape_pairs=60,paired_AVT_modes_verified=2,original_tape_banks_verified=2,distinct_existing_seed_tapes_verified=8,replay_progress_log_asserted_calls=120,source_and_receipt_claim_full_vector_and_tape_box_exact_matches=120,independently_regenerated_replay_vectors=False,full_reference_positive_counts=ps,fp_by_prefix=fp,fn_by_prefix=fn,wm6_mae_by_prefix_mV=wm,seven_nonoverlap_blocks_each_n=256,block_memberships=420,block_confusion_fp=z['all_seven_blocks']['fp'],block_confusion_fn=z['all_seven_blocks']['fn'],all_pooled_component_failures_wm6_only=True,subset_arrays_independently_verified=False,no_new_simulator_calls=True),indent=2))
