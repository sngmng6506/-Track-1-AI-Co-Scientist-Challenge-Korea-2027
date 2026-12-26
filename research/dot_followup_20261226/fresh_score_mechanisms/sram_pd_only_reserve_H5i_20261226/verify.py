"""Independent scalar recount of archived receipts, not a new simulation."""
import json
from pathlib import Path
from math import isclose
HERE=Path(__file__).resolve().parent; H=HERE.parent/'sram_pg_reserve_policy_20261226'
rd=lambda p:json.loads(Path(p).read_text())
prior=rd(H/'PRIVATE_panels.json')
binding=rd(HERE/'PRIVATE_BINDING.json')
raw=rd(HERE/'PRIVATE_STAGE1.json')
s=rd(HERE/'public_summary.json')
prior_index={(x['mode'],x['seed_index'],x['union_slot']):x for x in prior}
new_index={(x['mode'],x['seed_index'],x['slot']):x for x in raw}
assert len(prior_index)==len(prior)==84 and len(new_index)==len(raw)==60
assert s['calls']==len(raw)==60 and s['modeled_draws']==120000 and s['invalid']==0
primes=('full_geometry_residual','upper_marginal_nested_bc_p95_scenario')
allm=('kit_area',)+primes
slots=list(range(5));seeds=list(range(4));oldslot=binding['prior_membership']
assert len(set(oldslot))==5
thresholds=(0.,0.,30.);strict=(8.,8.,31.)
def get(stage,m,j,k):
    x=(prior_index[m,j,oldslot[k]] if stage==0 else new_index[m,j,k])
    assert x['valid']
    return x['metrics']
def good(x,t=thresholds):return all(v>=z for v,z in zip(x,t))
for m in allm:
    for j in seeds:
        for k in slots:
            assert prior_index[m,j,oldslot[k]]['tape']==new_index[m,j,k]['tape']
assert len({new_index[allm[0],j,0]['tape'] for j in seeds})==4
def prim_ok(stage,j,k):return all(good(get(stage,m,j,k)) for m in primes)
p=[[sum(prim_ok(stage,j,k) for k in slots) for j in seeds] for stage in range(2)]
assert p[0]==s['old']['joint_raw_counts'] and p[1]==s['new']['joint_raw_counts']
g=sum(not prim_ok(0,j,k) and prim_ok(1,j,k) for j in seeds for k in slots)
l=sum(prim_ok(0,j,k) and not prim_ok(1,j,k) for j in seeds for k in slots)
assert g==s['preferred_gains']==2 and l==s['preferred_losses']==0
for st,nm in ((0,'old'),(1,'new')):
    assert sum(all(prim_ok(st,j,k) for j in seeds) for k in slots)==s[nm]['joint_raw_all4_members']
    for m in allm:
        assert sum(good(get(st,m,j,k)) for j in seeds for k in slots)==s['modes'][m]['raw_'+nm+'_count']
        assert sum(good(get(st,m,j,k),strict) for j in seeds for k in slots)==s['modes'][m]['strict_'+nm+'_count']
        assert sum(all(good(get(st,m,j,k)) for j in seeds) for k in slots)==s['modes'][m]['raw_'+nm+'_all4']
    assert sum(all(good(get(st,m,j,k)) for m in allm for j in seeds) for k in slots)==s['all12_raw_'+nm]
    assert sum(all(good(get(st,m,j,k),strict) for m in allm for j in seeds) for k in slots)==s['all12_strict_circuit_'+nm]
    for rdmin in (30,31,32):
        ceil=min(max(min(get(st,m,j,k)[i] for i in range(2) for m in primes) for k in slots if all(get(st,m,j,k)[2]>=rdmin for m in primes)) for j in seeds)
        assert isclose(ceil,s['common_margin_loss_ceiling_mV'][str(rdmin)][nm],rel_tol=0,abs_tol=1e-12)
for m in allm:
    pairs=[[get(1,m,j,k)[i]-get(0,m,j,k)[i] for j in seeds for k in slots] for i in range(3)]
    for i,v in enumerate(pairs):
        assert isclose(sum(v)/len(v),s['modes'][m]['paired_metric_change_mean'][i],rel_tol=0,abs_tol=1e-12)
        assert min(v)==s['modes'][m]['paired_metric_change_min'][i] and max(v)==s['modes'][m]['paired_metric_change_max'][i]
delta=(s['common_margin_loss_ceiling_mV']['30']['new']-s['common_margin_loss_ceiling_mV']['30']['old'])
assert delta<2.0 and s['gate']=='HOLD_STOP' and s['old_full_guard_old']==s['old_full_guard_new']==0
receipt={'scope':'independent scalar recount, prior84/current60 exact index identities, common tapes and component/pass summaries checked; no new simulations; no raw information emitted','old_records':84,'new_records':60,'exact_same_tape_records':60,'modes':3,'seeds':4,'delta_margin_loss_ceiling_mV':delta,'recount':'PASS','stage1_gate':'HOLD_STOP','confirmation_calls':0}
(HERE/'verification_safe.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
