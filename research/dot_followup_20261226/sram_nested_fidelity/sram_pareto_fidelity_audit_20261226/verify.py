"""Independent scalar arithmetic check on public-safe aggregate; no helper calls."""
import json, math
from pathlib import Path
here=Path(__file__).resolve().parent
A=json.loads((here/'aggregate.json').read_text())
groups=list(A['groups'].values());pooled=A['pooled'];count=0
def ck(b):
    global count
    assert b
    count+=1
def close(x,y):return math.isclose(x,y,rel_tol=1e-13,abs_tol=1e-13)
def check_conf(d,ds=None):
    ck(d['n']==sum(d[k] for k in ('tp','tn','fp','fn')))
    ck(d['full_positive']==d['tp']+d['fn'])
    ck(d['full_negative']==d['tn']+d['fp'])
    ck(d['subset_positive']==d['tp']+d['fp'])
    ck(close(d['agreement'],(d['tp']+d['tn'])/d['n']))
    for k,den in [('fp','full_negative'),('fn','full_positive')]:
        v=d[k+'_rate_given_'+den]
        ck((v is None) if d[den]==0 else close(v,d[k]/d[den]))
    if ds:
        for k in ('n','full_positive','full_negative','subset_positive','tp','tn','fp','fn'):
            ck(d[k]==sum(z[k] for z in ds))
def check_agg(p,ps,key,n):
    ck(len(p[key])==3)
    for j in range(3):ck(close(p[key][j],sum(v[key][j]*t for v,t in zip(ps,n))/sum(n)))
keys=('mean_subset_minus_full_worst_mode_metrics','mean_abs_subset_minus_full_worst_mode_metrics')
modes=A['paired_modes']
for k in ('256','512','1024','2000'):
    p=pooled['prefix'][k];ps=[g['prefix'][k] for g in groups]
    for z in [p,*ps]:
        check_conf(z['both_modes'])
        for m in modes:check_conf(z['individual_modes'][m])
        ck(z['subset_component_failure_counts'][0]==z['subset_component_failure_counts'][2]==0)
        ck(z['subset_component_failure_counts'][1]==z['both_modes']['n']-z['both_modes']['subset_positive'])
    check_conf(p['both_modes'],[g['both_modes'] for g in ps])
    for m in modes:check_conf(p['individual_modes'][m],[g['individual_modes'][m] for g in ps])
    for key in keys:check_agg(p,ps,key,[g['both_modes']['n'] for g in ps])
    for j in range(3):ck(p['subset_component_failure_counts'][j]==sum(g['subset_component_failure_counts'][j] for g in ps))
    if k=='2000':
        ck(p['both_modes']['agreement']==1.)
        ck(p['both_modes']['full_positive']==13 and p['both_modes']['full_negative']==47)
        ck(all(all(v==0 for v in p[key]) for key in keys))
p=pooled['blocks256'];ps=[g['blocks256'] for g in groups]
for z in [p,*ps]:
    check_conf(z['all_seven_blocks'],z['by_block'])
    for b in z['by_block']:check_conf(b)
    ck(z['subset_component_failure_counts'][0]==z['subset_component_failure_counts'][2]==0)
    ck(z['subset_component_failure_counts'][1]==z['all_seven_blocks']['n']-z['all_seven_blocks']['subset_positive'])
check_conf(p['all_seven_blocks'],[g['all_seven_blocks'] for g in ps])
for i in range(7):check_conf(p['by_block'][i],[g['by_block'][i] for g in ps])
for key in keys:check_agg(p,ps,key,[g['all_seven_blocks']['n'] for g in ps])
for j in range(3):ck(p['subset_component_failure_counts'][j]==sum(g['subset_component_failure_counts'][j] for g in ps))
for g in [pooled,*groups]:ck(g['blocks256']['by_block'][0]==g['prefix']['256']['both_modes'])
ck(A['replay_helper_calls']==A['full_metric_vector_exact_matches']==A['full_tape_and_box_exit_exact_matches']==120)
ck(A['original_archives_unchanged'] and A['original_candidate_tape_pairs']==60 and A['new_random_tapes']==0)
print(json.dumps({'independent_scalar_arithmetic_checks_passed':count,'verification':'PASS','helper_calls':0,'new_random_tapes':0},indent=2))
