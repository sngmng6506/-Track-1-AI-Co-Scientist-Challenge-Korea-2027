"""Audit prelocked WAC transfer gates from reported aggregate only. No raw rows."""
import argparse, hashlib, json, statistics
from pathlib import Path
COMP=('direct_CP','direct_cubic','direct_RBF')
NOISE=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
MEANS=('ion_mare','ioff_log_mae')
TAILS=('Ion_p95_abs_log','Ioff_p95_abs_log','Ioff_p95_optimistic_log')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(folder):
    P=Path(folder);d=json.loads((P/'aggregate.json').read_text())
    assert d['lock_sha256']==sha(P/'LOCK.md') and d['code_sha256']==sha(P/'run_locked.py')
    cells=d['cells'];gates=d['gates'];groups=d['groups']
    names=[f'{p}_{x}'for p in 'np' for x in ('low','high','random','random_new')]
    assert set(cells)==set(names)
    mean_pass=tail_pass=legacy_pass=secondary_pass=cell_comp_pass=0
    mean_fail={k:[]for k in MEANS};tail_fail={k:[]for k in TAILS}
    group_pass={};groups_out={}
    post={k:{'unequal':0,'nonzero_depth':0,'changed':0,'max_relative_change':0.}for k in ('Rs','Cside')}
    max_prior=0.;max_zero=0.;max_cint=0.
    for p,q in d['nominal_checks'].items():
        assert q['checkpoint_loaded_source_checked']
        for k,v in q['allocation'].items():
            assert v['immutable_total_bitwise_preserved'] and v['max_abs_relative_sum_error']<=1e-15 and v['refinalize_max_rel_sum_error']<=1e-15
        z=max(q['zero_depth_compatibility'].values())
        assert z<=1e-13
        max_zero=max(max_zero,z)
        s=d['input_only_fold_support'][p]
        assert s['nominal_WAC_ID_overlap']==s['nominal_WAC_geometry_overlap']==0
    for cell,v in cells.items():
        assert (v['train'],v['held'])==(640,160)
        max_cint=max(max_cint,v['Cint_log_diff_max_abs'])
        for k,x in v['old_archive_parity'].items():
            assert x<=(1e-13 if k.startswith(('A_','legacy_')) else 1e-10)
            max_prior=max(max_prior,x)
        a,b,l=[v['legacy_7_metrics'][m]for m in ('A','B','legacy')]
        ea,eb=[v['direct_endpoint_metrics'][m]for m in ('A','B')]
        g1={k:b[k]<=a[k]+1e-12 for k in MEANS}
        g1t={k:eb[k]<=ea[k]+1e-12 for k in TAILS}
        g2l={k:b[k]<=(.95 if k=='ioff_log_mae' else 1.05)*l[k]for k in b}
        g2a={k:b[k]<=1.05*a[k]for k in NOISE}
        g3={m:{k:eb[k]<=1.05*v['direct_endpoint_metrics'][m][k]for k in ('Ion_MARE','Ioff_log_MAE')}for m in COMP}
        assert g1==v['G1_cell_means'] and g1t==v['G1_cell_tails'] and g2l==v['G2_legacy_guards'] and g2a==v['G2_fixed_A_secondary_guard'] and g3==v['G3_direct_comparator_per_cell']
        mean_pass+=sum(g1.values());tail_pass+=sum(g1t.values());legacy_pass+=sum(g2l.values());secondary_pass+=sum(g2a.values());cell_comp_pass+=sum(sum(q.values())for q in g3.values())
        for k,x in g1.items():
            if not x:mean_fail[k].append(cell)
        for k,x in g1t.items():
            if not x:tail_fail[k].append(cell)
        for k,q in v['parasitic_change_accounting'].items():
            p=post[k];p['unequal']+=q['unequal_multiplier_memberships'];p['nonzero_depth']+=q['held_nonzero_depth_memberships'];p['changed']+=q['post_depth_relative_change_gt1e_12_count'];p['max_relative_change']=max(p['max_relative_change'],q['post_depth_max_abs_rel_change'])
    groupset={'depth4':[x for x in names if x.endswith(('_low','_high'))],'hash4':[x for x in names if x.endswith(('_random','_random_new'))],'n_depth2':['n_low','n_high'],'p_depth2':['p_low','p_high']}
    comp_pass=0
    for label,ns in groupset.items():
        a=statistics.mean(cells[x]['legacy_7_metrics']['A']['ion_mare']for x in ns)
        b=statistics.mean(cells[x]['legacy_7_metrics']['B']['ion_mare']for x in ns)
        g=1-b/a;group_pass[label]=g>=.05
        assert abs(g-groups[label]['Ion_MARE_reduction_vs_A'])<1e-12 and group_pass[label]==groups[label]['Ion_5pct_reduction_gate']
        ep={m:{k:statistics.mean(cells[x]['direct_endpoint_metrics'][m][k]for x in ns)for k in ('Ion_MARE','Ioff_log_MAE')}for m in ('A','B',*COMP)}
        q={m:{k:ep['B'][k]<=ep[m][k]for k in ('Ion_MARE','Ioff_log_MAE')}for m in COMP}
        assert q==groups[label]['G3_equal_cell_endpoint_guards']
        if label in ('depth4','hash4'):comp_pass+=sum(sum(x.values())for x in q.values())
        groups_out[label]={'Ion_MARE_relative_reduction_pct':100*g,'direct_metrics':ep,'G3_equal_cell_guard':q}
    g1=all(group_pass.values()) and mean_pass==16 and tail_pass==24
    g2=legacy_pass==56 and secondary_pass==40
    g3=comp_pass==12 and cell_comp_pass==48
    assert max_cint<=1e-13
    assert mean_pass==gates['G1']['cell_means_pass'] and tail_pass==gates['G1']['cell_tails_pass'] and legacy_pass==gates['G2']['legacy_guard_pass'] and secondary_pass==gates['G2']['A_secondary_guard_pass'] and comp_pass==gates['G3']['equal_group_guard_pass'] and cell_comp_pass==gates['G3']['cell_guard_pass']
    assert g1==gates['G1']['pass'] and g2==gates['G2']['pass'] and g3==gates['G3']['pass'] and d['adoption'] is False and d['all_pass']==(all(gates['G0'].values()) and g1 and g2 and g3)
    return {'scope':'reported aggregate gates independently recomputed; no raw label access or new models',
            'source_and_lock_SHA_match':True,'G0_invariants_and_parity_pass_reported':all(gates['G0'].values()),
            'old_comparator_max_abs_parity':max_prior,'zero_depth_max_relative':max_zero,'max_Cint_log_diff':max_cint,
            'G1_group_gates':group_pass,'G1_means':[mean_pass,16],'G1_tails':[tail_pass,24],'G1_pass':g1,
            'G1_failed_mean_cells':mean_fail,'G1_failed_tail_cells':tail_fail,
            'G2_legacy':[legacy_pass,56],'G2_A_secondary':[secondary_pass,40],'G2_pass':g2,
            'G3_equal_group':[comp_pass,12],'G3_cell':[cell_comp_pass,48],'G3_pass':g3,
            'groups':groups_out,'post_depth_accounting':post,'all_locked_gates_pass':d['all_pass'],
            'actual_FO3_or_regret_verified':False,'adoption':False}
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--aggregate-folder',type=Path,required=True)
 print(json.dumps(audit(p.parse_args().aggregate_folder),indent=2))
