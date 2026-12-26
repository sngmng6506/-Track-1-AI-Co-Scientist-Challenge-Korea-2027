"""Independent aggregate-only check of fixed portfolio nonlinear-helper archive; no fits/queries."""
from pathlib import Path
import json,math
HERE=Path(__file__).resolve().parent
def main():
    q=json.loads((HERE/'aggregate.json').read_text())
    p=json.loads((HERE/'PRIVATE_MC_METRICS.json').read_text())
    models=['B_RBF','offset_RBF'];n=q['mc']['members'];assert n==5
    nseeds=4;allchecks=0;tapes=set()
    for j in range(nseeds):
        h=None
        for m in models:
            z=p[m]['refs'][j];cells=p[m]['rows'][j]
            assert len(cells)==n
            if h is None:h=z['tape_sha256'];tapes.add(h)
            for a in [z]+cells:
                assert a['tape_sha256']==h
                assert all(a['device_checks'][pol]['valid_cp_rows']==2000 for pol in 'np')
                assert all(math.isfinite(a[k]) and a[k]>0 for k in ('p99_leak_nA','p99_fo3_ps'))
                allchecks+=1
    assert len(tapes)==4
    out={'scope':'independent aggregation of immutable nonlinear helper archive; no model execution','call_validity_parity':allchecks,'distinct_paired_tapes':len(tapes),'scenarios':{}}
    worst=math.inf;old_worst=math.inf;tol=1e-11;checked=0
    # Explicit loops do not rely on original numpy vectorized array axes.
    for mult in [1.,1.08,1.13,1.20,1.25,3/2.3,1/(1-.08),1/(1-.13)]:
        same=0
        for i in range(n):
            if all(mult*p[m]['rows'][j][i]['p99_leak_nA']<=3 for m in models for j in range(4)):
                same+=1
        joint=[];wins=rescues=old_valid=valid=0;gdiff=[];bg=[];lg=[]
        for j in range(4):
            both=[]
            for i in range(n):
                if all(mult*p[m]['rows'][j][i]['p99_leak_nA']<=3 for m in models):
                    both.append(min(100*(1-p[m]['rows'][j][i]['p99_fo3_ps']/p[m]['refs'][j]['p99_fo3_ps']) for m in models))
            joint.append(max(both) if both else None)
            for m in models:
                r=p[m]['refs'][j]['p99_fo3_ps'];t=p[m]['rows'][j]
                g=[100*(1-a['p99_fo3_ps']/r) for a in t]
                old=mult*t[0]['p99_leak_nA']<=3
                can=[g[i] for i,a in enumerate(t) if mult*a['p99_leak_nA']<=3]
                valid+=bool(can);old_valid+=old
                if old:lg.append(g[0])
                if can:bg.append(max(can))
                if can and not old:rescues+=1
                if can and old:
                    delta=max(can)-g[0];gdiff.append(delta);wins+=delta>1e-10
        z={'same_member_all_tapes_both_model_count':same,'joint_gain_pct_by_tape':joint,'portfolio_valid_model_tapes':valid,'lead_valid_model_tapes':old_valid,'portfolio_faster_where_lead_valid':wins,'portfolio_rescues':rescues,'mean_gain_delta_pp':sum(gdiff)/len(gdiff) if gdiff else None,'worst_portfolio_gain_pct':min(bg) if bg else None,'worst_lead_gain_pct':min(lg) if lg else None}
        out['scenarios'][str(mult)]=z
        if str(mult) in q['mc']['scenario']:
            a=q['mc']['scenario'][str(mult)]
            assert a['same_member_all_tapes_both_model_count']==same and a['portfolio_valid_model_tapes']==valid and a['lead_valid_model_tapes']==old_valid
            assert a['portfolio_strictly_faster_model_tapes_where_lead_valid']==wins and a['portfolio_rescues_model_tapes_where_lead_invalid']==rescues
            assert all((x==y if x is None or y is None else abs(x-y)<tol) for x,y in zip(a['joint_worst_model_best_gain_pct_by_tape'],joint))
            assert abs(a['paired_gain_improvement_pp_stats']['mean']-z['mean_gain_delta_pp'])<tol
            assert abs(a['portfolio_worst_valid_gain_pct']-z['worst_portfolio_gain_pct'])<tol
            checked+=1
    for cap in [2.3,2.4,3.]:
        counts=[sum(all(p[m]['rows'][j][i]['p99_leak_nA']<=cap for m in models) for i in range(n)) for j in range(nseeds)]
        same=sum(all(p[m]['rows'][j][i]['p99_leak_nA']<=cap for m in models for j in range(nseeds))for i in range(n))
        out[f'cap_{cap}_nA']={'both_models_per_tape_count':counts,'all_model_tapes_same_count':same}
        if cap in (2.3,2.4):
            ref=q['mc'][f'target_{str(cap).replace(".","_")}_all']
            assert ref['members_all_seed_both_model']==same and ref['both_models_per_tape_counts']==counts
    out['previous_scenarios_exact_counts_numeric_tolerance']=checked
    (HERE/'audit_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('independent checks',checked,allchecks,'calls',nseeds,'tapes')
if __name__=='__main__':main()
