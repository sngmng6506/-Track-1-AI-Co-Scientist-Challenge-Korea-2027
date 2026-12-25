"""Exact accounting at the previously locked 7 Task2 roots, not causal analysis."""
import json, math
from pathlib import Path
import numpy as np,pandas as pd
import checkpoint_audit as a
from mbcfet_kit import extract,logic_metrics
HERE=Path(__file__).resolve().parent
S=a.independent.SPEC; V=a.independent.V; WIRE=a.independent.WIRE
def components(m,d):
    n,p=m(d,'n'),m(d,'p')
    c={'intrinsic':3*.7*(n['Cint']+p['Cint']),'gate_contact':8*(n['Cgc']+p['Cgc']),
    'outer_fringe':8*(n['Cfr']+p['Cfr']),'inner_spacer':8*(n['Cis']+p['Cis']),
    'junction':n['Cj']+p['Cj'],'wire':WIRE}
    l=float(sum(c.values()))
    # Independent current arithmetic (uses exact two evaluation points).
    drive={pol:float(.5*(a.independent.drain(z,V,V/2)+a.independent.drain(z,V/2,V)))for pol,z in [('n',n),('p',p)]}
    uu={k:1/x for k,x in drive.items()};u=sum(uu.values())
    rs={pol:{k:float(z[k])for k in ('Rc','Rv','Rx')}for pol,z in [('n',n),('p',p)]}
    kit=logic_metrics(n,p)
    rel=[abs(l/kit['cl']-1),abs((V/4*l*u)/kit['tpd']-1)]
    for pol,z in [('n',n),('p',p)]:
        rel.extend([abs(sum(rs[pol].values())/z['Rs']-1),abs(drive[pol]/extract(z)['Ieff']-1)])
    assert max(rel)<1e-12
    return dict(load=l,U=u,tpd=float(kit['tpd']),leak=float(kit['leak']),C={k:float(v)for k,v in c.items()},u=uu,Rs=rs),max(rel)
def delta_sum(new,ref,den):
    dd={k:(new[k]-ref[k])/den for k in ref}
    chk=abs(sum(dd.values())-(sum(new.values())/sum(ref.values())-1))
    assert chk<1e-12
    return dd,float(chk)
def arm(k):
    m,prov=a.get(k)
    ref=dict(S['reference_device'],W=20.);base,dev=components(m,ref)
    checks=json.loads((HERE/f'PRIVATE_{k}_ROOTS.json').read_text())
    old=pd.read_csv(HERE/f'PRIVATE_{k}_TASK2_CHECKPOINT_NOT_SUBMISSION.csv',float_precision='round_trip').set_index('knob')
    oldck={q['knob']:q for q in checks};rows=[];errors=[dev]; pp_err=0.
    for step in S['knob_steps']:
        d=dict(ref);d[step['knob']]+=step['step'];root=oldck[step['knob']]['root'];d['Vth0']=root
        z,dev=components(m,d);errors.append(dev)
        logl=float(np.log(z['load']/base['load']));logu=float(np.log(z['U']/base['U']))
        logt=float(np.log(z['tpd']/base['tpd']));errors.append(abs(logt-logl-logu))
        dc,ec=delta_sum(z['C'],base['C'],base['load']);errors.append(ec)
        du,eu=delta_sum(z['u'],base['u'],base['U']);errors.append(eu)
        dr={}
        for pol in 'np':
            dr[pol],e=delta_sum(z['Rs'][pol],base['Rs'][pol],sum(base['Rs'][pol].values()));errors.append(e)
        p=100*(z['tpd']/base['tpd']-1)
        pp_err=max(pp_err,abs(p-old.loc[step['label'],'tpd_iso_pct']))
        rows.append(dict(knob=step['knob'],label=step['label'],in_nominal=oldck[step['knob']]['in_nominal'],
             log_delay_ratio=logt,log_load_ratio=logl,log_reciprocal_drive_ratio=logu,component_delta_CL_relative_to_reference=dc,reciprocal_drive_delta_relative_to_reference=du,Rs_delta_by_polarity_and_component_relative_to_ref=dr,
             log_leak_ratio=float(np.log(z['leak']/base['leak']))))
    assert max(errors)<1e-12 and pp_err<1e-8
    assert len(rows)==7 and sum(r['in_nominal']for r in rows)==6
    (HERE/f'PRIVATE_{k}_SAMELEAK_ACCOUNTING.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    # Counts & qualitative ordering, no reconstructable private seven-row table.
    return dict(rows=7,original_nominal_HOLD_6_of_7=True,max_identity_error=max(errors),
         max_pp_vs_independent_checkpoint_rows=pp_err,
         load_drive_opposite_sign_count=sum(r['log_load_ratio']*r['log_reciprocal_drive_ratio']<0for r in rows),
         load_term_abs_dominant_count=sum(abs(r['log_load_ratio'])>abs(r['log_reciprocal_drive_ratio'])for r in rows),
         drive_term_abs_dominant_count=sum(abs(r['log_reciprocal_drive_ratio'])>=abs(r['log_load_ratio'])for r in rows),
         dominant_C_components_count={c:sum(max(r['component_delta_CL_relative_to_reference'],key=lambda q:abs(r['component_delta_CL_relative_to_reference'][q]))==c for r in rows)for c in rows[0]['component_delta_CL_relative_to_reference']},
         dominant_Rs_components_count_by_polarity={pol:{c:sum(max(r['Rs_delta_by_polarity_and_component_relative_to_ref'][pol],key=lambda q:abs(r['Rs_delta_by_polarity_and_component_relative_to_ref'][pol][q]))==c for r in rows)for c in ('Rc','Rv','Rx')}for pol in 'np'},
         max_abs_log_same_model_leak_residual=max(abs(r['log_leak_ratio'])for r in rows),
         dominant_delay_term_by_official_knob={r['knob']:'load' if abs(r['log_load_ratio'])>abs(r['log_reciprocal_drive_ratio'])else 'reciprocal_drive' for r in rows},
         dominant_C_component_by_official_knob={r['knob']:max(r['component_delta_CL_relative_to_reference'],key=lambda q:abs(r['component_delta_CL_relative_to_reference'][q])) for r in rows})
if __name__=='__main__':
    result={k:arm(k)for k in ('B','B_RBF','offset_RBF')}
    assert a.fit_calls==a.blocked_reads==0 and a.poly_calls==6
    agg=dict(scope='Private nominal deterministic kit same-leak arithmetic only, not true FO3/circuit scorer/causal contribution. Seven fixed roots per frozen checkpoint, no clamp/change.',models=result,lock_sha256=a.sha(HERE/'ACCOUNTING_LOCK.md'),code_sha256=a.sha(Path(__file__)))
    (HERE/'accounting_aggregate.json').write_text(json.dumps(agg,indent=2,allow_nan=False)+'\n')
    print(json.dumps(agg,indent=2,allow_nan=False))
