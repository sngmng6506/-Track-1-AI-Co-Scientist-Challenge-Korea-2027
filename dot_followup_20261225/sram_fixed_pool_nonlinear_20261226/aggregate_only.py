"""Pure aggregation after successful run; no model, geometry, helper, or seed execution."""
from pathlib import Path
from collections import Counter
import json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
N=282;NPILOT=256;NH=2000
PSEED=2026122607;HSEEDS=[2026122608,2026122609,2026122610,2026122611]
FULL='full_geometry_residual';KIT='kit_area';UPPER='upper_marginal_nested_bc_p95_scenario';MODES=[FULL,KIT,UPPER]
STRICT=np.array([8.,8.,31.]);RAW=np.array([0.,0.,30.]);SCALES=np.array([3.,3.,1.])
areas=['0.025','0.035','0.05']
def score(a):return np.min((a-STRICT)/SCALES,axis=-1)
def stat(v):
    z=np.asarray(v,float)
    if not z.size:return None
    assert np.isfinite(z).all()
    return dict(mean=float(z.mean()),min=float(z.min()),median=float(np.median(z)),max=float(z.max()))
def metrics_summary(v):
    z=np.asarray(v,float)
    return {key:stat(z[:,j]) if len(z) else None for j,key in enumerate(('RM6_mV','WM6_mV','Iread_uA'))}
def main():
    inputs={}
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1); assert sha(HERE/p)==h,p;inputs[Path(p).name]=h
    priv=json.loads((HERE/'PRIVATE_results.json').read_text());assert priv['state']=='COMPLETE'
    assert priv['source_hash']==sha(HERE/'fixed_pool_nonlinear.py') and priv['lock_hash']==sha(HERE/'LOCK.md')
    assert priv['shortlist_sha256']==sha(HERE/'PRIVATE_SHORTLIST_LOCK.json')
    lk=json.loads((HERE/'PRIVATE_SHORTLIST_LOCK.json').read_text());assert lk==priv['shortlist']
    assert len(priv['fd'])==N
    fd=np.asarray(priv['fd'],float);eligible=np.asarray(priv['eligible'],bool);area_id=np.asarray(priv['area_id'],int)
    fd_pass=(fd>=STRICT).all(1)
    ix=np.flatnonzero(eligible)
    assert len(ix)==259 and fd_pass.sum()==5 and (fd_pass&eligible).sum()==5
    pv=np.full((N,3),np.nan);rows=priv['confirmation']
    assert len(priv['pilot'])==len(ix)
    for i in ix:
        rec=priv['pilot'][str(i)];assert rec['valid'] and rec['seed']==PSEED and rec['n']==NPILOT and rec['mode']==FULL and rec['index']==i
        v=np.array(rec['metrics']);assert rec['strict']==bool((v>=STRICT).all()) and rec['raw']==bool((v>=RAW).all())
        pv[i]=v
    arms={'direct_fd_reject':sum((lk['direct'][a] for a in areas),[]),'fd_comparator':sum((lk['comparator'][a] for a in areas),[])}
    U=sorted(set(arms['direct_fd_reject']+arms['fd_comparator']));assert lk['union']==U
    # Check chosen scores against all available exact stored scores, independent of row/tie digests.
    for j,a in enumerate(areas):
        q=eligible&(area_id==j)
        for chosen,mask,s in [(lk['direct'][a],q&~fd_pass,score(pv)),(lk['comparator'][a],q,score(fd))]:
            assert len(chosen)<=2 and mask[chosen].all()
            assert np.allclose(sorted(s[chosen],reverse=True),sorted(s[mask],reverse=True)[:2],rtol=0,atol=1e-14)
    conf={i:{m:[] for m in MODES} for i in U}
    for rec in rows:
        assert rec['valid'] and rec['index'] in U and rec['mode'] in MODES and rec['n']==NH and rec['seed'] in HSEEDS
        v=np.array(rec['metrics']);assert rec['strict']==bool((v>=STRICT).all()) and rec['raw']==bool((v>=RAW).all())
        conf[rec['index']][rec['mode']].append(rec)
    survivors=[];admitted=[]
    for i in U:
        assert [r['seed'] for r in conf[i][FULL]]==HSEEDS
        okay=all(r['strict'] for r in conf[i][FULL])
        if okay:survivors.append(i)
        for m in (KIT,UPPER):
            rr=conf[i][m]
            assert [r['seed'] for r in rr]==HSEEDS[:len(rr)]
            if not okay:assert not rr
            else:
                assert len(rr)>=1 and all(r['strict'] for r in rr[:-1])
                okay=len(rr)==4 and all(r['strict'] for r in rr)
        if okay:admitted.append(i)
    def summarize_arm(indices):
        I=list(indices)
        ps=[priv['pilot'][str(i)] for i in I]
        def stage(mode):
            rr=[r for i in I for r in conf[i][mode]]
            return {'attempted':len(rr),'valid':len(rr),'strict_seed_rows':sum(r['strict'] for r in rr),'raw_seed_rows':sum(r['raw'] for r in rr),
                    'all_four_strict':sum(len(conf[i][mode])==4 and all(r['strict'] for r in conf[i][mode]) for i in I),
                    'all_four_raw':sum(len(conf[i][mode])==4 and all(r['raw'] for r in conf[i][mode]) for i in I),
                    'none_evaluated':sum(not conf[i][mode] for i in I),'metrics':metrics_summary([r['metrics'] for r in rr])}
        wm_diff=[r['metrics'][1]-fd[i,1] for i in I for r in conf[i][FULL]]
        pp_diff=[r['metrics'][1]-pv[i,1] for i in I for r in conf[i][FULL]]
        return {'selected_count':len(I),'fd_strict_selected_count':int(fd_pass[I].sum()),'pilot_strict':sum(r['strict'] for r in ps),'pilot_raw':sum(r['raw'] for r in ps),
                'selection_counts_by_area':{a:int(sum(area_id[i]==j for i in I)) for j,a in enumerate(areas)},
                'full_residual':stage(FULL),'kit_area':stage(KIT),'upper_adverse':stage(UPPER),
                'confirmation_full_residual_WM6_minus_FD_mV':stat(wm_diff),'confirmation_full_residual_WM6_minus_pilot_mV':stat(pp_diff),
                'full_residual_survivors':sum(i in survivors for i in I),'strict_all_modes_and_tapes':sum(i in admitted for i in I)}
    ep=pv[ix];p_pass=np.all(ep>=STRICT,axis=1);p_raw=np.all(ep>=RAW,axis=1);pp_fd=fd_pass[ix]
    attempt={'pilot':len(ix),'confirm_full':sum(len(conf[i][FULL]) for i in U),'confirm_kit_area':sum(len(conf[i][KIT]) for i in U),'confirm_upper':sum(len(conf[i][UPPER]) for i in U)}
    cost={k:int(v*(NPILOT if k=='pilot' else NH)) for k,v in attempt.items()};assert sum(cost.values())<=360192
    log=(HERE/'run.log').read_text()
    assert 'READY 282 eligible 259 old fd strict 5 max parity 0.0' in log and 'TypeError: Object of type int64 is not JSON serializable' in log
    result={'scope':'Unchanged historical 282-row pool, filtered by nominal all-role support. Direct exact supplied nonlinear helper screening and independent fixed confirmation tapes, model conditional not physical validation or global feasibility. No fitting, new geometry, promotion or actual yield claim.',
            'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(HERE/'fixed_pool_nonlinear.py'),'aggregation_source_sha256':sha(__file__),
            'serialization_recovery_only_no_solver_rerun':True,'input_hashes':inputs,
            'checkpoint_validation':{'strict_loader_passed':True,'no_model_fit':True,'max_fd_history_abs_delta_mV_or_uA':0.0,'five_exact_prior_fd_passes':True},
            'total_legal':N,'eligible_nominal_support':int(eligible.sum()),'excluded_support':int((~eligible).sum()),'eligible_by_area':{a:int((eligible&(area_id==j)).sum()) for j,a in enumerate(areas)},
            'pilot_seed':PSEED,'holdout_seeds':HSEEDS,'pilot_n':NPILOT,'holdout_n':NH,
            'pilot':{'all_eligible':len(ix),'strict':int(p_pass.sum()),'raw':int(p_raw.sum()),'fd_strict':int(pp_fd.sum()),'strict_nl_old_fd_reject':int((p_pass&~pp_fd).sum()),'strict_fd_only':int((~p_pass&pp_fd).sum()),
                     'actual_metrics':metrics_summary(ep),'fd_metrics':metrics_summary(fd[ix])},
            'selection_overlap':len(set(arms['direct_fd_reject'])&set(arms['fd_comparator'])),'unique_confirmation_rows':len(U),
            'arms':{k:summarize_arm(v) for k,v in arms.items()},'union':summarize_arm(U),
            'objects_frozen_before_confirmation':True,'all_strict_gate_pass_rows':len(admitted),
            'new_fd_rejected_strict_full_residual_survivors':int(sum(not fd_pass[i] for i in survivors)),
            'new_fd_rejected_strict_all_modes_survivors':int(sum(not fd_pass[i] for i in admitted)),
            'tape_consistency_runtime_assertions_passed':True,'attempted_helper_calls':attempt,
            'charged_draws_by_stage':cost,'charged_draws_total':sum(cost.values()),
            'fd_comparator_reconstruction_deterministic_scenarios':N*50,'invalid':[],
            'gate':('ADMISSIBLE_MODEL_ONLY_FOR_ARCHIVE_CHECK' if admitted else 'HOLD')}
    out=HERE/'public_summary.json';assert not out.exists();out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('gate','eligible_nominal_support','pilot','selection_overlap','unique_confirmation_rows','arms','new_fd_rejected_strict_full_residual_survivors','new_fd_rejected_strict_all_modes_survivors','charged_draws_total')},indent=2))
if __name__=='__main__':main()
