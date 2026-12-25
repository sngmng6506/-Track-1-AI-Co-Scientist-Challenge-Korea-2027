"""Fixed prior five speed-first alternatives, no new candidate or selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,contextlib,io,hashlib,subprocess,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/'latent_proposal_q4096'),str(P/'logic_fixed_shortlist_mc')]
from replay_q4096 import reconstruct
from fixed_mc import run,desc,support,KEYS,SPEC,process_ok,N,SEEDS,MODES,h,o
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    with contextlib.redirect_stdout(io.StringIO()):q,_=reconstruct()
    X=np.asarray(q['x']);V=np.asarray(q['v']);classes=np.asarray(q['classes']);assert X.shape==(5,8) and len(V)==5
    old=json.load(open(P/'offset_proposal_q4096'/'aggregate.json'))['offset']
    assert old['q4096']['stress_leq_target']==0
    designs=[];sup=[]
    for x,v in zip(X,V):
        d=dict(zip(KEYS,x));wn=float(d.pop('Wn'));wp=float(d.pop('Wp'));d['Vth0']=float(v)
        assert all(SPEC['bounds'][k][0]<=d[k]<=SPEC['bounds'][k][1] for k in d) and all(SPEC['bounds']['W'][0]<=w<=SPEC['bounds']['W'][1] for w in (wn,wp)) and process_ok(d)
        designs.append((d,wn,wp));sup.append(support(d,wn,wp))
    sup=np.array(sup);dl=np.where(classes=='A',6.60,6.85);sl=np.where(classes=='A',.75,.35);assert (sup<=sl).all() and np.max(abs(sup-q['sup']))<1e-10
    prior=json.load(open(P/'official_reference_mc'/'aggregate.json'));con=json.load(open(P/'logic_fixed_shortlist_mc'/'public_summary.json'))
    rr=SPEC['reference_logic'];ref=(dict(SPEC['reference_device'],Vth0=float(rr['Vth0'])),float(rr['Wn']),float(rr['Wp']))
    private={};tape={};model={};R=[];S=[];D=[];E=[];refdiff=[]
    for name,fit in zip(MODES,(h.fit_model,o.fit_model)):
        m=fit('kit_area');rows=[];refs=[]
        for seed in SEEDS:
            re=run(m,*ref,seed);oldref=next(x for x in prior['model_arms'][name]['seeds'] if x['seed']==seed)
            d=max(abs(re['p99_leak_nA']-oldref['p99_leak_nA']),abs(re['p99_fo3_ps']-oldref['p99_fo3_ps']))
            assert d<1e-9 and re['counts'][1]==oldref['leak_gt_3nA_count'] and re['device_checks']==oldref['device_checks'];refdiff.append(d)
            refs.append(re)
            if seed not in tape:tape[seed]=re['tape_sha256']
            assert re['tape_sha256']==tape[seed]
            cells=[run(m,*g,seed) for g in designs];assert all(z['tape_sha256']==tape[seed] for z in cells);rows.append(cells)
            print(name,seed,'raw_pass',sum(z['p99_leak_nA']<=3 for z in cells),flush=True)
        private[name]={'refs':refs,'rows':rows}
        leak=np.array([[z['p99_leak_nA'] for z in row]for row in rows]);delay=np.array([[z['p99_fo3_ps'] for z in row]for row in rows]);cnt=np.array([[z['counts'] for z in row]for row in rows]);r=leak<=3;s=delay<=dl[None,:];e=cnt[:,:,0]<=2
        rf=np.array([z['p99_fo3_ps'] for z in refs]);gain=100*(1-delay/rf[:,None])
        def best(mask):return [float(z[m].max()) if m.any()else None for z,m in zip(gain,mask)]
        model[name]={'raw_pass_seed_counts':r.sum(1).tolist(),'raw_speed_seed_counts':(r&s).sum(1).tolist(),'empirical_stress_speed_seed_counts':(e&s).sum(1).tolist(),'raw_all_seeds':int(r.all(0).sum()),'raw_speed_all_seeds':int((r&s).all(0).sum()),'empirical_stress_all_seeds':int(e.all(0).sum()),'all_seed_relative_gain_pct':desc(gain.min(0)), 'best_raw_feasible_relative_gain_pct_by_seed':best(r),'best_raw_speed_relative_gain_pct_by_seed':best(r&s),'raw_empirical_exceedance_fraction_mean':float(cnt[:,:,1].mean()/N),'stress_empirical_exceedance_fraction_mean':float(cnt[:,:,0].mean()/N),'p99_leak_nA':desc(leak.ravel()),'p99_delay_ps':desc(delay.ravel())}
        R.append(r);S.append(s);D.append(gain);E.append(e)
    R,S,D,E=map(np.array,(R,S,D,E));jraw=R.all(0);jrs=(R&S).all(0);jes=(E&S).all(0);worst=D.min(0)
    def best(mask):return [float(z[m].max()) if m.any()else None for z,m in zip(worst,mask)]
    out={'scope':'fixed previously speed-first five, two existing model carriers and same four reference tapes with supplied nonlinear helper; not independent physical score, no candidate choice or changed guard','models':model,'candidate_calls':40,'draw_memberships':80000,'reference_calls':8,'exact_reference_parity_max_abs':max(refdiff),'both_model_tape_hash_distinct_count':len(set(tape.values())),'prior_conditional_stress_pass':0,'joint':{'both_raw_by_seed':jraw.sum(1).tolist(),'both_raw_speed_by_seed':jrs.sum(1).tolist(),'both_empirical_stress_speed_by_seed':jes.sum(1).tolist(),'both_raw_all_seeds':int(jraw.all(0).sum()),'both_raw_speed_all_seeds':int(jrs.all(0).sum()),'both_empirical_stress_speed_all_seeds':int(jes.all(0).sum()),'each_seed_any_both_raw_speed':bool(jrs.any(1).all()),'retrospective_best_both_raw_feasible_gain_pct_by_seed':best(jraw),'retrospective_best_both_raw_speed_gain_pct_by_seed':best(jrs),'best_worst_seed_both_raw_gain_pct':float(worst[:,jraw.all(0)].min(0).max()) if jraw.all(0).any()else None},'prior_risk_first_16_joint_raw_all_seeds':con['joint']['A']['both_models_all_seeds_raw_support'],'prior_risk_first_16_joint_raw_speed_all_seeds':con['joint']['A']['both_models_all_seeds_raw_and_speed'],'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'PRIVATE_MC_METRICS.json').write_text(json.dumps(private,indent=2))
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
