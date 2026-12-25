"""Supplied nonlinear logic helper, fixed sixteen previously shortlisted points."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/'practical'),str(P/'latent_kernel'),str(P/'task1_vt_offset'),str(P/'logic_risk_engine')]
import smooth_leakage_circuit_model as b
import hybrid_circuit_model as h
import offset_circuit_model as o
from engine import KEYS
from mbcfet_kit import SPEC,logic_mc,CP_KEYS,process_ok
from mbcfet_kit.variation import MC_MAX,G
from scipy.stats import norm
N=2000; SEEDS=(271230,271231,271232,271233)
CAPS=np.array([3e-9/1.35,3e-9,2.645e-9]);LIMS=np.array([.001090908,.01,.01])
MODES=('B_RBF','offset_RBF')
CLASSES={'A':(.75,6.60),'B':(.35,6.85)}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def desc(a):
    a=np.asarray(a,float);return None if not len(a) else dict(min=float(a.min()),mean=float(a.mean()),median=float(np.median(a)),max=float(a.max()))
def support(d,wn,wp):
    p=1.
    for k in ('Lg','Tsh','Tis','W'):
        lo,hi=SPEC['bounds'][k];sd=G[k+'_nm']
        if k=='W':lo-=min(wn,wp);hi-=max(wn,wp)
        else:lo-=d[k];hi-=d[k]
        p*=norm.cdf(hi/sd)-norm.cdf(lo/sd)
    return 1-p
def run(m,d,wn,wp,seed):
    checks={};ha=hashlib.sha256();roles=[]
    def wrap(geom,pol,var):
        roles.append(pol);assert pol not in checks
        for k in ('dLg','dTsh','dW','dTis','dVt'):
            v=np.asarray(var[k],dtype='<f8');ha.update(v.tobytes())
        cp=m(geom,pol,var)
        valid=np.ones(N,bool)
        for k in CP_KEYS:
            a=np.asarray(cp[k]);assert a.shape==(N,);valid&=np.isfinite(a)&(a>0)
        valid &= cp['n']>1;assert valid.all()
        shifted={k:np.asarray(geom[k])+np.asarray(var.get(b.GEO_SHIFTS[k],0.)) if k in b.GEO_SHIFTS else np.asarray(geom[k]) for k in b.GEO}
        box=np.zeros(N,bool)
        for k,a in shifted.items():
            lo,hi=SPEC['bounds'][k];box|=(a<lo)|(a>hi)
        proc=np.broadcast_to(process_ok(shifted),(N,))
        checks[pol]={'valid_cp_rows':int(valid.sum()),'nominal_geometry_box_exit_count':int(box.sum()),'sample_process_rule_violation_count':int((~proc).sum())}
        checks[pol+'_mask']=box
        return cp
    y=logic_mc(wrap,d,wn,wp,N,np.random.default_rng(seed));assert roles==['n','p']
    for k in ('leak','tpd','cl','energy'):
        v=np.asarray(y[k]);assert v.shape==(N,) and np.isfinite(v).all() and (v>0).all()
    q=float(np.quantile(y['leak'],.99)*1e9);delay=float(np.quantile(y['tpd'],.99)*1e12)
    cnt=(y['leak'][:,None]>CAPS).sum(0)
    return {'p99_leak_nA':q,'p99_fo3_ps':delay,'counts':cnt.tolist(),'tape_sha256':ha.hexdigest(),'box_union_count':int(np.sum(checks.pop('n_mask')|checks.pop('p_mask'))),'device_checks':checks}
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    p=np.load(P/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False);X=p['x'];V=p['Vth0'];assert list(p['keys'])==KEYS and X.shape==(16,8)
    prior=json.load(open(P/'official_reference_mc'/'aggregate.json'))
    qprior=json.load(open(P/'logic_supported_search'/'aggregate.json'))
    assert qprior['shortlist_union']==16
    assert MC_MAX==N
    design=[];supp=[]
    for x,v in zip(X,V):
        d=dict(zip(KEYS,x));wn=float(d.pop('Wn'));wp=float(d.pop('Wp'));d['Vth0']=float(v)
        assert all(SPEC['bounds'][k][0]<=d[k]<=SPEC['bounds'][k][1] for k in d) and all(SPEC['bounds']['W'][0]<=w<=SPEC['bounds']['W'][1] for w in (wn,wp)) and process_ok(d)
        design.append((d,wn,wp));supp.append(support(d,wn,wp))
    supp=np.array(supp);assert np.sum(supp<=.75)==16 and np.sum(supp<=.35)==12
    r=SPEC['reference_logic'];ref=(dict(SPEC['reference_device'],Vth0=float(r['Vth0'])),float(r['Wn']),float(r['Wp']))
    results={};tape={};refdiff=[];private={}
    for name,fit in zip(MODES,(h.fit_model,o.fit_model)):
        m=fit('kit_area');refs=[];rows=[]
        for seed in SEEDS:
            refout=run(m,*ref,seed);old=next(x for x in prior['model_arms'][name]['seeds'] if x['seed']==seed)
            delta=max(abs(refout['p99_leak_nA']-old['p99_leak_nA']),abs(refout['p99_fo3_ps']-old['p99_fo3_ps']))
            assert delta<1e-9 and refout['counts'][1]==old['leak_gt_3nA_count'] and refout['device_checks']==old['device_checks'];refdiff.append(delta)
            refs.append(refout)
            if seed not in tape:tape[seed]=refout['tape_sha256']
            assert refout['tape_sha256']==tape[seed]
            cells=[]
            for d,wn,wp in design:
                z=run(m,d,wn,wp,seed);assert z['tape_sha256']==tape[seed];cells.append(z)
            rows.append(cells);print(name,seed,'raw',sum(z['p99_leak_nA']<=3 for z in cells),'min_delay',min(z['p99_fo3_ps'] for z in cells),flush=True)
            private[name]={'refs':refs,'rows':rows};(HERE/'PRIVATE_MC_METRICS.json').write_text(json.dumps(private,indent=2))
        leak=np.array([[z['p99_leak_nA'] for z in cells] for cells in rows]);delay=np.array([[z['p99_fo3_ps'] for z in cells] for cells in rows]);cnt=np.array([[z['counts'] for z in cells] for cells in rows]);rf=np.array([z['p99_fo3_ps'] for z in refs]);raw=(leak<=3);stress=cnt[:,:,0]/N<=LIMS[0];sc=cnt[:,:,2]/N<=.01
        relative=100*(1-delay/rf[:,None]);results[name]={'reference_p99_delay_ps':desc(rf),'reference_p99_leak_nA':desc([z['p99_leak_nA'] for z in refs]),'p99_leak_nA':desc(leak.ravel()),'p99_delay_ps':desc(delay.ravel()),'raw_empirical_pass_by_seed':raw.sum(1).tolist(),'stress_empirical_pass_by_seed':stress.sum(1).tolist(),'scen_empirical_pass_by_seed':sc.sum(1).tolist(),'raw_all_seeds':int(raw.all(0).sum()),'stress_all_seeds':int(stress.all(0).sum()),'scenario_all_seeds':int(sc.all(0).sum()),'relative_delay_reduction_pct':desc(relative.ravel()),'all_seeds_faster_than_paired_ref':int((relative>0).all(0).sum()),'mean_stress_empirical_fraction':float(cnt[:,:,0].mean()/N),'mean_raw_empirical_fraction':float(cnt[:,:,1].mean()/N),'classes':{}}
        for cl,(sl,dl) in CLASSES.items():
            S=supp<=sl;speed=delay<=dl
            results[name]['classes'][cl]={'support_count':int(S.sum()),'raw_and_speed_by_seed':(raw[:,S]&speed[:,S]).sum(1).tolist(),'raw_and_speed_all_seeds':int((raw[:,S]&speed[:,S]).all(0).sum()),'stress_empirical_and_speed_all_seeds':int((stress[:,S]&speed[:,S]).all(0).sum()),'minimax_delay_ps':float(delay[:,S].max(0).min()),'best_worst_seed_relative_delay_reduction_pct':float(relative[:,S].min(0).max())}
    jp={};D=np.array([[[z['p99_fo3_ps'] for z in row] for row in private[m]['rows']]for m in MODES]);R=np.array([[[z['p99_leak_nA']<=3 for z in row]for row in private[m]['rows']]for m in MODES]);C=np.array([[[z['counts'][0]/N<=LIMS[0] for z in row]for row in private[m]['rows']]for m in MODES]);refs=np.array([[z['p99_fo3_ps'] for z in private[m]['refs']]for m in MODES]);im=100*(1-D/refs[:,:,None])
    for cl,(sl,dl) in CLASSES.items():
        S=supp<=sl; speed=D<=dl;jp[cl]={'both_models_all_seeds_raw_support':int(np.sum(S&R.all((0,1)))),'both_models_all_seeds_empirical_stress_support':int(np.sum(S&C.all((0,1)))),'both_models_all_seeds_raw_and_speed':int(np.sum(S&(R&speed).all((0,1)))),'both_models_all_seeds_empirical_stress_and_speed':int(np.sum(S&(C&speed).all((0,1)))),'best_worst_case_relative_improvement_pct':float(im[:,:,S].min((0,1)).max()),'best_worst_case_p99_delay_ps':float(D[:,:,S].max((0,1)).min()),'both_model_all_seeds_faster_than_reference_count':int(np.sum(S&(im>0).all((0,1))))}
    out={'scope':'fixed risk-first sixteen, supplied helper model-only MC; no physical/scorer validation, old conditional guard unchanged','models':results,'joint':jp,'candidate_calls':128,'candidate_draw_memberships':256000,'reference_calls':8,'seed_count':len(SEEDS),'nmc':N,'seeds':SEEDS,'reference_parity_max_abs':max(refdiff),'tapes_exact_across_models_cells':True,'distinct_seed_hash_count':len(set(tape.values())),'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
