"""Strictly one frozen previous model-derived candidate; private inputs, public aggregates."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,subprocess,io,contextlib,csv
from pathlib import Path
import numpy as np
from scipy.stats import beta
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/'latent_proposal_q4096'),str(P/'logic_fixed_shortlist_mc')]
from replay_q4096 import reconstruct
from fixed_mc import run,desc,support,KEYS,SPEC,process_ok,N,MODES,h,o
SEEDS=tuple(range(271280,271288))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze():
    prior=json.load(open(P/'logic_fixed_speed_first_mc/PRIVATE_MC_METRICS.json'));audit=json.load(open(P/'logic_fixed_speed_first_mc_audit/aggregate.json'))
    qq=json.load(open(P/'latent_proposal_q4096/q4096_aggregate.json'))['results']
    legacy=json.load(open(P/'latent_proposal_transfer/proposal_transfer_aggregate.json'))['private_point_agnostic_comparison']
    for a,b in zip(qq,legacy):assert a['class']==b['polarity_class'] and a['speed_cap_ps']==b['speed_cap'] and b['support_pass']
    cap=np.asarray([x['speed_cap_ps'] for x in qq]);D=np.array([[[z['p99_fo3_ps'] for z in row] for row in prior[m]['rows']] for m in MODES]);L=np.array([[[z['p99_leak_nA'] for z in row] for row in prior[m]['rows']] for m in MODES])
    mask=((L<=3)&(D<=cap)).all((0,1));assert mask.sum()==audit['same_fixed_cell_raw_speed_both_all4_count']==1
    idx=np.flatnonzero(mask)[0]
    assert audit['supplemental_scenario_and_stress']['empirical_stress']['all4_both']==0
    with contextlib.redirect_stdout(io.StringIO()):q,_=reconstruct()
    X=np.asarray(q['x']);V=np.asarray(q['v']);cl=np.asarray(q['classes']);assert X.shape==(5,8) and np.array_equal(cl,[x['class']for x in qq])
    x=X[idx:idx+1];v=V[idx:idx+1];d=dict(zip(KEYS,x[0]));wn=float(d.pop('Wn'));wp=float(d.pop('Wp'));d['Vth0']=float(v[0])
    assert all(SPEC['bounds'][k][0]<=d[k]<=SPEC['bounds'][k][1] for k in d) and all(SPEC['bounds']['W'][0]<=w<=SPEC['bounds']['W'][1] for w in (wn,wp)) and process_ok(d)
    sc=support(d,wn,wp);sl=.75 if cl[idx]=='A' else .35;assert sc<=sl and abs(sc-q['sup'][idx])<1e-10
    target=HERE/'private_frozen_candidate.npz'
    if target.exists():
        p=np.load(target,allow_pickle=False);assert np.array_equal(p['x'],x) and np.array_equal(p['Vth0'],v) and list(p['keys'])==KEYS
    else:np.savez_compressed(target,x=x,Vth0=v,keys=np.array(KEYS),class_label=np.array(cl[idx]),speed_cap_ps=np.array(cap[idx]),support_cap=np.array(sl))
    # Private evaluation input only, deliberately not a submission template.
    with open(HERE/'PRIVATE_VALIDATION_INPUT_NOT_SUBMISSION.csv','w',newline='') as fp:
        fields=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','Wn','Wp'];w=csv.DictWriter(fp,fieldnames=fields);w.writeheader();w.writerow(dict(d,Wn=wn,Wp=wp))
    print('PRIVATE_CANDIDATE_FROZEN',flush=True)
    return d,wn,wp,float(cap[idx]),float(sl),sc
def one_upper(c,n,a=.05): return 1. if c==n else float(beta.ppf(1-a,c+1,n-c))
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    d,wn,wp,dl,sl,sup=freeze();r=SPEC['reference_logic'];ref=(dict(SPEC['reference_device'],Vth0=float(r['Vth0'])),float(r['Wn']),float(r['Wp']))
    T={};private={};out={};D=[];L=[];C=[];F=[]
    for name,fit in zip(MODES,(h.fit_model,o.fit_model)):
        m=fit('kit_area');rows=[];refs=[]
        for seed in SEEDS:
            z=run(m,d,wn,wp,seed);r=run(m,*ref,seed);assert r['tape_sha256']==z['tape_sha256']
            T.setdefault(seed,r['tape_sha256']);assert T[seed]==r['tape_sha256']
            rows.append(z);refs.append(r)
            print(name,seed,'raw_speed',int(z['p99_leak_nA']<=3 and z['p99_fo3_ps']<=dl),flush=True)
        private[name]={'rows':rows,'refs':refs}
        le=np.array([z['p99_leak_nA'] for z in rows]);de=np.array([z['p99_fo3_ps'] for z in rows]);cnt=np.array([z['counts'] for z in rows]);rf=np.array([z['p99_fo3_ps'] for z in refs]);g=100*(1-de/rf)
        raw=le<=3;spd=de<=dl;sc=le<=2.645;st=cnt[:,0]<=2
        out[name]={'raw_p99_pass_count':int(raw.sum()),'speed_pass_count':int(spd.sum()),'raw_speed_pass_count':int((raw&spd).sum()),'scenario_2p645_p99_speed_pass':int((sc&spd).sum()),'empirical_stress_speed_pass':int((st&spd).sum()),'candidate_leak_p99_nA':desc(le),'candidate_delay_p99_ps':desc(de),'reference_delay_p99_ps':desc(rf),'relative_delay_reduction_pct':desc(g),'counts_raw':desc(cnt[:,1]),'counts_stress':desc(cnt[:,0]),'counts_scenario':desc(cnt[:,2]),'pooled_model_raw_probability_estimate_pct':float(cnt[:,1].sum()/ (N*len(SEEDS))*100),'mode_conditional_iid_raw_CP_upper95_pct':100*one_upper(int(cnt[:,1].sum()),N*len(SEEDS)),'mode_conditional_iid_stress_CP_upper95_pct':100*one_upper(int(cnt[:,0].sum()),N*len(SEEDS))}
        D.append(de);L.append(le);C.append(cnt);F.append(g)
    (HERE/'PRIVATE_FRESH_MC_METRICS.json').write_text(json.dumps(private,indent=2,allow_nan=False)+'\n')
    D,L,C,F=map(np.array,(D,L,C,F));joint=(L<=3)&(D<=dl);st=(C[:,:,0]<=2)&(D<=dl)
    result={'scope':'previously selected one old model raw+speed pass on new eight model RNG tapes; independent of prior selection tapes only, no physical actual score, original stress/other guard unchanged','fixed_candidate_count':1,'fresh_seeds':list(SEEDS),'candidate_calls':16,'candidate_draw_memberships':32000,'reference_calls':16,'seed_hash_distinct_count':len(set(T.values())),'raw_speed_both_seed_count':int(joint.all(0).sum()),'raw_speed_both_all8':bool(joint.all()),'empirical_stress_speed_both_seed_count':int(st.all(0).sum()),'both_model_scenario_speed_count':int(((L<=2.645)&(D<=dl)).all(0).sum()),'worst_relative_delay_improvement_pct':float(F.min()),'by_model':out,'original_conditional_stress_gate_pass':False,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'public_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
