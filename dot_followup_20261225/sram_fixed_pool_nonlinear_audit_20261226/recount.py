"""Read-only independent fixed-pool geometry/support/recount audit. Never fits or runs a circuit."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
B=HERE.parent; D=B/'sram_fixed_pool_nonlinear_20261226';K=next((B.parent/'track1_in'/'extracted').iterdir())/'data'
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0'];AREA=np.array([.025,.035,.05]);AREAS=[str(float(a)) for a in AREA]
FULL='full_geometry_residual';KIT='kit_area';UPPER='upper_marginal_nested_bc_p95_scenario';MODES=(FULL,KIT,UPPER)
PSEED=2026122607;HSEEDS=(2026122608,2026122609,2026122610,2026122611)
STAGES={FULL:'confirm_full',KIT:'confirm_kit_area',UPPER:'confirm_upper'}
STRICT=np.array([8.,8.,31.]);RAW=np.array([0.,0.,30.]);SCALES=np.array([3.,3.,1.])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def transform(x):
    z=x.copy();z[:,[0,1,2,3,4,7]]=np.log(z[:,[0,1,2,3,4,7]]);return z

def geometry(p):
    spec=json.loads((K/'spec.json').read_text()); b=np.array([spec['bounds'][k] for k in GEO]);cpp=spec['irds']['CPP_nm'];s=spec['fixed']['sram_spacing_nm'];r=spec['reference_sram']
    M=(r['W_PU']+max(r['W_PD'],r['W_PG'])+1.5*s)*(1-AREA)-15-1.5*s
    with np.load(B/'sram_supported_pool/private_pool.npz',allow_pickle=False) as f:x=np.repeat(f['x'],3,axis=0)
    w=np.tile(np.c_[M,M,np.full(3,15.),M,np.full(3,15.)],(len(x)//3,1));a=np.tile(AREA,len(x)//3)
    vx=[];vw=[];va=[];counts=[]
    for delta in [(0.,0.,0.),(1.,.5,-.75),(2.,1.,-1.)]:
        z=x.copy();z[:,[0,1,3]]+=delta;l=((z>=b[:,0])&(z<=b[:,1])).all(1)&(cpp-z[:,0]-2*z[:,3]-2>=spec['process_rules']['min_contact_length_nm']);vx.append(z[l]);vw.append(w[l]);va.append(a[l]);counts.append(int(l.sum()))
    X=np.concatenate(vx);W=np.concatenate(vw);R=np.concatenate(va);assert counts==[192,63,27] and len(X)==p['N']==282
    assert ((W>=spec['bounds']['W'][0])&(W<=spec['bounds']['W'][1])).all()
    # Independent explicit area formula, not helper execution.
    area_ref=2*cpp*(2*max(r['W_PD'],r['W_PG'])+2*r['W_PU']+3*s)*1e-6
    actual_area=2*cpp*(2*np.maximum(W[:,0],W[:,1])+2*W[:,2]+3*s)*1e-6
    assert np.allclose(1-actual_area/area_ref,R,rtol=0,atol=1e-12)
    fd=np.asarray(p['fd']);fdpass=(fd>=STRICT).all(1)
    with np.load(B/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False) as f:
        assert np.array_equal(X[fdpass],f['geometry']) and np.array_equal(W[fdpass],f['widths'])
        historical=float(np.max(np.abs(fd[fdpass]-f['full_fd_metrics']*np.array([1e3,1e3,1e6]))));assert historical<=1e-8
    area_id=np.argmin(abs(R[:,None]-AREA[None,:]),axis=1);assert np.array_equal(area_id,p['area_id'])
    sup=np.ones(len(X),bool)
    for pol,roles in [('n',(0,1,3)),('p',(2,4))]:
        t=transform(pd.read_csv(K/f'device_train_{pol}.csv',usecols=GEO+['W'])[GEO+['W']].to_numpy());mu=t.mean(0);sd=t.std(0);z=(t-mu)/sd;dist=cdist(z,z);np.fill_diagonal(dist,np.inf);q=np.quantile(dist.min(1),.9)
        for j in roles:
            ds=(transform(np.c_[X,W[:,j]])-mu)/sd;sup&=(cdist(ds,z).min(1)/q<=1+1e-12)
    assert np.array_equal(sup,p['eligible']) and fdpass.sum()==5 and (fdpass&sup).sum()==5
    keys=[hashlib.sha256(b'ASK2027-fixed-nonlinear-v1'+np.ascontiguousarray(np.r_[X[i],W[i],R[i]],dtype='<f8').tobytes()).hexdigest() for i in range(len(X))];assert len(set(keys))==len(X)
    return fd,fdpass,area_id,sup,keys,counts,historical

def verify_rec(r,i,m,seed,n,stage):
    assert (r['index'],r['mode'],r['seed'],r['n'],r['stage'])==(i,m,seed,n,stage)
    assert r['valid'] and np.isfinite(r['metrics']).all() and 0<=r['support_exit_count']<=n
    assert r['strict']==bool(np.all(np.array(r['metrics'])>=STRICT))
    assert r['raw']==bool(np.all(np.array(r['metrics'])>=RAW))

def score(a): return np.min((a-STRICT)/SCALES,axis=1)
def stage_counts(rows,indices,mode):
    chosen=[r for i in indices for r in rows[i][mode]]
    return {'attempted':len(chosen),'valid':len(chosen),'strict_seed_rows':sum(r['strict'] for r in chosen),'raw_seed_rows':sum(r['raw'] for r in chosen),
            'all_four_strict':sum(len(rows[i][mode])==4 and all(r['strict'] for r in rows[i][mode]) for i in indices),
            'all_four_raw':sum(len(rows[i][mode])==4 and all(r['raw'] for r in rows[i][mode]) for i in indices),
            'none_evaluated':sum(not rows[i][mode] for i in indices)}

def main():
    p=json.loads((D/'PRIVATE_results.json').read_text());o=json.loads((D/'public_summary.json').read_text()) if (D/'public_summary.json').exists() else None;assert p['state']=='COMPLETE' and (o is None or not o['invalid'])
    assert sha(D/'fixed_pool_nonlinear.py')==p['source_hash'] and sha(D/'LOCK.md')==p['lock_hash']
    if o is not None: assert p['source_hash']==o['source_sha256'] and p['lock_hash']==o['lock_sha256']
    lockfiles=[x.split(maxsplit=1) for x in (D/'INPUT_LOCK.sha256').read_text().splitlines()];assert all(sha(D/f)==h for h,f in lockfiles)
    fd,fdpass,aid,sup,keys,counts,hist=geometry(p);I=np.flatnonzero(sup).tolist();assert set(map(int,p['pilot']))==set(I)
    pv=np.full_like(fd,np.nan)
    for i in I:
        r=p['pilot'][str(i)];verify_rec(r,i,FULL,PSEED,256,'pilot');pv[i]=r['metrics']
    ps=np.all(pv[I]>=STRICT,axis=1);pr=np.all(pv[I]>=RAW,axis=1)
    pp={'all_eligible':len(I),'strict':int(ps.sum()),'raw':int(pr.sum()),'fd_strict':int(fdpass[I].sum()),'strict_nl_old_fd_reject':int((ps&~fdpass[I]).sum()),'strict_fd_only':int((~ps&fdpass[I]).sum())}
    if o is not None: assert all(o['pilot'][k]==v for k,v in pp.items())
    def select(i,s):return sorted(map(int,i),key=lambda j:(-float(s[j]),keys[j],j))[:2]
    fvs=score(fd);pvs=score(pv);d={a:select(np.flatnonzero(sup&~fdpass&(aid==j)),pvs) for j,a in enumerate(AREAS)};f={a:select(np.flatnonzero(sup&(aid==j)),fvs) for j,a in enumerate(AREAS)}
    U=sorted(set(sum(d.values(),[])+sum(f.values(),[]))); assert len(U)<=12 and all(len(v)==2 for v in [*d.values(),*f.values()])
    lock=json.loads((D/'PRIVATE_SHORTLIST_LOCK.json').read_text());assert sha(D/'PRIVATE_SHORTLIST_LOCK.json')==p['shortlist_sha256'] and lock==p['shortlist']
    assert lock['direct']==d and lock['comparator']==f and lock['union']==U and tuple(lock['confirmation_seeds'])==HSEEDS
    records=p['confirmation'];pos=0;rows={i:{m:[] for m in MODES} for i in U}
    def use(i,m,seed):
        nonlocal pos
        assert pos<len(records),'omitted expected confirmation';r=records[pos];pos+=1;verify_rec(r,i,m,seed,2000,STAGES[m]);rows[i][m].append(r);return r['strict']
    for i in U:
        for seed in HSEEDS:use(i,FULL,seed)
    survivors=[i for i in U if all(r['strict'] for r in rows[i][FULL])]
    admitted=[]
    for i in survivors:
        good=True
        for m in (KIT,UPPER):
            for seed in HSEEDS:
                good=use(i,m,seed)
                if not good:break
            if not good:break
        if good:admitted.append(i)
    assert pos==len(records),'unplanned extra confirmation'
    groups={'direct_fd_reject':sum(d.values(),[]),'fd_comparator':sum(f.values(),[]),'union':U}
    overlap=len(set(groups['direct_fd_reject'])&set(groups['fd_comparator']))
    if o is not None: assert o['selection_overlap']==overlap and o['unique_confirmation_rows']==len(U)
    summaries={}
    for arm,idx in groups.items():
        aout=(o['union'] if arm=='union' else o['arms'][arm]) if o is not None else None;ag={}
        for mode,label in [(FULL,'full_residual'),(KIT,'kit_area'),(UPPER,'upper_adverse')]:
            cnt=stage_counts(rows,idx,mode)
            if aout is not None: assert all(aout[label][k]==v for k,v in cnt.items())
            ag[label]=cnt
        if aout is not None:
            assert aout['selected_count']==len(idx) and aout['fd_strict_selected_count']==int(fdpass[idx].sum()) and aout['full_residual_survivors']==sum(i in survivors for i in idx) and aout['strict_all_modes_and_tapes']==sum(i in admitted for i in idx)
            assert aout['selection_counts_by_area']=={a:sum(aid[i]==j for i in idx) for j,a in enumerate(AREAS)}
        ag['by_area']={a:{'selected':int(sum(aid[i]==j for i in idx)),'full_residual_all_four_strict':int(sum(aid[i]==j for i in idx if i in survivors)),'strict_all_12':int(sum(aid[i]==j for i in idx if i in admitted)),'full_residual_all_four_raw':int(sum(aid[i]==j for i in idx if len(rows[i][FULL])==4 and all(r['raw'] for r in rows[i][FULL])))} for j,a in enumerate(AREAS)}
        summaries[arm]=ag
    attempt={'pilot':len(I),**{STAGES[m]:sum(len(rows[i][m]) for i in U) for m in MODES}};cost={k:v*(256 if k=='pilot' else 2000) for k,v in attempt.items()}
    assert sum(cost.values())<=360192
    gate='ADMISSIBLE_MODEL_ONLY_FOR_ARCHIVE_CHECK' if admitted else 'HOLD'
    if o is not None:
        assert attempt==o['attempted_helper_calls'] and cost==o['charged_draws_by_stage'] and sum(cost.values())==o['charged_draws_total'] and o['fd_comparator_reconstruction_deterministic_scenarios']==282*50
        assert o['new_fd_rejected_strict_full_residual_survivors']==sum(not fdpass[i] for i in survivors) and o['new_fd_rejected_strict_all_modes_survivors']==sum(not fdpass[i] for i in admitted) and o['all_strict_gate_pass_rows']==len(admitted) and o['gate']==gate
    return dict(scope='Independent read-only geometry, fixed shortlist, full confirmation, stage and aggregate recount; no model fit or helper rerun; no per-row data',geometry_arm_counts=counts,eligible=len(I),eligible_by_area={a:int((sup&(aid==j)).sum()) for j,a in enumerate(AREAS)},historical_five_fd_abs_max=hist,input_locks_match=len(lockfiles),pilot=pp,selection_exact=True,no_posthoc_substitution=True,full_holdout_complete=True,adverse_first_fail_exact=True,stage_counts_exact=True,selected_union=len(U),selection_overlap=overlap,arm_summaries=summaries,attempted_helper_calls=attempt,charged_draws_by_stage=cost,charged_draws_total=sum(cost.values()),deterministic_fd_scenarios=282*50,gate=gate,new_fd_rejected_strict_full_residual_survivors=int(sum(not fdpass[i] for i in survivors)),new_fd_rejected_strict_all_modes_survivors=int(sum(not fdpass[i] for i in admitted)),public_summary_compared=o is not None)
if __name__=='__main__':
    print(json.dumps(main(),indent=2,allow_nan=False))
