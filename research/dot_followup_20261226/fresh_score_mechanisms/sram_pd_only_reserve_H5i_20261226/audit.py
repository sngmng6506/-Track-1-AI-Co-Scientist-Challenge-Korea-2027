"""H5i fixed one-arm PD-only tradeoff. Local only, authorized kit needed."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,itertools,hashlib,time,copy
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent; B=HERE.parent
H=B/'sram_pg_reserve_policy_20261226';sys.path.insert(0,str(H))
import reserve_policy as hp
dev=hp.dev;old=hp.old
MODES=hp.MODES; PRIMARY=hp.PRIMARY; SEEDS=hp.SEEDS; N=hp.N
from pool import setup_nn, nn_ratio
U=BASE=ALT=SUP=GEOM=AREAS=None
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def check_locks():
    files=[H/'PRIVATE_POLICY_LOCK.json',H/'PRIVATE_panels.json',H/'public_summary.json',H/'reserve_policy.py',
           dev.HERE/'pg_intermediate.py',dev.HERE/'PRIVATE_panels.json',B/'task1_vt_offset'/'checkpoint_private']
    assert N==2000 and len(SEEDS)==4 and len(MODES)==3 and len(PRIMARY)==2
    for line in (H/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1); assert sha(H/p)==h,p
    for line in (dev.HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1); assert sha(dev.HERE/p)==h,p
def setup():
    global U,BASE,ALT,SUP,GEOM,AREAS
    check_locks();dev.initialize()
    lock=readj(H/'PRIVATE_POLICY_LOCK.json')
    pol,uni,mem=hp.selections();assert pol==lock['policies'] and uni==lock['union'] and mem==lock['memberships']
    U=mem['reserve'];assert len(U)==5 and len(set(U))==5
    rr=[uni[i] for i in U];GEOM=np.stack([dev.X['geometry'][z['cell']] for z in rr])
    BASE=np.stack([dev.W[z['area_index'],z['cell']] for z in rr]);ALT=BASE.copy();ALT[:,1]-=1.;ALT[:,3]-=1.
    assert np.array_equal(BASE[:,1],BASE[:,3]) and np.array_equal(BASE[:,2],BASE[:,4])
    assert np.array_equal(ALT[:,[0,2,4]],BASE[:,[0,2,4]])
    assert np.array_equal(ALT[:,[1,3]],BASE[:,[1,3]]-1.)
    before=old.sram_area(BASE[:,2],BASE[:,1],BASE[:,0]);after=old.sram_area(ALT[:,2],ALT[:,1],ALT[:,0]);AREAS=100*(1-before/old.A0)
    assert np.array_equal(before,after)
    assert np.allclose(AREAS,100*np.array([z['saving'] for z in rr]),rtol=0,atol=1e-12)
    lo,hi=old.BOUNDS['W'];legal=(ALT>=lo).all(1)&(ALT<=hi).all(1)
    geom_legal=np.logical_and.reduce(old.valid_geometry(GEOM))
    _,pars=setup_nn()
    SUP=np.column_stack([nn_ratio(GEOM,ALT[:,j],p,pars) for j,p in enumerate(old.POL)])<=1+1e-12
    stat={'legal_rows':int((legal&geom_legal).sum()),'same_area_rows':5,'all_role_nn_supported_rows':int(SUP.all(1).sum())}
    prior=readj(H/'PRIVATE_panels.json');lookup={}
    for r in prior:
        assert r['valid'];key=(r['mode'],r['seed_index'],r['union_slot']);assert key not in lookup;lookup[key]=r
    assert len(lookup)==84
    return stat,lookup
def job_one(job):
    mode,j,k=job; m=copy.copy(dev.MODEL);m.avt_mode=mode;m.avt=dev.A[mode].copy()
    d=dict(zip(old.DEV_KEYS,GEOM[k].tolist())); w=ALT[k];obs=old.Audit(m)
    rec={'mode':mode,'seed_index':j,'slot':k,'valid':False}
    try:
        y=old.sram_mc(obs,d,float(w[2]),float(w[1]),float(w[0]),N,np.random.default_rng(SEEDS[j]))
        assert obs.n==5 and all(np.asarray(z).shape==(N,) and np.isfinite(z).all() for z in y.values())
        assert np.array_equal(y['wm'],y['vm']-y['vw']) and np.array_equal(y['rm'],y['vm']-y['v0'])
        assert (y['iread']>=0).all()
        assert all((y[z]>=0).all() and (y[z]<=old.SPEC['VDD_V'] if 'VDD_V' in old.SPEC else y[z]<=.65).all() for z in ('vm','vw','v0'))
        val=np.array([1e3*old.mean_minus_6sigma(y['rm']),1e3*old.mean_minus_6sigma(y['wm']),1e6*np.median(y['iread'])]);assert np.isfinite(val).all()
        rec.update(valid=True,metrics=val.tolist(),tape=obs.h.hexdigest(),box_exit=int(obs.mask.sum()))
    except (AssertionError,ValueError,FloatingPointError,OverflowError) as e:rec['error']=type(e).__name__
    return rec
def summary(records,lookup,stat):
    out={'scope':'fixed one-shot PD/PD2−1 nm on 5 prior H5h reserve inputs, model-only paired same existing H5h tapes, no fit/adoption','static':stat,'calls':len(records),'modeled_draws':N*len(records),'invalid':sum(not x['valid'] for x in records),'adoption':False,'actual_score_verified':False}
    if len(records)!=60 or out['invalid']:
        out['gate']='HOLD_INVALID_STOP'; return out
    a=np.empty((3,4,5,3));b=np.empty_like(a);seen=set();tapes={}
    for r in records:
        m,j,k=r['mode'],r['seed_index'],r['slot'];i=MODES.index(m);key=(i,j,k);assert key not in seen;seen.add(key)
        p=lookup[m,j,U[k]];assert r['tape']==p['tape']
        if j in tapes: assert r['tape']==tapes[j]
        else:tapes[j]=r['tape']
        a[key]=p['metrics'];b[key]=r['metrics']
    assert len(seen)==60 and len(set(tapes.values()))==4
    raw=lambda x:(x>=old.THRESHOLDS['raw']).all(-1)
    strict=lambda x:(x>=old.THRESHOLDS['strict']).all(-1)
    pi=[MODES.index(x) for x in PRIMARY]
    pa,pb=raw(a)[pi].all(0),raw(b)[pi].all(0)
    st=lambda q:{'joint_raw_counts':[int(z.sum()) for z in q],'joint_raw_all4_members':int(q.all(0).sum()),'any_tapes':int(q.any(1).sum()),'best_area_each_tape_pct':[float(AREAS[z].max()) if z.any() else 0 for z in q]}
    def ceiling(x,rd):
        mm=x[pi,:,:,:2].min((0,3)); ii=x[pi,:,:,2].min(0); q=ii>=rd
        if not q.any(1).all():return None
        return float(np.where(q,mm,-np.inf).max(1).min())
    ceils={str(rd):{'old':ceiling(a,rd),'new':ceiling(b,rd)} for rd in (30,31,32)}
    loss=int((pa&~pb).sum());gain=int((~pa&pb).sum());delta=b-a
    per={}
    for i,m in enumerate(MODES):
        per[m]={'raw_old_count':int(raw(a)[i].sum()),'raw_new_count':int(raw(b)[i].sum()),'strict_old_count':int(strict(a)[i].sum()),'strict_new_count':int(strict(b)[i].sum()),
                'raw_old_all4':int(raw(a)[i].all(0).sum()),'raw_new_all4':int(raw(b)[i].all(0).sum()),
                'paired_metric_change_mean':[float(x) for x in delta[i].mean((0,1))],
                'paired_metric_change_min':[float(x) for x in delta[i].min((0,1))],
                'paired_metric_change_max':[float(x) for x in delta[i].max((0,1))],
                'raw_new_vs_old_gains':int((~raw(a)[i]&raw(b)[i]).sum()),
                'raw_new_vs_old_losses':int((raw(a)[i]&~raw(b)[i]).sum())}
    old_a30=ceils['30']['old'];new_b30=ceils['30']['new']
    all12raw_old=int(raw(a).all((0,1)).sum());all12raw_new=int(raw(b).all((0,1)).sum())
    oldguard=(AREAS>=2.5-1e-12)&SUP.all(1)
    gate=loss==0 and pa.any(1).all() and pb.any(1).all() and new_b30 is not None and old_a30 is not None and new_b30>=old_a30+2
    out.update(metric_order=old.METRICS,modeled_paired_tapes=4,observed_same_tape_hashes_verified=True,old=st(pa),new=st(pb),preferred_losses=loss,preferred_gains=gain,common_margin_loss_ceiling_mV=ceils,modes=per,
               all12_raw_old=all12raw_old,all12_raw_new=all12raw_new,
               all12_strict_circuit_old=int(strict(a).all((0,1)).sum()),all12_strict_circuit_new=int(strict(b).all((0,1)).sum()),
               old_full_guard_old=int((strict(a).all((0,1))&oldguard).sum()),old_full_guard_new=int((strict(b).all((0,1))&oldguard).sum()),
               gate='PASS_RETROSPECTIVE_ONE_CONFIRMATION_ONLY' if gate else 'HOLD_STOP')
    return out
def main():
    assert not (HERE/'PRIVATE_STAGE1.json').exists()
    stat,lookup=setup();print('LOCK_STATIC',stat,flush=True)
    if min(stat.values())<5:
        (HERE/'public_summary.json').write_text(json.dumps({'scope':'static gate only','static':stat,'gate':'HOLD_STATIC_STOP','calls':0},indent=2)+'\n');return
    # Input binding stays private.
    (HERE/'PRIVATE_BINDING.json').write_text(json.dumps({'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'archive_sha256':sha(H/'PRIVATE_panels.json'),'base_fingerprint':hashlib.sha256(BASE.tobytes()+GEOM.tobytes()).hexdigest(),'new_fingerprint':hashlib.sha256(ALT.tobytes()+GEOM.tobytes()).hexdigest(),'prior_membership':U},indent=2)+'\n')
    jobs=list(itertools.product(MODES,range(4),range(5)));t=time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as ex:res=list(ex.map(job_one,jobs,chunksize=1))
    (HERE/'PRIVATE_STAGE1.json').write_text(json.dumps(res,allow_nan=False)+'\n')
    out=summary(res,lookup,stat)
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False),flush=True);print('wall',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
