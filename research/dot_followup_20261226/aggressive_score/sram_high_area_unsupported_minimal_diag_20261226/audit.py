"""Four exact legal-but-unsupported minimal directions; model-only exploratory."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,itertools,copy,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent
R=P/'sram_pg_reserve_policy_20261226';D=P/'sram_pg_intermediate_area_20261226';T=P/'sram_high_area_trust_projection_20261226';M=P/'sram_reviewer_mixed_portfolio_20261226'
sys.path.insert(0,str(R))
import reserve_policy as rp
dev=rp.dev;old=rp.old;PRIMARY=rp.PRIMARY;MODES=rp.MODES;N=old.NMC
DEVSEEDS=dev.SEEDS;FRESH=(202612267109,202612267110,202612267111,202612267112)
ROWS=[];SEEDS=DEVSEEDS
KIT=Path('track1_in/extracted/2_참가자_스타터키트').resolve()
def check(x,msg):
    if not bool(x):raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,o):q=p.with_suffix('.tmp');q.write_text(json.dumps(o,allow_nan=False,indent=2));q.replace(p)
def key(z):return np.r_[z['geometry'],z['widths']].astype('<f8').tobytes()
def group(z):return tuple(z['geometry'])
def helper(job):
    mode,j,k=job;z=ROWS[k];m=copy.copy(dev.MODEL);m.avt_mode=mode;m.avt=dev.A[mode].copy()
    des=dict(zip(old.DEV_KEYS,z['geometry']));w=z['widths'];obs=old.Audit(m);r={'mode':mode,'seed_index':j,'slot':k,'valid':False}
    try:
        y=old.sram_mc(obs,des,float(w[2]),float(w[1]),float(w[0]),N,np.random.default_rng(SEEDS[j]))
        check(obs.n==5 and all(np.asarray(v).shape==(N,) and np.isfinite(v).all()for v in y.values()),'invalid call')
        check(np.array_equal(y['wm'],y['vm']-y['vw']) and np.array_equal(y['rm'],y['vm']-y['v0']),'identity')
        v=np.array([1e3*old.mean_minus_6sigma(y['rm']),1e3*old.mean_minus_6sigma(y['wm']),1e6*np.median(y['iread'])]);check(np.isfinite(v).all(),'metric')
        r.update(valid=True,metrics=v.tolist(),tape=obs.h.hexdigest(),box_exit=int(obs.mask.sum()))
    except (AssertionError,ValueError,FloatingPointError,OverflowError)as e:r['error']=type(e).__name__
    return r
def bank(jobs,fn):
    rows=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork'))as pool:
        for z in pool.map(helper,jobs,chunksize=1):
            rows.append(z)
            if len(rows)%4==0 or not z['valid']:atomic(fn,rows);print('CALLS',len(rows),'of',len(jobs),flush=True)
    atomic(fn,rows);return rows
def recorded_dev(current):
    out=np.empty((2,4,len(current),3));boxes=np.empty((2,4,len(current)),int);seen=set();tapes={};lookup={(z['area_index'],z['cell']):k for k,z in enumerate(current)}
    for r in read(D/'PRIVATE_panels.json'):
        mode=r['mode'];j=r['seed_index'];c=r['cell']
        if mode not in PRIMARY:continue
        check(r['complete'] and len(r['records'])==6,'old panel')
        for a,v in enumerate(r['records']):
            if (a,c) not in lookup:continue
            check(v['valid'],'invalid incumbent prior')
            k=lookup[a,c];z=(PRIMARY.index(mode),j,k);check(z not in seen,'duplicate incumbent');seen.add(z)
            out[z]=v['metrics'];boxes[z]=v['box'];h=tapes.setdefault(j,v['tape']);check(h==v['tape'],'old paired tape')
    check(len(seen)==2*4*len(current) and len(set(tapes.values()))==4 and np.isfinite(out).all(),'incumbent archive complete')
    return out,boxes,tapes
def vals(records,K,slots,tapes=None):
    a=np.empty((2,4,K,3));b=np.empty((2,4,K),int);seen=set();t=dict(tapes or {});km={z:k for k,z in enumerate(slots)}
    for r in records:
        z=(PRIMARY.index(r['mode']),r['seed_index'],km[r['slot']]);check(z not in seen and r['valid'],'invalid/duplicate recorded')
        seen.add(z);a[z]=r['metrics'];b[z]=r['box_exit'];h=t.setdefault(z[1],r['tape']);check(h==r['tape'],'paired tapes differ')
    check(len(seen)==2*4*K and len(set(t.values()))==4 and np.isfinite(a).all(),'metrics complete')
    return a,b,t
def summary(a,ids,rows,boxes):
    z=a[:,:,ids];areas=100*np.array([rows[i]['saving']for i in ids]);raw=(z>=old.THRESHOLDS['raw']).all(-1);j=raw.all(0)
    strict=(z>=old.THRESHOLDS['strict']).all(-1).all(0)
    best=[float(areas[q].max())if q.any()else 0. for q in j]
    return dict(area_histogram_pct={str(round(float(v),6)):int((areas==v).sum())for v in sorted(set(areas))},
        actual_rows=len(ids),geometry_groups=len({group(rows[i])for i in ids}),unsupported_rows=sum(not rows[i]['nominal_support']for i in ids),
        passing_counts=j.sum(1).astype(int).tolist(),best_area_pct=best,any_feasible_tapes=int(j.any(1).sum()),
        worst_best_area_pct=min(best),mean_best_area_pct=float(np.mean(best)),minimum_passing_slots=int(j.sum(1).min()),total_passing_slots=int(j.sum()),
        fixed_all8_primary_raw_rows=int(j.all(0).sum()),primary_strict_circuit_all8_rows=int(strict.all(0).sum()),full_old_strict_admission=0,
        modeled_any_input_box_exit_mean_pct=float(100*boxes[:,:,ids].mean()/N))
def obj(z):return (z['worst_best_area_pct'],z['mean_best_area_pct'],z['minimum_passing_slots'],z['total_passing_slots'],z['geometry_groups'])
def gate(a,b):return a['any_feasible_tapes']>=b['any_feasible_tapes'] and a['worst_best_area_pct']>=b['worst_best_area_pct']-1e-12 and (a['worst_best_area_pct']-b['worst_best_area_pct']>=.25-1e-12 or a['mean_best_area_pct']-b['mean_best_area_pct']>=.25-1e-12)
def main():
    global ROWS,SEEDS
    t=time.monotonic();check(tuple(DEVSEEDS)==(2026122621,2026122622,2026122623,2026122624) and N==2000,'original bank')
    check(not(set(FRESH)&(set(DEVSEEDS)|set(old.SEEDS)|set(rp.SEEDS)|set(rp.port.SEEDS))),'fresh seeds overlap')
    paths=[]
    for line in (R/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);f=(R/p).resolve();check(sha(f)==h,'prior source binding');paths.append(f)
    paths.extend((T/'PRIVATE_INPUT_LOCK.json',T/'LOCK.md',T/'input_check.py',M/'PRIVATE_POLICY_LOCK.json',D/'PRIVATE_panels.json',H/'LOCK.md',Path(__file__)))
    before={str(f):sha(f) for f in paths}
    tr=read(T/'PRIVATE_INPUT_LOCK.json');orig=read(M/'PRIVATE_POLICY_LOCK.json');check(tr['current']==orig['policies']['mixed'],'incumbent membership')
    check(tr['prior_mixed_lock_sha256']==sha(M/'PRIVATE_POLICY_LOCK.json') and tr['original_dev_private_sha256']==sha(D/'PRIVATE_panels.json'),'original lock lineage')
    new=[r for r in tr['rows']if r['fraction']==.25]
    check(len(new)==4 and all(r['nominal_legal'] and not r['nominal_support']for r in new),'exact planned four legal/out-support')
    dev.initialize()
    current=orig['policies']['mixed'];C=[]
    for r in current:
        a,c=r['area_index'],r['cell'];check(dev.SUP[a,c],'incumbent nominal support')
        C.append(dict(geometry=dev.X['geometry'][c].tolist(),widths=dev.W[a,c].tolist(),saving=r['saving'],nominal_support=True))
    high=[r for r in C if r['saving']==.02];check(len(high)==1,'incumbent high')
    sys.path.insert(0,str(KIT))
    from mbcfet_kit.compact import DEV_KEYS,BOUNDS,CPP,S_SP,sram_area,process_ok,SPEC
    ref=SPEC['reference_sram'];a0=sram_area(ref['W_PU'],ref['W_PD'],ref['W_PG'])
    for r in new:
        g=np.asarray(r['geometry']);w=np.asarray(r['widths']);lo,hi=BOUNDS['W'];bounds=np.array([BOUNDS[k]for k in DEV_KEYS])
        check(np.all((g>=bounds[:,0])&(g<=bounds[:,1])) and np.all((w>=lo)&(w<=hi)) and process_ok(dict(zip(DEV_KEYS,g))),'nominal legality')
        check(abs(1-sram_area(w[2],w[1],w[0])/a0-r['saving'])<=1e-12,'area recipe')
        check(tuple(g)!=tuple(high[0]['geometry']),'no geometry change')
    ROWS=C+new;check(len({key(z)for z in ROWS})==9,'exact actual rows distinct')
    # Existing input-only q90 support recomputed independently, explicitly fail all four.
    from pool import setup_nn,nn_ratio
    _,pars=setup_nn();g=np.array([r['geometry']for r in new]);w=np.array([r['widths']for r in new])
    sup=(np.column_stack([nn_ratio(g,w[:,j],p,pars)for j,p in enumerate(old.POL)])<=1+1e-12).all(1)
    check(not sup.any(),'unexpected empirical support success')
    atomic(H/'PRIVATE_FOUR_ARM_LOCK.json',dict(rows=ROWS,incumbent_ids=list(range(5)),speculative_ids=list(range(5,9)),dev_seeds=DEVSEEDS,fresh_seeds=FRESH,private_bindings=before))
    frozen=sha(H/'PRIVATE_FOUR_ARM_LOCK.json')
    av,bv,tt=recorded_dev(current)
    jobs=list(itertools.product(PRIMARY,range(4),range(5,9)));check(len(jobs)==32,'dev budget')
    records=bank(jobs,H/'PRIVATE_dev_panels.json');invalid=sum(not z['valid']for z in records)
    out=dict(scope='Legal but support-failed model-only diagnostic; not eligible for final adoption',dev_calls=len(records),modeled_development_draws=len(records)*N,invalid_dev_calls=invalid,
        speculative_rows=4,support_fail_rows=4,incumbent_rows=5,adopted=False,official_score_verified=False)
    if invalid:
        out.update(decision='HOLD_INVALID_STOP',fresh_calls=0);atomic(H/'aggregate_public_safe.json',out);return
    nv,nb,tt2=vals(records,4,range(5,9),tt);full=np.concatenate([av,nv],axis=2);boxes=np.concatenate([bv,nb],axis=2)
    ci=tuple(range(5));cm=summary(full,ci,ROWS,boxes);fallback=[i for i in ci if ROWS[i]['saving']==.0125][0];champ=[i for i in ci if ROWS[i]['saving']==.02][0]
    j=(full>=old.THRESHOLDS['raw']).all(-1).all(0);best=None;bestids=None;count=0
    for ids in itertools.combinations(range(9),5):
        if fallback not in ids or champ not in ids:continue
        if len({group(ROWS[i])for i in ids})<4:continue
        if not any(i in ci and group(ROWS[i])!=group(ROWS[fallback]) and ROWS[i]['saving']<=.015 and j[:,i].all() for i in ids):continue
        z=summary(full,ids,ROWS,boxes)
        if z['any_feasible_tapes']!=4:continue
        count+=1
        if best is None or obj(z)>obj(best) or (obj(z)==obj(best) and ids<bestids):best=z;bestids=ids
    check(best is not None,'no admissible portfolio')
    arm_results=[]
    for i in range(5,9):
        r=ROWS[i];a=full[:,:,i];arm_results.append(dict(direction=r['direction'],fraction=r['fraction'],saving_pct=100*r['saving'],nominal_legal=True,nominal_support=False,
            primary_joint_raw_passing_tapes=int(j[:,i].sum()),raw_by_mode_counts={mode:int((a[k]>=old.THRESHOLDS['raw']).all(-1).sum())for k,mode in enumerate(PRIMARY)},
            worst_joint_margin_mV=float(a[...,:2].min()),worst_read_slack_uA=float(a[...,2].min()-30),
            mean_modeled_box_exit_pct=float(boxes[:,:,i].mean()/N*100)))
    gd=bool(gate(best,cm));out.update(incumbent_dev=cm,best_exploratory_dev=best,arms=arm_results,admissible_portfolios=count,material_dev_gate=gd)
    check(sha(H/'PRIVATE_FOUR_ARM_LOCK.json')==frozen and before=={str(f):sha(f)for f in paths},'immutable input/')
    if not gd:
        out.update(decision='STOP_NO_MATERIAL_DEV_GAIN',fresh_calls=0)
    else:
        # Preserve exact one exploratory roster before new seed evaluations.
        atomic(H/'PRIVATE_FRESH_POLICY_LOCK.json',dict(incumbent_ids=ci,exploratory_ids=bestids,source_lock_sha256=frozen,dev_panel_sha256=sha(H/'PRIVATE_dev_panels.json'),fresh_seeds=FRESH))
        unionids=sorted(set(ci)|set(bestids));SEEDS=FRESH;jobs=list(itertools.product(PRIMARY,range(4),unionids));check(len(jobs)<=80,'fresh budget')
        rec=bank(jobs,H/'PRIVATE_fresh_panels.json');invalid2=sum(not z['valid']for z in rec)
        out.update(fresh_calls=len(rec),fresh_modeled_draws=len(rec)*N,invalid_fresh_calls=invalid2)
        if invalid2:out.update(decision='HOLD_INVALID_FRESH_STOP')
        else:
            fv,fb,_=vals(rec,len(unionids),unionids);fr=[ROWS[i]for i in unionids];ix={i:j for j,i in enumerate(unionids)}
            c=summary(fv,[ix[i]for i in ci],fr,fb);b=summary(fv,[ix[i]for i in bestids],fr,fb)
            out.update(incumbent_fresh=c,exploratory_fresh=b,material_fresh_gate=bool(gate(b,c)),decision='MODEL_ONLY_UNSUPPORTED_DISTINCTION_STOP' if gate(b,c) else 'HOLD_NO_FRESH_DISTINCTION_STOP')
    out['wall_s']=time.monotonic()-t;atomic(H/'aggregate_public_safe.json',out);print('DONE',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
