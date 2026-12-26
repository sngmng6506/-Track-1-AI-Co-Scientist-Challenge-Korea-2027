"""Fixed archive nested-draw evaluation budget comparison; supplied helper only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import copy, hashlib, importlib.util, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE=Path(__file__).resolve().parent
B=HERE.parent
PRIOR=B/'sram_pareto_search_20261226'
spec=importlib.util.spec_from_file_location('racing_prior_search', PRIOR/'audit.py')
base=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=base
spec.loader.exec_module(base)
SIZES=(256,512,1024,2000)
PRIMARY=tuple(base.PRIMARY)
MODES=tuple(base.MODES)
THR=np.array([0.,0.,30.])
SCALE=np.array([5.,20.,20.,10.])
DEVSEED=2026122609101
HOLDSEEDS=(2026122609102,2026122609103,2026122609104,2026122609105)
N=2000
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(name,d): (HERE/name).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def entry(p):return str(p.relative_to(B.parent))
def validate_archive():
    p=json.loads((PRIOR/'PRIVATE_PILOT.json').read_text())
    assert p['protocol_sha256']==sha(PRIOR/'LOCK.md')
    for line in (PRIOR/'LOCK_SOURCE.sha256').read_text().splitlines():
        h,f=line.split(maxsplit=1);assert sha(B.parent/f)==h
    base.setup()
    rows=p['rows'];assert set(rows)=={'sobol','pareto'} and all(len(v)==64 for v in rows.values())
    a=[tuple(r['x']) for r in rows['sobol']];b=[tuple(r['x']) for r in rows['pareto']]
    assert len(set(a))==len(set(b))==64 and a[:16]==b[:16] and len(set(a)&set(b))==16
    union=[];seen={};bindings={}
    for name in ('sobol','pareto'):
        bindings[name]=[]
        for r in rows[name]:
            assert r['valid']
            x=np.asarray(r['x'],float);q=np.asarray(r['q'],float)
            rec,why=base.decode(q);assert why is None and rec is not None
            xx,area,nn=rec
            assert np.array_equal(xx,x) and abs(area-r['area'])<1e-12 and abs(nn-r['nn_max'])<1e-12
            if tuple(x) not in seen:
                seen[tuple(x)]=len(union);union.append(r)
            else:
                u=union[seen[tuple(x)]]
                assert r==u
            bindings[name].append(seen[tuple(x)])
    assert len(union)==112 and bindings['sobol']==list(range(64)) and bindings['pareto'][:16]==list(range(16))
    assert bindings['pareto'][16:]==list(range(64,112))
    # All saved tapes remain distinct from this experiment; compare hash, not merely seed labels.
    oldtapes={v['tape'] for r in union for v in r['results']}
    oldh=json.loads((PRIOR/'PRIVATE_HOLDOUT.json').read_text())
    oldtapes.update(v['tape'] for v in oldh['records'])
    oldp=json.loads((base.HH/'PRIVATE_panels.json').read_text())
    oldtapes.update(v['tape'] for v in oldp)
    assert len(oldtapes)==9
    assert not (set(HOLDSEEDS)|{DEVSEED}) & (set(oldh['seeds'])|{base.PILOTSEED}|set(base.hp.SEEDS))
    return union,bindings,oldtapes
def metric(y,k):
    return [1e3*base.mean_minus_6sigma(y['rm'][:k]),
            1e3*base.mean_minus_6sigma(y['wm'][:k]),
            1e6*np.median(y['iread'][:k])]
def job(args):
    x,mode,seed,fullprefix=args
    x=np.asarray(x,float)
    m=copy.copy(base.MODEL);m.avt_mode=mode;m.avt=base.dev.A[mode].copy()
    obs=base.Inspect(m,N)
    g=dict(zip(base.old.DEV_KEYS,x[:7]));pu,pd,pg=x[7:]
    try:
        y=base.sram_mc(obs,g,float(pu),float(pd),float(pg),N,np.random.default_rng(seed))
        assert obs.i==5 and all(np.asarray(v).shape==(N,) and np.isfinite(v).all() for v in y.values())
        assert np.array_equal(y['rm'],y['vm']-y['v0']) and np.array_equal(y['wm'],y['vm']-y['vw']) and (y['iread']>=0).all()
        vals=[metric(y,k) for k in (SIZES if fullprefix else (N,))]
        assert np.isfinite(vals).all()
        return dict(valid=True,metrics=vals,tape=obs.tape.hexdigest(),box_exit=int(obs.exit.sum()))
    except (ValueError,AssertionError,FloatingPointError,OverflowError) as e:
        return dict(valid=False,error=type(e).__name__)
class Revealer:
    """Policy-visible prefix interface. Never passes unseen records to selector."""
    def __init__(self,paired,areas):
        self._paired=paired
        self._areas=areas
        self.used={}
        self.steps=[]
    def reveal(self,ids,k):
        assert k in SIZES and len(set(ids))==len(ids)
        assert all(self.used.get(i,0)<k for i in ids)
        prev=sum(self.used.get(i,0) for i in ids)
        rows={}
        for i in ids:
            z=self._paired[i,:,SIZES.index(k),:].min(0)
            o=np.r_[self._areas[i],z-THR]/SCALE
            rows[i]=dict(area=float(self._areas[i]),raw=bool((z>=THR).all()),
                         objective=o,violation=float(np.maximum(-o[1:],0).sum()))
            self.used[i]=k
        self.steps.append(dict(size=k,ids=list(ids),incremental_per_mode=len(ids)*k-prev))
        return rows
def choose(rows,k):
    assert len(rows)>=k
    pool=[i for i,r in rows.items() if r['raw']]
    out=[]
    if pool:
        i=min(pool,key=lambda i:(-rows[i]['area'],i));out.append(i);pool.remove(i)
    if pool and len(out)<k:
        i=min(pool,key=lambda i:(-min(rows[i]['objective'][1:]),-rows[i]['area'],i));out.append(i);pool.remove(i)
    while pool and len(out)<k:
        i=min(pool,key=lambda i:(-min(np.linalg.norm(rows[i]['objective']-rows[j]['objective']) for j in out),-rows[i]['area'],i))
        out.append(i);pool.remove(i)
    if len(out)<k:
        out+=sorted((i for i in rows if i not in out),key=lambda i:(rows[i]['violation'],-rows[i]['area'],i))[:k-len(out)]
    assert len(out)==k and len(set(out))==k
    return out
def stats(m,area):
    z=np.asarray(m);a=np.asarray(area);assert z.shape==(len(a),3)
    f=(z>=THR).all(-1);s=(z>=np.array(base.old.THRESHOLDS['strict'])).all(-1)
    return dict(rows=len(a),raw_feasible=int(f.sum()),best_feasible_area_pct=float(np.where(f,a,0).max()),
                preferred_strict_with_area=int((s&(a>=2.5-1e-12)).sum()),
                component_fail_counts=(z<THR).sum(0).tolist())
def confusion(part,full):
    x=np.asarray(part,bool);y=np.asarray(full,bool);assert x.shape==y.shape
    return dict(tp=int((x&y).sum()),fp=int((x&~y).sum()),fn=int((~x&y).sum()),tn=int((~x&~y).sum()))
def holdout(ex,union,selected,areas,oldtapes,devtape):
    ids=list(dict.fromkeys(selected['uniform']+selected['racing']))
    jobs=[(union[i]['x'],m,s,False) for i in ids for m in MODES for s in HOLDSEEDS]
    rr=list(ex.map(job,jobs,chunksize=1))
    out=dict(calls=len(rr),draws=N*len(rr),unique_rows=len(ids),invalid=sum(not r['valid'] for r in rr))
    writej('PRIVATE_HOLDOUT.json',dict(ids=ids,records=rr))
    if out['invalid']:
        return dict(**out,gate='HOLD_INVALID')
    Z=np.array([r['metrics'][0] for r in rr]).reshape(len(ids),3,4,3)
    tapes=np.array([r['tape'] for r in rr]).reshape(len(ids),3,4)
    assert (tapes==tapes[0,0][None,None,:]).all() and len(set(tapes[0,0]))==4
    assert not (set(tapes[0,0]) & (oldtapes|{devtape}))
    pi=[MODES.index(m) for m in PRIMARY];na=[j for j,m in enumerate(MODES) if m not in PRIMARY];assert len(na)==1
    pol={}
    for name,I in selected.items():
        Zs=Z[[ids.index(i) for i in I]];a=areas[I]
        raw=(Zs>=THR).all(-1);strict=(Zs>=np.array(base.old.THRESHOLDS['strict'])).all(-1);p=raw[:,pi].all(1)
        ba=np.where(p,a[:,None],0).max(0)
        pol[name]=dict(raw_preferred_by_tape=p.sum(0).tolist(),raw_preferred_any_tapes=int(p.any(0).sum()),
            raw_preferred_fixed_all_four=int(p.all(1).sum()),best_area_by_tape_pct=ba.tolist(),
            best_area_mean_pct=float(ba.mean()),best_area_worst_pct=float(ba.min()),
            raw_naive_by_tape=raw[:,na[0]].sum(0).tolist(),all12_raw=int(raw.all((1,2)).sum()),
            all12_strict=int(strict.all((1,2)).sum()),old_guard_count=int((strict.all((1,2))&(a>=2.5-1e-12)).sum()))
    a,b=pol['racing'],pol['uniform']
    ok=a['raw_preferred_any_tapes']>=b['raw_preferred_any_tapes'] and a['all12_strict']>=b['all12_strict'] and a['best_area_worst_pct']>=b['best_area_worst_pct']+.5
    return dict(**out,policies=pol,distinct_fresh_tapes=4,gate='PASS_CONDITIONAL_ONLY' if ok else 'HOLD_CONFIRMATION_STOP')
def main():
    assert not (HERE/'PRIVATE_DECISION.json').exists()
    t=time.monotonic()
    files=[PRIOR/'PRIVATE_PILOT.json',PRIOR/'PRIVATE_HOLDOUT.json',PRIOR/'LOCK.md',PRIOR/'audit.py',PRIOR/'LOCK_SOURCE.sha256',base.HH/'PRIVATE_POLICY_LOCK.json',base.HH/'PRIVATE_panels.json',HERE/'LOCK.md',HERE/'audit.py']
    before=[sha(p) for p in files]
    union,bindings,oldtapes=validate_archive()
    areas=np.array([r['area'] for r in union])
    print('LOCKED_112_INPUTS_VERIFIED',flush=True)
    jobs=[(r['x'],m,DEVSEED,True) for r in union for m in PRIMARY]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rec=[]
        for j,r in enumerate(ex.map(job,jobs,chunksize=1),1):
            rec.append(r)
            if j%32==0:print('DEVELOPMENT_HELPER_CALLS',j,flush=True)
        out=dict(scope='fixed existing 112 designs, conditioned helper-only nested-prefix budget audit; no new training, designs, adoption, physical safety or official score',
             candidates=112,paired_modes=list(PRIMARY),actual_dev_calls=len(rec),actual_dev_draw_memberships=len(rec)*N,
             development_seed_tapes=1,old_guard_unchanged=True,adopted=False,invalid_dev_calls=sum(not r['valid'] for r in rec),
             logical_budget_per_mode=dict(uniform=112*512,racing=112*256+28*(1024-256)+7*(2000-1024)),
             logical_budget_paired=dict(uniform=2*112*512,racing=2*(112*256+28*(1024-256)+7*(2000-1024))),
             confirmation=None)
        if out['invalid_dev_calls']:
            out['gate']='HOLD_INVALID';writej('public_summary.json',out);return
        devtape=rec[0]['tape'];assert {r['tape'] for r in rec}=={devtape} and devtape not in oldtapes
        paired=np.array([r['metrics'] for r in rec]).reshape(112,2,4,3)
        # Independent virtual policy decisions, future prefixes not visible.
        R0=Revealer(paired,areas);U=choose(R0.reveal(list(range(112)),512),5)
        R=Revealer(paired,areas);A=choose(R.reveal(list(range(112)),256),28)
        Bp=choose(R.reveal(A,1024),7);C=choose(R.reveal(Bp,2000),5)
        assert sum(R0.used.values())==57344 and sum(R.used.values())==57008
        assert set(C)<=set(Bp)<=set(A)
        selected=dict(uniform=U,racing=C)
        # Freeze decisions, then reveal full-fidelity summaries for controlled audit.
        writej('PRIVATE_SELECTION_LOCK.json',dict(selected=selected,uniform_steps=R0.steps,racing_steps=R.steps,
              archive_sha256=sha(PRIOR/'PRIVATE_PILOT.json'),code_sha256=sha(HERE/'audit.py'),lock_sha256=sha(HERE/'LOCK.md')))
        z=paired.min(1);full=z[:,-1]
        audit={}
        for name,I,vis in [('uniform',U,512),('racing',C,2000)]:
            vv=z[I,SIZES.index(vis)]
            ff=full[I]
            audit[name]=dict(visible=stats(vv,areas[I]),full2000=stats(ff,areas[I]),
                 confusion_vs_same_bank_2000=confusion((vv>=THR).all(-1),(ff>=THR).all(-1)))
        stages=[]
        for i,ids,k in [('all256',list(range(112)),256),('all512',list(range(112)),512),('promoted28',A,1024),('promoted7',Bp,2000)]:
            stages.append(dict(stage=i,revealed=stats(z[ids,SIZES.index(k)],areas[ids]),
              audit_full2000=stats(full[ids],areas[ids])))
        a=audit['racing']['full2000'];b=audit['uniform']['full2000']
        gate=bool(a['raw_feasible']>0 and (
              (a['raw_feasible']>=b['raw_feasible']+1 and a['best_feasible_area_pct']>=b['best_feasible_area_pct']-1e-12)
              or (a['best_feasible_area_pct']>=b['best_feasible_area_pct']+.5 and a['raw_feasible']>=b['raw_feasible'])))
        writej('PRIVATE_DECISION.json',dict(bindings=bindings,areas=areas.tolist(),paired_prefix_metrics=paired.tolist(),
               tape=devtape,archive_sha256=sha(PRIOR/'PRIVATE_PILOT.json'),selected=selected,uniform_steps=R0.steps,racing_steps=R.steps))
        out.update(policies=audit,stages=stages,dedup_selected_overlap=len(set(U)&set(C)),full_union2000=stats(full,areas),
                   development_gate=gate,gate='HOLD_DEVELOPMENT_STOP',old_guard_unknown_in_development=True)
        writej('public_summary.json',out)
        print('DEVELOPMENT',json.dumps(out),flush=True)
        if gate:
            assert json.loads((HERE/'PRIVATE_SELECTION_LOCK.json').read_text())['selected']==selected
            out['confirmation']=holdout(ex,union,selected,areas,oldtapes,devtape)
            out['gate']=out['confirmation']['gate']
        assert before==[sha(p) for p in files]
        out['wall_seconds']=round(time.monotonic()-t,3);out['prior_inputs_unchanged']=True
        writej('public_summary.json',out)
        print('FINAL',json.dumps(out),flush=True)
if __name__=='__main__':main()
