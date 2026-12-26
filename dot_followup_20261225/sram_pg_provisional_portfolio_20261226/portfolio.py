"""Fixed selected prior PG-width rows, independent confirmation; no new geometry."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,time,copy,itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent;B=HERE.parent
P=B/'sram_pg_intermediate_area_20261226'
sys.path.insert(0,str(P))
import pg_intermediate as dev
old=dev.old
SEEDS=(2026122631,2026122632,2026122633,2026122634)
MODES=dev.ARMS;PRIMARY=dev.PRIMARY
SAVINGS=dev.SAVINGS; N=old.NMC
SELECTED=None
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(v):
    z=np.asarray(v,float)
    if not z.size:return None
    assert np.isfinite(z).all()
    return {'min':float(z.min()),'mean':float(z.mean()),'median':float(np.median(z)),'max':float(z.max())}
def development():
    records=json.loads((P/'PRIVATE_panels.json').read_text())
    assert len(records)==60 and all(r['complete'] for r in records)
    v=np.empty((len(SAVINGS),3,4,5,3));seen=set()
    for r in records:
        i=MODES.index(r['mode']);j=r['seed_index'];c=r['cell']
        assert (i,j,c) not in seen and len(r['records'])==len(SAVINGS)
        seen.add((i,j,c))
        for a,it in enumerate(r['records']):
            assert it['valid'];v[a,i,j,c]=it['metrics']
    assert len(seen)==60 and np.isfinite(v).all()
    pi=np.array([MODES.index(m) for m in PRIMARY])
    raw=(v[:,pi]>=old.THRESHOLDS['raw']).all(-1).all((1,2))
    hist=json.loads((P/'public_summary.json').read_text())
    for a,s in enumerate(SAVINGS):
        assert int(raw[a].sum())==hist['conditions'][str(s)]['primary_raw_all8_cells']
        assert int((raw[a]&dev.SUP[a]).sum())==hist['conditions'][str(s)]['supported_primary_raw_all8_cells']
    group={}
    for c,g in enumerate(dev.X['geometry']):
        key=hashlib.sha256(np.ascontiguousarray(g,dtype='<f8').tobytes()).hexdigest()
        for a in np.flatnonzero(raw[:,c]&dev.SUP[:,c]):
            margin=float(v[a,pi,:,c,:2].min())
            group.setdefault(key,[]).append(dict(area_index=int(a),cell=int(c),saving=float(SAVINGS[a]),minimum_primary_margin_mV=margin))
    chosen=[sorted(r,key=lambda z:(-z['saving'],-z['minimum_primary_margin_mV'],z['cell'],z['area_index']))[0] for r in group.values()]
    chosen=sorted(chosen,key=lambda z:(z['cell'],z['area_index']))
    assert len(chosen)<=5
    assert all(raw[z['area_index'],z['cell']] and dev.SUP[z['area_index'],z['cell']] for z in chosen)
    return chosen,len(set(hashlib.sha256(np.ascontiguousarray(g,dtype='<f8').tobytes()).hexdigest() for g in dev.X['geometry']))
def run(job):
    mode,j,k=job; candidate=SELECTED[k];a=candidate['area_index'];c=candidate['cell']
    m=copy.copy(dev.MODEL);m.avt_mode=mode;m.avt=dev.A[mode].copy()
    des=dict(zip(old.DEV_KEYS,dev.X['geometry'][c].tolist()));w=dev.W[a,c]
    obs=old.Audit(m); out={'mode':mode,'seed_index':j,'slot':k,'valid':False}
    try:
        y=old.sram_mc(obs,des,float(w[2]),float(w[1]),float(w[0]),N,np.random.default_rng(SEEDS[j]))
        assert obs.n==5 and all(np.asarray(z).shape==(N,) and np.isfinite(z).all() for z in y.values())
        assert np.array_equal(y['wm'],y['vm']-y['vw']) and np.array_equal(y['rm'],y['vm']-y['v0'])
        v=np.array([1e3*old.mean_minus_6sigma(y['rm']),1e3*old.mean_minus_6sigma(y['wm']),1e6*np.median(y['iread'])])
        assert np.isfinite(v).all()
        out.update(valid=True,metrics=v.tolist(),box_exit=int(obs.mask.sum()),tape=obs.h.hexdigest())
    except (ValueError,AssertionError,FloatingPointError,OverflowError) as e:out['error']=type(e).__name__
    return out
def summarize(rows,selection,inputs,wall):
    K=len(selection);calls=len(rows);invalid=sum(not r['valid'] for r in rows);assert calls==K*12
    area_pct=100*np.array([z['saving'] for z in selection],float)
    out={'scope':'Frozen one-per-distinct-old-geometry selection from 30 completed development rows; data-supported primary + marginal-p95 stress, naive sensitivity; independent confirmation, model-only not physical yield/scorer truth. Old strict full admission unchanged.',
         'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'input_hashes':inputs,'selected_count':K,'eligible_distinct_development_geometry':K,
         'selected_area_histogram_pct':{str(float(a)):int((area_pct==a).sum()) for a in sorted(set(area_pct))},
         'seeds':SEEDS,'model_fitting_performed':False,'calls':calls,'modeled_draws':calls*N,'invalid_calls':invalid,
         'wall_seconds':wall,'nominal_supported_selected_count':K,'adoption':False}
    if invalid:
        out.update(gate='HOLD_INVALID');return out
    vals=np.empty((3,4,K,3));box=np.empty((3,4,K));tapes={};seen=set()
    for r in rows:
        i=MODES.index(r['mode']);j=r['seed_index'];k=r['slot'];assert (i,j,k) not in seen
        seen.add((i,j,k));vals[i,j,k]=r['metrics'];box[i,j,k]=r['box_exit']
        if j in tapes: assert r['tape']==tapes[j]
        else:tapes[j]=r['tape']
    assert len(seen)==calls and (not K or len(set(tapes.values()))==4)
    raw=(vals>=old.THRESHOLDS['raw']).all(-1);strict=(vals>=old.THRESHOLDS['strict']).all(-1)
    pi=np.array([MODES.index(m) for m in PRIMARY]);jraw=raw[pi].all(0);jstrict=strict[pi].all(0)
    all12raw=raw.all((0,1));all12strict=strict.all((0,1))
    oldgate=(area_pct>=2.5-1e-12)&all12strict
    def per_seed(z):
        return {'pass_counts':[int(y.sum()) for y in z],'best_observed_passing_area_pct':[float(area_pct[y].max()) if y.any() else 0.0 for y in z],
                'all_four_count':int(z.all(0).sum()),'any_four_count':int(z.any(0).sum()),'zero_pass_seeds':int((~z.any(1)).sum())}
    def ag(x):return {k:stat(x[...,i].ravel()) for i,k in enumerate(old.METRICS)}
    bymode={}
    for i,m in enumerate(MODES):
        bymode[m]={'raw':per_seed(raw[i]),'strict_circuit':per_seed(strict[i]),'metrics':ag(vals[i]),
                   'raw_component_fail_counts':{k:int((vals[i,:,:,j]<old.THRESHOLDS['raw'][j]).sum()) for j,k in enumerate(old.METRICS)},
                   'box_exit_pct':stat((100*box[i]/N).ravel())}
    groups={}
    for a in sorted(set(area_pct)):
        q=area_pct==a;groups[str(float(a))]={'selected_count':int(q.sum()),
            'primary_raw_all8':int((jraw.all(0)&q).sum()),'primary_strict_circuit_all8':int((jstrict.all(0)&q).sum()),
            'all12_raw':int((all12raw&q).sum()),'all12_strict_circuit':int((all12strict&q).sum()),
            'mode_raw_all4':{m:int((raw[i].all(0)&q).sum()) for i,m in enumerate(MODES)},
            'mode_raw_seed_rows':{m:int(raw[i][:,q].sum()) for i,m in enumerate(MODES)}}
    jp=jraw.all(0)
    out.update(mode_results=bymode,primary_joint_raw=per_seed(jraw),primary_joint_strict_circuit=per_seed(jstrict),
               primary_raw_all8_count=int(jp.sum()),primary_raw_all8_highest_area_pct=float(area_pct[jp].max()) if jp.any() else 0.0,
               all12_raw_count=int(all12raw.sum()),all12_strict_circuit_count=int(all12strict.sum()),
               old_strict_full_guard_count=int(oldgate.sum()),by_selected_area=groups,same_seed_tapes_everywhere=True,
               gate='MODEL_ONLY_PRIMARY_PORTFOLIO_CONFIRMATION' if jp.any() else 'HOLD')
    return out
def main():
    global SELECTED
    t=time.monotonic();inputs={}
    for r in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=r.split(maxsplit=1);assert sha(HERE/p)==h,p;inputs[Path(p).name]=h
    assert not (HERE/'PRIVATE_SELECTION_LOCK.json').exists() and not (HERE/'PRIVATE_panels.json').exists()
    assert len(set(SEEDS))==4 and not set(SEEDS)&set(dev.SEEDS)&set(old.SEEDS) # disjoint pair separately below
    assert not (set(SEEDS)&(set(dev.SEEDS)|set(old.SEEDS)))
    dev.initialize()
    SELECTED,groups=development()
    lock={'development_private_sha256':sha(P/'PRIVATE_panels.json'),'fresh_seeds':SEEDS,'selection':SELECTED,'old_distinct_geometry_controls':groups}
    (HERE/'PRIVATE_SELECTION_LOCK.json').write_text(json.dumps(lock,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print('SELECTION_FROZEN','distinct slots',len(SELECTED),'prior distinct controls',groups,'area histogram',dict(zip(*np.unique([100*r['saving'] for r in SELECTED],return_counts=True))),'wall',time.monotonic()-t,flush=True)
    jobs=list(itertools.product(MODES,range(4),range(len(SELECTED))));rows=[]
    if jobs:
        with ProcessPoolExecutor(max_workers=4) as pool:
            for rec in pool.map(run,jobs,chunksize=1):
                rows.append(rec)
                if len(rows)%10==0 or not rec['valid']:
                    (HERE/'PRIVATE_panels.json').write_text(json.dumps(rows,allow_nan=False)+'\n');print('CALLS',len(rows),'of',len(jobs),'wall',time.monotonic()-t,flush=True)
    (HERE/'PRIVATE_panels.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
    out=summarize(rows,SELECTED,inputs,time.monotonic()-t)
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:out[k] for k in ('gate','selected_count','selected_area_histogram_pct','calls','modeled_draws','primary_joint_raw','primary_raw_all8_count','primary_raw_all8_highest_area_pct','all12_raw_count','old_strict_full_guard_count','wall_seconds') if k in out},indent=2),flush=True)
if __name__=='__main__':main()
