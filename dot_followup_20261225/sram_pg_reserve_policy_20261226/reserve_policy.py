"""Final paired reserve-vs-max fixed-policy comparison, no new rows or fits."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,itertools,hashlib,time,copy
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent;B=HERE.parent
P=B/'sram_pg_intermediate_area_20261226';Q=B/'sram_pg_provisional_portfolio_20261226'
sys.path[:0]=[str(Q),str(P)]
import portfolio as port
dev=port.dev;old=dev.old;MODES=dev.ARMS;PRIMARY=dev.PRIMARY;SAVINGS=dev.SAVINGS;N=old.NMC
SEEDS=(2026122635,2026122636,2026122637,2026122638)
UNION=None
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def geometry_key(z):return hashlib.sha256(np.ascontiguousarray(dev.X['geometry'][z['cell']],dtype='<f8').tobytes()).hexdigest()
def row_key(z):return hashlib.sha256(np.ascontiguousarray(np.r_[dev.X['geometry'][z['cell']],dev.W[z['area_index'],z['cell']]],dtype='<f8').tobytes()).hexdigest()
def selections():
    max_rows,groups=port.development()
    locked=json.loads((Q/'PRIVATE_SELECTION_LOCK.json').read_text())
    assert max_rows==locked['selection'] and len(max_rows)==groups==5
    assert locked['development_private_sha256']==sha(P/'PRIVATE_panels.json')
    vals=np.empty((len(SAVINGS),3,4,5,3));seen=set()
    for r in json.loads((P/'PRIVATE_panels.json').read_text()):
        assert r['complete'] and len(r['records'])==6
        k=MODES.index(r['mode']);j=r['seed_index'];c=r['cell'];assert (k,j,c) not in seen;seen.add((k,j,c))
        for a,it in enumerate(r['records']):
            assert it['valid'];vals[a,k,j,c]=it['metrics']
    assert len(seen)==60
    pi=np.array([MODES.index(m) for m in PRIMARY])
    good=(vals[:,pi]>=old.THRESHOLDS['raw']).all(-1).all((1,2))
    for r in max_rows:assert good[r['area_index'],r['cell']] and dev.SUP[r['area_index'],r['cell']]
    hist=json.loads((P/'public_summary.json').read_text())
    for a,s in enumerate(SAVINGS):assert int((good[a]&dev.SUP[a]).sum())==hist['conditions'][str(s)]['supported_primary_raw_all8_cells']
    reserve=[];used=set()
    for s in (.0125,.015):
        a=SAVINGS.index(s);options=[]
        for c in np.flatnonzero(good[a]&dev.SUP[a]):
            obj=dict(area_index=a,cell=int(c),saving=float(s),minimum_primary_margin_mV=float(vals[a,pi,:,c,:2].min()))
            if geometry_key(obj) not in used:options.append(obj)
        if options:
            pick=sorted(options,key=lambda z:(-z['minimum_primary_margin_mV'],z['cell'],z['area_index']))[0]
            reserve.append(pick);used.add(geometry_key(pick))
    # Three other slots, never backfill an absent reserve. All five geometry groups have max-row here.
    rem=[r for r in max_rows if geometry_key(r) not in used]
    if len(reserve)==2:reserve += rem
    else:reserve += rem[:3]
    assert len(reserve)<=5 and len({geometry_key(z) for z in reserve})==len(reserve)
    assert len({geometry_key(z) for z in max_rows})==len(max_rows)
    policies={'max_area':max_rows,'reserve':reserve}
    uni=[];lookup={};mem={}
    for k,rs in policies.items():
        for z in rs:
            a,c=z['area_index'],z['cell'];assert z['saving']==SAVINGS[a] and good[a,c] and dev.SUP[a,c]
        mem[k]=[]
        for z in rs:
            d=row_key(z)
            if d not in lookup:lookup[d]=len(uni);uni.append(z)
            mem[k].append(lookup[d])
        assert len(set(mem[k]))==len(rs)
    assert len(uni)<=10
    return policies,uni,mem
def run(job):
    mode,j,k=job; z=UNION[k];a=z['area_index'];c=z['cell']
    m=copy.copy(dev.MODEL);m.avt_mode=mode;m.avt=dev.A[mode].copy()
    des=dict(zip(old.DEV_KEYS,dev.X['geometry'][c].tolist()));w=dev.W[a,c];obs=old.Audit(m)
    rec={'mode':mode,'seed_index':j,'union_slot':k,'valid':False}
    try:
        y=old.sram_mc(obs,des,float(w[2]),float(w[1]),float(w[0]),N,np.random.default_rng(SEEDS[j]))
        assert obs.n==5 and all(np.asarray(v).shape==(N,) and np.isfinite(v).all() for v in y.values())
        assert np.array_equal(y['wm'],y['vm']-y['vw']) and np.array_equal(y['rm'],y['vm']-y['v0'])
        v=np.array([1e3*old.mean_minus_6sigma(y['rm']),1e3*old.mean_minus_6sigma(y['wm']),1e6*np.median(y['iread'])]);assert np.isfinite(v).all()
        rec.update(valid=True,metrics=v.tolist(),tape=obs.h.hexdigest(),box_exit=int(obs.mask.sum()))
    except (AssertionError,ValueError,FloatingPointError,OverflowError) as e:rec['error']=type(e).__name__
    return rec
def summarize(rows,mem,hashes,wall):
    K=len(UNION);calls=len(rows);invalid=sum(not x['valid'] for x in rows);assert calls==12*K
    area=100*np.array([z['saving'] for z in UNION],float)
    out={'scope':'Final fixed reserve-vs-max policy falsification from same 30 prior development rows; no confirmation-based selection, new designs or fit. Dedup actual rows, new paired seed tapes; model-only, no true yield/scorer or adoption.',
         'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'input_hashes':hashes,
         'union_rows':K,'policy_overlap_rows':len(set(mem['max_area'])&set(mem['reserve'])),
         'fresh_seeds':SEEDS,'calls':calls,'modeled_draws':calls*N,'invalid_calls':invalid,
         'wall_seconds':wall,'adoption':False}
    if invalid:out.update(gate='HOLD_INVALID_AND_STOP');return out
    vals=np.empty((3,4,K,3));tapes={};seen=set()
    for r in rows:
        i=MODES.index(r['mode']);j=r['seed_index'];k=r['union_slot'];assert (i,j,k) not in seen;seen.add((i,j,k));vals[i,j,k]=r['metrics']
        if j in tapes:assert r['tape']==tapes[j]
        else:tapes[j]=r['tape']
    assert len(seen)==calls and len(set(tapes.values()))==4
    raw=(vals>=old.THRESHOLDS['raw']).all(-1);strict=(vals>=old.THRESHOLDS['strict']).all(-1)
    pi=np.array([MODES.index(m) for m in PRIMARY])
    ps={}
    def per_seed(z,ar):
        best=[float(ar[q].max()) if q.any() else 0. for q in z]
        return {'passing_counts':[int(q.sum()) for q in z],'best_area_pct':best,'any_feasible_tapes':int(z.any(1).sum()),
                'zero_feasible_tapes':int((~z.any(1)).sum()),'worst_best_area_pct':min(best),'mean_best_area_pct':float(np.mean(best)),
                'fixed_cells_all_four':int(z.all(0).sum())}
    for name,I in mem.items():
        ar=area[I];r=raw[:,:,I];s=strict[:,:,I];pr=r[pi].all(0);st=s[pi].all(0)
        all12raw=r.all((0,1));all12strict=s.all((0,1))
        ps[name]={'selected_count':len(I),'area_histogram_pct':{str(round(float(a),6)):int((ar==a).sum()) for a in sorted(set(ar))},
                  'by_model':{m:{'raw':per_seed(r[i],ar),'strict_circuit':per_seed(s[i],ar)} for i,m in enumerate(MODES)},
                  'primary_joint_raw':per_seed(pr,ar),'primary_joint_strict_circuit':per_seed(st,ar),
                  'primary_raw_all8':int(pr.all(0).sum()),'all12_raw_count':int(all12raw.sum()),'all12_strict_circuit_count':int(all12strict.sum()),
                  'old_strict_full_guard_count':int((all12strict&(ar>=2.5-1e-12)).sum())}
    a=np.asarray(ps['max_area']['primary_joint_raw']['best_area_pct']);b=np.asarray(ps['reserve']['primary_joint_raw']['best_area_pct'])
    converted=int(((a==0)&(b>0)).sum());lost=int(((a>0)&(b==0)).sum())
    meaningful=converted>0 and lost==0 and (b>0).sum()>(a>0).sum()
    out.update(policies=ps,paired_primary={'reserve_minus_max_area_pct':(b-a).tolist(),'formerly_zero_converted':converted,'formerly_positive_lost':lost,'meaningful_reliability_distinction':bool(meaningful)},
               same_seed_tapes_everywhere=True,gate='MODEL_ONLY_RESERVE_DISTINCTION_STOP' if meaningful else 'HOLD_NO_DISTINCTION_STOP')
    return out
def main():
    global UNION
    t=time.monotonic();hashes={}
    for row in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=row.split(maxsplit=1);assert sha(HERE/p)==h,p;hashes[str(p)]=h
    assert not (HERE/'PRIVATE_POLICY_LOCK.json').exists()
    assert len(set(SEEDS))==4 and not set(SEEDS)&(set(dev.SEEDS)|set(old.SEEDS)|set(port.SEEDS))
    dev.initialize()
    policies,UNION,mem=selections()
    lock={'policies':policies,'union':UNION,'memberships':mem,'fresh_seeds':SEEDS,'development_record_hash':sha(P/'PRIVATE_panels.json'),'prior_max_area_shortlist_hash':sha(Q/'PRIVATE_SELECTION_LOCK.json')}
    (HERE/'PRIVATE_POLICY_LOCK.json').write_text(json.dumps(lock,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print('POLICIES_FROZEN','max',len(mem['max_area']),'reserve',len(mem['reserve']),'dedup union',len(UNION),'overlap',len(set(mem['max_area'])&set(mem['reserve'])),flush=True)
    jobs=list(itertools.product(MODES,range(4),range(len(UNION))));rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(run,jobs,chunksize=1):
            rows.append(r)
            if len(rows)%12==0 or not r['valid']:
                (HERE/'PRIVATE_panels.json').write_text(json.dumps(rows,allow_nan=False)+'\n');print('CALLS',len(rows),'of',len(jobs),'wall',time.monotonic()-t,flush=True)
    (HERE/'PRIVATE_panels.json').write_text(json.dumps(rows,allow_nan=False)+'\n')
    out=summarize(rows,mem,hashes,time.monotonic()-t);(HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:out[k] for k in ('gate','union_rows','policy_overlap_rows','calls','modeled_draws','policies','paired_primary','wall_seconds') if k in out},indent=2),flush=True)
if __name__=='__main__':main()
