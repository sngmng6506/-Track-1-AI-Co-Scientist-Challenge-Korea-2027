"""Locked reviewer 2%-mixed area vs exact reserve: prior union, paired helper only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,time,itertools,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent;B=HERE.parent
R=B/'sram_pg_reserve_policy_20261226';D=B/'sram_pg_intermediate_area_20261226';Q=B/'sram_pg_provisional_portfolio_20261226'
sys.path[:0]=[str(R)]
import reserve_policy as rp
dev=rp.dev;old=rp.old;MODES=rp.MODES;PRIMARY=rp.PRIMARY;N=old.NMC
SEEDS=(2026122671,2026122672,2026122673,2026122674)
KITREADME=Path('track1_in/extracted/2_참가자_스타터키트/README.md').resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,z):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(z,allow_nan=False,indent=2));os.replace(q,p)
def select():
    a=json.loads((R/'PRIVATE_POLICY_LOCK.json').read_text())
    policies,union,mem=rp.selections()
    assert policies==a['policies'] and union==a['union'] and mem==a['memberships']
    assert len(union)==7 and sorted(z['saving'] for z in policies['reserve'])==[.0125,.015,.015,.0175,.0175]
    reserve=policies['reserve']
    rank=lambda z:(-z['minimum_primary_margin_mV'],z['cell'],z['area_index'])
    retained=[z for z in reserve if z['saving']!=.0175]+[sorted([z for z in reserve if z['saving']==.0175],key=rank)[0]]
    mixed=retained+[sorted([z for z in union if z['saving']==.02],key=rank)[0]]
    assert sorted(z['saving']for z in mixed)==[.0125,.015,.015,.0175,.02]
    assert len({rp.row_key(z) for z in mixed})==5 and len({rp.geometry_key(z) for z in mixed})==4
    both={'reserve':reserve,'mixed':mixed};newrows=[];keys={};nm={}
    for k,rows in both.items():
        nm[k]=[]
        for z in rows:
            key=rp.row_key(z)
            if key not in keys:keys[key]=len(newrows);newrows.append(z)
            nm[k].append(keys[key])
    assert len(newrows)==6 and len(set(nm['reserve'])&set(nm['mixed']))==4
    return both,newrows,nm,union,mem
def matrix(records,modes,seeds,K):
    assert len(records)==len(modes)*len(seeds)*K and all(r['valid'] for r in records)
    vals=np.empty((len(modes),len(seeds),K,3));seen=set();tapes={}
    for r in records:
        i=modes.index(r['mode']);j=r['seed_index'];k=r['union_slot'];z=(i,j,k)
        assert z not in seen and 0<=k<K and 0<=j<len(seeds);seen.add(z)
        vals[z]=r['metrics'];assert np.isfinite(vals[z]).all()
        if j in tapes:assert r['tape']==tapes[j]
        else:tapes[j]=r['tape']
    assert len(seen)==len(records) and len(set(tapes.values()))==len(seeds)
    return vals
def summary(vals,modes,rows,mem):
    area=100*np.array([z['saving'] for z in rows]);raw=(vals>=old.THRESHOLDS['raw']).all(-1);strict=(vals>=old.THRESHOLDS['strict']).all(-1)
    pi=np.array([modes.index(m) for m in PRIMARY])
    def per_seed(z,ar):
        best=[float(ar[q].max()) if q.any() else 0. for q in z]
        return dict(passing_counts=[int(q.sum()) for q in z],best_area_pct=best,any_feasible_tapes=int(z.any(1).sum()),zero_feasible_tapes=int((~z.any(1)).sum()),
            worst_best_area_pct=min(best),mean_best_area_pct=float(np.mean(best)),fixed_cells_all_four=int(z.all(0).sum()))
    out={}
    for name,I in mem.items():
        ar=area[I];r=raw[:,:,I];s=strict[:,:,I];pr=r[pi].all(0);st=s[pi].all(0)
        out[name]=dict(selected_count=len(I),distinct_geometry_count=len({rp.geometry_key(rows[i]) for i in I}),
            area_histogram_pct={str(round(float(a),6)):int((ar==a).sum()) for a in sorted(set(ar))},
            by_model={m:{'raw':per_seed(r[i],ar),'strict_circuit':per_seed(s[i],ar)} for i,m in enumerate(modes)},
            primary_joint_raw=per_seed(pr,ar),primary_joint_strict_circuit=per_seed(st,ar),
            primary_raw_all8=int(pr.all(0).sum()),old_strict_full_guard_count=0)
        assert (ar<2.5-1e-12).all()
        if len(modes)==3:
            out[name].update(all12_raw_count=int(r.all((0,1)).sum()),all12_strict_circuit_count=int(s.all((0,1)).sum()))
    return out
def paired(s):
    a=np.array(s['reserve']['primary_joint_raw']['best_area_pct']);b=np.array(s['mixed']['primary_joint_raw']['best_area_pct'])
    lost=int(((a>0)&(b==0)).sum());conv=int(((a==0)&(b>0)).sum())
    return dict(diff_best_area_pct=(b-a).tolist(),previously_positive_lost=lost,previously_zero_converted=conv,
                higher_mean=int(np.mean(b)>np.mean(a)),mean_best_delta_pct=float(np.mean(b)-np.mean(a)),worst_best_delta_pct=float(np.min(b)-np.min(a)),
                relevance_gate=bool(lost==0 and np.mean(b)>np.mean(a) and np.min(b)>=np.min(a)))
def main():
    t=time.monotonic()
    assert len(SEEDS)==4 and len(set(SEEDS))==4 and N==2000
    assert not set(SEEDS)&(set(rp.SEEDS)|set(dev.SEEDS)|set(old.SEEDS)|set(rp.port.SEEDS))
    # Previous private input lock includes frozen dev sources/checkpoints; check before initialize.
    priorfiles=[]
    for line in (R/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);f=(R/p).resolve();assert sha(f)==h;priorfiles.append(f)
    files=[*priorfiles,R/'PRIVATE_POLICY_LOCK.json',KITREADME,HERE/'LOCK.md',Path(__file__).resolve()]
    before={str(f):sha(f) for f in files}
    text=KITREADME.read_text()
    assert '후보 5개 중 최고점' in text and '사양을 어긴 후보는 0점' in text and '읽기 전류 중앙값 ≥ 30 µA' in text
    dev.initialize()
    policies,rows,mem,oldrows,oldmem=select()
    atomic(HERE/'PRIVATE_POLICY_LOCK.json',dict(policies=policies,rows=rows,memberships=mem,seeds=SEEDS,private_bindings=before))
    frozen=sha(HERE/'PRIVATE_POLICY_LOCK.json')
    print('POLICIES_FROZEN',len(rows),len(set(mem['reserve'])&set(mem['mixed'])),flush=True)
    # Only now read previous held bank. Exact historic archive matching old union key order.
    arpath=R/'PRIVATE_panels.json';hs=sha(arpath);arch=json.loads(arpath.read_text());av=matrix(arch,MODES,rp.SEEDS,len(oldrows))
    lookup={rp.row_key(z):i for i,z in enumerate(oldrows)};indices=[lookup[rp.row_key(z)] for z in rows]
    ars=summary(av[:,:,indices],MODES,rows,mem)
    prev=json.loads((R/'public_summary.json').read_text())['policies']['reserve']
    for k in ('by_model','primary_joint_raw','primary_joint_strict_circuit','primary_raw_all8','all12_raw_count','all12_strict_circuit_count','old_strict_full_guard_count'):
        assert prev[k]==ars['reserve'][k],k
    assert sha(arpath)==hs
    archive_summary=dict(scope='Retrospective, completed common archived bank, not fresh for reviewer policy decisions.',calls=len(arch),complete=True,policies=ars,paired=paired(ars))
    atomic(HERE/'archive_public_safe.json',archive_summary)
    # Fresh bank only 2 primary modes; original exact helper delegated with fixed observed rows.
    rp.UNION=rows;rp.SEEDS=SEEDS
    jobs=list(itertools.product(PRIMARY,range(4),range(len(rows))));assert len(jobs)==48 and len(jobs)<=80
    out=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
        for r in pool.map(rp.run,jobs,chunksize=1):
            out.append(r)
            if len(out)%6==0 or not r['valid']:
                atomic(HERE/'PRIVATE_fresh_panels.json',out)
                print('CALLS',len(out),'of',len(jobs),flush=True)
    atomic(HERE/'PRIVATE_fresh_panels.json',out)
    assert sha(HERE/'PRIVATE_POLICY_LOCK.json')==frozen and before=={str(f):sha(f) for f in files}
    invalid=sum(not r['valid'] for r in out)
    receipt=dict(scope='paired 2000-draw frozen model helper only, two primary AVT modes; no independent actual scorer',fresh_seed_count=4,draws_per_call=N,calls=len(out),modeled_draws=len(out)*N,invalid_calls=invalid,selected_rows=6,overlap_rows=4,wall_seconds=time.monotonic()-t,adopted=False,archive=archive_summary)
    if not invalid:
        fresh=summary(matrix(out,PRIMARY,SEEDS,len(rows)),PRIMARY,rows,mem)
        receipt.update(policies=fresh,paired=paired(fresh),gate='MODEL_ONLY_MIXED_DISTINCTION_STOP' if paired(fresh)['relevance_gate'] else 'HOLD_MIXED_NO_DISTINCTION_STOP')
    else:receipt.update(gate='HOLD_INVALID_AND_STOP')
    atomic(HERE/'public_summary.json',receipt);print('COMPLETE',json.dumps(receipt,allow_nan=False),flush=True)
if __name__=='__main__':main()
