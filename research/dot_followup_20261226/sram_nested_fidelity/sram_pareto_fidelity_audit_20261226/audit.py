"""Nested-budget classification, exact replay of existing 2000-draw banks only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import copy, hashlib, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = Path(__file__).resolve().parent
B = HERE.parent
NEW = B/'sram_pareto_search_20261226'
OLD = B/'sram_pg_reserve_policy_20261226'
sys.path.insert(0,str(OLD))
import reserve_policy as hp
dev=hp.dev; old=hp.old
N = 2000
PRIMARY = tuple(hp.PRIMARY)
SIZES=(256,512,1024,2000)
THRESH=np.asarray(old.THRESHOLDS['raw'],float)
GROUPS=('sobol','pareto','reserve')
# Row per pair, two modes always evaluated on shared bank and subset indices.
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def vec(y, sl):
    return np.array([1e3*old.mean_minus_6sigma(y['rm'][sl]),
                     1e3*old.mean_minus_6sigma(y['wm'][sl]),
                     1e6*np.median(y['iread'][sl])])
def evaluate(job):
    group,slot,seed_index,actual_seed,des,w,expected=job
    prefix=[]; blocks=[]
    for mode,ex in zip(PRIMARY,expected):
        m=copy.copy(dev.MODEL);m.avt_mode=mode;m.avt=dev.A[mode].copy()
        obs=old.Audit(m)
        y=old.sram_mc(obs,des,float(w[0]),float(w[1]),float(w[2]),N,
                      np.random.default_rng(actual_seed))
        assert obs.n==5 and all(np.asarray(v).shape==(N,) and np.isfinite(v).all() for v in y.values())
        assert np.array_equal(y['rm'],y['vm']-y['v0']) and np.array_equal(y['wm'],y['vm']-y['vw'])
        assert (y['iread']>=0).all()
        assert ex['valid'] and obs.h.hexdigest()==ex['tape'] and int(obs.mask.sum())==ex['box_exit'], 'archived tape/support mismatch'
        full=vec(y,slice(None))
        want=ex.get('metric',ex.get('metrics'))
        assert np.array_equal(full,np.asarray(want,float)), 'archived full metric mismatch'
        prefix.append([vec(y,slice(0,k)) for k in SIZES[:-1]]+[full])
        blocks.append([vec(y,slice(k*256,(k+1)*256)) for k in range(7)])
    assert expected[0]['tape']==expected[1]['tape']
    return {'group':group,'prefix':np.asarray(prefix), 'blocks':np.asarray(blocks)}
def build():
    # Verify original explicit source/input locks before any replay. No write to originals.
    for folder in (OLD,dev.HERE):
        for ln in (folder/'INPUT_LOCK.sha256').read_text().splitlines():
            h,path=ln.split(maxsplit=1);assert sha(folder/path)==h,'source input lock mismatch'
    for line in (NEW/'LOCK_SOURCE.sha256').read_text().splitlines():
        h,path=line.split(maxsplit=1);assert sha(B.parent/path)==h,'source lock mismatch'
    dev.initialize()
    nz=json.loads((NEW/'PRIVATE_HOLDOUT.json').read_text())
    assert len(nz['uni'])==10 and tuple(nz['modes'])==hp.MODES and len(nz['seeds'])==4
    nr=np.asarray(nz['records'],dtype=object).reshape(10,3,4)
    assert all(r['valid'] for r in nz['records'])
    assert len(nz['inds']['sobol'])==len(nz['inds']['pareto'])==5
    assert sorted(nz['inds']['sobol']+nz['inds']['pareto'])==list(range(10))
    for j in range(4):
        assert len({r['tape'] for r in nr[:,:,j].flat})==1
    oldlock=json.loads((OLD/'PRIVATE_POLICY_LOCK.json').read_text())
    pol,uni,mem=hp.selections()
    assert pol==oldlock['policies'] and uni==oldlock['union'] and mem==oldlock['memberships']
    assert len(mem['reserve'])==5 and len(set(mem['reserve']))==5
    orows=json.loads((OLD/'PRIVATE_panels.json').read_text())
    rr={}
    for r in orows:
        k=(r['mode'],r['seed_index'],r['union_slot'])
        assert k not in rr and r['valid']
        rr[k]=r
    assert len(rr)==84 and tuple(oldlock['fresh_seeds'])==hp.SEEDS and len(hp.SEEDS)==4
    for j in range(4): assert len({r['tape'] for r in orows if r['seed_index']==j})==1
    tapes=[nr[0,0,j]['tape'] for j in range(4)]+[rr[PRIMARY[0],j,mem['reserve'][0]]['tape'] for j in range(4)]
    assert len(set(tapes))==8, 'seed tapes across banks not disjoint'
    jobs=[]
    # Unchanged candidate inputs and ordering from prior confirmation arrays.
    for group in GROUPS[:2]:
        for slot,i in enumerate(nz['inds'][group]):
            x=np.asarray(nz['uni'][i]['x'],float)
            assert x.shape==(10,) and np.isfinite(x).all()
            des=dict(zip(old.DEV_KEYS,x[:7]));w=x[7:]
            for j,s in enumerate(nz['seeds']):
                e=[nr[i,hp.MODES.index(m),j] for m in PRIMARY]
                jobs.append((group,slot,j,s,des,w,e))
    for slot,i in enumerate(mem['reserve']):
        z=uni[i];a=z['area_index'];c=z['cell']
        des=dict(zip(old.DEV_KEYS,dev.X['geometry'][c].tolist()))
        w=dev.W[a,c][[2,1,0]] # PU/PD/PG, same reorder as previous helper.
        for j,s in enumerate(hp.SEEDS):
            e=[rr[m,j,i] for m in PRIMARY]
            jobs.append(('reserve',slot,j,s,des,w,e))
    assert len(jobs)==60 and len({(j[0],j[1],j[2]) for j in jobs})==60
    return jobs

def confusion(yp,yf):
    yp=np.asarray(yp,bool);yf=np.asarray(yf,bool)
    assert yp.shape==yf.shape
    tp=int((yp&yf).sum());tn=int((~yp&~yf).sum());fp=int((yp&~yf).sum());fn=int((~yp&yf).sum())
    n=yp.size
    assert tp+tn+fp+fn==n
    return {'n':int(n),'full_positive':tp+fn,'full_negative':tn+fp,'subset_positive':tp+fp,
            'tp':tp,'tn':tn,'fp':fp,'fn':fn,'agreement':(tp+tn)/n,
            'fp_rate_given_full_negative':None if tn+fp==0 else fp/(tn+fp),
            'fn_rate_given_full_positive':None if tp+fn==0 else fn/(tp+fn)}
def summarize(recs):
    # Values n_memberships x 2 modes x 4 prefixes x 3 outcomes.
    P=np.stack([r['prefix'] for r in recs]);Q=np.stack([r['blocks'] for r in recs])
    assert P.shape==(len(recs),2,4,3) and Q.shape==(len(recs),2,7,3)
    Z=P.min(axis=1);H=Q.min(axis=1)
    Y=(Z>=THRESH).all(-1);YB=(H>=THRESH).all(-1)
    full=Y[:,-1];prefix={}
    for k,n in enumerate(SIZES):
        d=Z[:,k]-Z[:,-1]
        prefix[str(n)]={
            'both_modes':confusion(Y[:,k],full),
            'individual_modes':{m:confusion((P[:,j,k]>=THRESH).all(-1),(P[:,j,-1]>=THRESH).all(-1)) for j,m in enumerate(PRIMARY)},
            'mean_subset_minus_full_worst_mode_metrics':d.mean(0).tolist(),
            'mean_abs_subset_minus_full_worst_mode_metrics':np.abs(d).mean(0).tolist(),
            'subset_component_failure_counts':(Z[:,k]<THRESH).sum(0).tolist()}
    assert confusion(Y[:,-1],full)['agreement']==1.
    ref=np.broadcast_to(full[:,None],YB.shape)
    blocks={'all_seven_blocks':confusion(YB,ref),
            'by_block':[confusion(YB[:,b],full) for b in range(7)],
            'mean_subset_minus_full_worst_mode_metrics':(H-Z[:,-1,None,:]).mean((0,1)).tolist(),
            'mean_abs_subset_minus_full_worst_mode_metrics':np.abs(H-Z[:,-1,None,:]).mean((0,1)).tolist(),
            'subset_component_failure_counts':(H<THRESH).sum((0,1)).tolist()}
    # First 256 block and prefix coincide exactly.
    assert np.array_equal(P[:,:,0],Q[:,:,0])
    assert blocks['by_block'][0]==prefix['256']['both_modes']
    return {'candidate_tape_pairs':len(recs),'prefix':prefix,'blocks256':blocks}

def main():
    t=time.monotonic()
    paths=[NEW/'PRIVATE_HOLDOUT.json',NEW/'LOCK_SOURCE.sha256',NEW/'LOCK.md',NEW/'audit.py',
           OLD/'PRIVATE_POLICY_LOCK.json',OLD/'PRIVATE_panels.json',OLD/'INPUT_LOCK.sha256',OLD/'reserve_policy.py']
    before=[sha(p) for p in paths]
    jobs=build()
    print('LOCKS_VERIFIED, 60 paired existing candidate-tapes, replay 120 calls',flush=True)
    data=[]
    with ProcessPoolExecutor(max_workers=4) as p:
        for idx,r in enumerate(p.map(evaluate,jobs,chunksize=1),1):
            data.append(r)
            if idx%10==0: print('VERIFIED_REPLAY_CALLS',2*idx,flush=True)
    assert len(data)==60 and before==[sha(p) for p in paths]
    out={'scope':'Existing exact archived 2000-draw tape replay only, nested fixed subset sample-size diagnostic; empirical full bank not truth; no new seeds, designs, fit, or adoption',
         'full_draws_per_call':N,'paired_modes':list(PRIMARY),'original_candidate_tape_pairs':len(data),
         'replay_helper_calls':2*len(data),'replayed_modeled_draw_memberships':2*N*len(data),
         'new_random_tapes':0,'full_metric_vector_exact_matches':2*len(data),
         'full_tape_and_box_exit_exact_matches':2*len(data),'distinct_old_tape_banks':2,
         'distinct_old_seed_tapes':8,'original_archives_unchanged':True,'adoption':False,
         'metric_order':['RM6_mV','WM6_mV','median_Iread_uA'],
         'groups':{group:summarize([r for r in data if r['group']==group]) for group in GROUPS},
         'pooled':summarize(data)}
    print('TOTAL_WALL_SECONDS',round(time.monotonic()-t,3),flush=True)
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
