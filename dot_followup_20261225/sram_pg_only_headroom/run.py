import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json, sys, copy, itertools, hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D=Path(__file__).resolve().parent; B=D.parent
sys.path[:0]=[str(B/p) for p in ('sram_nonlinear_mc','task1_vt_offset','sram_supported_pool')]
import nonlinear_mc as old
import offset_checkpoint_export as oc
from pool import setup_nn,nn_ratio
from mbcfet_kit.compact import SPEC,S_SP
RESOL=(.025,.0125,0.)
x,A,chk=old.locked_inputs()
hist=json.loads((B/'sram_nonlinear_mc/PRIVATE_seed_cell_metrics.json').read_text())
model=oc.load(B/'task1_vt_offset/checkpoint_private')[0];assert model.kit_area==A[old.ARMS[0]]
assert np.allclose(x['area_savings'],RESOL[0],rtol=0,atol=1e-12)
W=x['widths'];assert np.all(W[:,0]==W[:,1]) and np.all(W[:,1]==W[:,3]) and np.all(W[:,2]==W[:,4])
widths=np.tile(W,(3,1,1))
for a,s in enumerate(RESOL[1:],1):
    r=SPEC['reference_sram']
    widths[a,:,0]=(r['W_PU']+max(r['W_PG'],r['W_PD'])+1.5*S_SP)*(1-s)-1.5*S_SP-W[:,2]
assert ((widths>=old.BOUNDS['W'][0]) & (widths<=old.BOUNDS['W'][1])).all()
assert np.allclose(1-old.sram_area(widths[:,:,2],widths[:,:,1],widths[:,:,0])/old.A0,np.array(RESOL)[:,None],rtol=0,atol=1e-12)
assert np.array_equal(widths[:,:,1:],np.repeat(W[None,:,1:],3,axis=0));assert (widths[1:,:,0]>W[:,0]).all()
def panel(job):
    mode,js,c=job;m=copy.copy(model);m.avt_mode=mode;m.avt=A[mode].copy()
    seed=old.SEEDS[js]; d=dict(zip(old.DEV_KEYS,x['geometry'][c].tolist()));items=[]
    for a,s in enumerate(RESOL):
        w=widths[a,c]; obs=old.Audit(m)
        Y=old.sram_mc(obs,d,float(w[2]),float(w[1]),float(w[0]),old.NMC,np.random.default_rng(seed))
        assert obs.n==5 and all(np.isfinite(y).all() and np.shape(y)==(old.NMC,) for y in Y.values())
        metrics=np.array([1000*old.mean_minus_6sigma(Y[k]) for k in ('rm','wm')]+[1e6*np.median(Y['iread'])])
        if not a:
            h=hist[mode][js][c]; assert h['valid'] and h['cell']==c and h['seed']==seed
            err=float(np.max(np.abs(metrics-[h['metrics'][k] for k in old.METRICS])))
            assert err<=1e-7,('parity',mode,js,c,err)
            assert obs.mask.sum()==h['support_box_exit_count']
            V=Y['vm'].copy(); U=Y['vw'].copy(); WM=Y['wm'].copy();tape=obs.h.hexdigest()
        assert obs.h.hexdigest()==tape
        assert np.array_equal(Y['vm'],V)
        mdiff=float(abs(np.mean(Y['wm']-WM)+np.mean(Y['vw']-U)))
        assert mdiff<1e-12
        items.append(dict(metrics=metrics.tolist(),box=int(obs.mask.sum()),vm_identical=True,
                          wm_vw_identity_abs_V=mdiff,referr=err,tape=tape))
    return [mode,js,c,items]
def summarize(results):
    v=np.zeros((3,3,4,5,3)); boxes=np.zeros((3,3,4,5))
    for mode,j,c,items in results:
        q=old.ARMS.index(mode)
        for a,it in enumerate(items):
            v[a,q,j,c]=it['metrics'];boxes[a,q,j,c]=it['box']
    out={}
    _,nnp=setup_nn()
    for a,s in enumerate(RESOL):
        sup=np.stack([nn_ratio(x['geometry'],widths[a,:,k],p,nnp) for k,p in [(0,'n'),(1,'n'),(2,'p')]])
        out[str(s)]={'joint':{},'by_mode':{},'nominal_supported_cells':int((sup<=1+1e-12).all(0).sum()),'max_nn_ratio':float(sup.max())}
        for gate,thr in old.THRESHOLDS.items():
            pasa=(v[a]>=thr).all(-1)
            out[str(s)]['joint'][gate]={'all3x4_cells':int(pasa.all((0,1)).sum()),'calls_pass':int(pasa.sum()),'any_cells':int(pasa.any((0,1)).sum())}
        for q,mode in enumerate(old.ARMS):
            z=v[a,q];sub={}
            for gate,thr in old.THRESHOLDS.items():
                pc=(z>=thr)
                sub[gate]={'calls_pass':int(pc.all(-1).sum()),'all_four_cells':int(pc.all(-1).all(0).sum()),'component_fails':[int(y) for y in (~pc).sum((0,1))]}
            sub['paired_change_means']=(z-v[0,q]).mean((0,1)).tolist()
            sub['minima']=z.min((0,1)).tolist();sub['mean_box_exit_pct']=float(100*boxes[a,q].mean()/old.NMC)
            out[str(s)]['by_mode'][mode]=sub
    return dict(arms=out,max_baseline_parity_error=max(it['referr'] for _,_,_,g in results for it in g),max_wm_vw_identity_abs_V=max(it['wm_vw_identity_abs_V'] for _,_,_,g in results for it in g),all_vm_bitwise=True,
        source_sha256=old.sha(__file__),lock_sha256=old.sha(D/'LOCK.md'),baseline_sha256=old.sha(B/'sram_nonlinear_mc/PRIVATE_seed_cell_metrics.json'),metrics=list(old.METRICS))
if __name__=='__main__':
    jobs=list(itertools.product(old.ARMS,range(4),range(5)))
    results=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(panel,jobs,chunksize=1):
            results.append(r)
            if len(results)%5==0: print('checked panels',len(results),'of 60',flush=True)
    assert len(results)==60
    (D/'PRIVATE_panel.json').write_text(json.dumps(results,allow_nan=False))
    (D/'aggregate.json').write_text(json.dumps(summarize(results),indent=2,allow_nan=False))
