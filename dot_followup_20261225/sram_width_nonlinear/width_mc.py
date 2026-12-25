"""All fixed equal-area widened-PU variants under nonlinear supplied-kit MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,copy,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_nonlinear_mc'))
from nonlinear_mc import (locked_inputs,Audit,stat,sha,DEV_KEYS,BOUNDS,fit_model,SEEDS,NMC,ARMS,METRICS,
                          THRESHOLDS,sram_area,A0,sram_mc,mean_minus_6sigma,valid_geometry)
from pool import setup_nn,nn_ratio
WIDTHS=(16.,17.)
def record_row(m,g,w,seed):
    a=Audit(m);r={'valid':False}
    try:
        M=sram_mc(a,dict(zip(DEV_KEYS,g.tolist())),float(w[2]),float(w[1]),float(w[0]),NMC,np.random.default_rng(seed))
        assert a.n==5 and all(np.asarray(v).shape==(NMC,) and np.isfinite(v).all() for v in M.values())
        v=np.array([1e3*mean_minus_6sigma(M['rm']),1e3*mean_minus_6sigma(M['wm']),1e6*np.median(M['iread'])])
        assert np.isfinite(v).all()
        r.update(valid=True,metrics=dict(zip(METRICS,map(float,v))),strict=bool(np.all(v>=THRESHOLDS['strict'])),
                 raw=bool(np.all(v>=THRESHOLDS['raw'])),rm_mean_mV=float(1e3*np.mean(M['rm'])),
                 rm_sd_mV=float(1e3*np.std(M['rm'])),wm_mean_mV=float(1e3*np.mean(M['wm'])),
                 wm_sd_mV=float(1e3*np.std(M['wm'])),support_box_exit_count=int(a.mask.sum()),
                 tape_sha256=a.h.hexdigest())
    except (ValueError,FloatingPointError,AssertionError) as e:
        r.update(invalid_reason=type(e).__name__)
    return r
def main():
    checks={}
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        digest,path=line.split(maxsplit=1);assert digest==sha(HERE/path);checks[Path(path).name]=digest
    x,A,_=locked_inputs();baseline=json.loads((HERE.parent/'sram_nonlinear_mc/PRIVATE_seed_cell_metrics.json').read_text())
    assert all(len(baseline[m])==len(SEEDS) and all(len(row)==5 and all(r['valid'] for r in row) for row in baseline[m]) for m in ARMS)
    w0=x['widths'];assert np.all(w0[:,2]==15.) and np.all(w0[:,4]==15.)
    assert np.array_equal(w0[:,0],w0[:,1]) and np.array_equal(w0[:,1],w0[:,3])
    assert all(a.all() for a in valid_geometry(x['geometry']))
    _,params=setup_nn()
    design={};valid={};support={}
    for wp in WIDTHS:
        w=w0.copy();diff=wp-15;w[:,[0,1,3]]-=diff;w[:,[2,4]]=wp
        assert np.allclose(sram_area(w[:,2],w[:,1],w[:,0]),sram_area(w0[:,2],w0[:,1],w0[:,0]),rtol=0,atol=1e-12)
        assert np.allclose(1-sram_area(w[:,2],w[:,1],w[:,0])/A0,x['area_savings'],atol=1e-12,rtol=0)
        lo,hi=BOUNDS['W']; valid[wp]=((w>=lo)&(w<=hi)).all(1)
        design[wp]=w
        support[wp]=np.column_stack([nn_ratio(x['geometry'],w[:,0],'n',params),nn_ratio(x['geometry'],w[:,2],'p',params)])<=1+1e-12
    print('PRECHECK',[(wp,int(valid[wp].sum()),int((valid[wp]&support[wp].all(1)).sum())) for wp in WIDTHS],flush=True)
    base=fit_model('kit_area');assert base.kit_area==A[ARMS[0]]
    records={};tapes={}
    # Replay baseline for one cell in all three modes to validate fixed tapes, model fit, and metrics.
    for mode in ARMS:
        m=copy.copy(base);m.avt_mode=mode;m.avt=A[mode].copy()
        for j,seed in enumerate(SEEDS):
            r=record_row(m,x['geometry'][0],w0[0],seed)
            assert r['valid']
            for k,v in baseline[mode][j][0].items():
                if k not in ('cell','seed'): assert r[k]==v,(mode,seed,k)
            if seed in tapes: assert tapes[seed]==r['tape_sha256']
            else: tapes[seed]=r['tape_sha256']
    print('BASELINE_PARITY_12',flush=True)
    for wp in WIDTHS:
        records[str(wp)]={}
        for mode in ARMS:
            m=copy.copy(base);m.avt_mode=mode;m.avt=A[mode].copy();rows=[]
            for j,seed in enumerate(SEEDS):
                out=[]
                for c in range(5):
                    r=record_row(m,x['geometry'][c],design[wp][c],seed) if valid[wp][c] else {'valid':False,'invalid_reason':'nominal_illegal'}
                    if r['valid']: assert r['tape_sha256']==tapes[seed]
                    out.append(r)
                rows.append(out)
                print(wp,mode,seed,'valid',sum(r['valid'] for r in out),'strict',sum(r.get('strict',False) for r in out),
                      'raw',sum(r.get('raw',False) for r in out),flush=True)
            records[str(wp)][mode]=rows
            (HERE/'PRIVATE_seed_cell_metrics.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    result={};num_draws=0
    for wp in WIDTHS:
        per={};joint={}
        for mode,rows in records[str(wp)].items():
            V=np.array([[r['valid'] for r in row] for row in rows]);num_draws+=int(V.size-(~valid[wp]).sum()*len(SEEDS))*NMC
            val=np.array([[list(r['metrics'].values()) if r['valid'] else [np.nan]*3 for r in row] for row in rows])
            before=np.array([[list(r['metrics'].values()) for r in row] for row in baseline[mode]])
            diff=val-before;component_mean_delta={}
            for key in ('rm_mean_mV','rm_sd_mV','wm_mean_mV','wm_sd_mV','support_box_exit_count'):
                cur=np.array([[r.get(key,np.nan) for r in row] for row in rows]);old=np.array([[r[key] for r in row] for row in baseline[mode]])
                component_mean_delta[key]=cur-old
            bal_gain=np.minimum(val[:,:,0],val[:,:,1])-np.minimum(before[:,:,0],before[:,:,1])
            paired=V&(bal_gain>=3)&(diff[:,:,0]>=-1e-10)&(diff[:,:,2]>=-1e-10)
            strict=V&np.all(val>=THRESHOLDS['strict'],axis=2);raw=V&np.all(val>=THRESHOLDS['raw'],axis=2)
            joint[mode]={'strict':strict,'raw':raw,'pair_gate':strict&paired}
            wd=component_mean_delta['wm_mean_mV']-6*component_mean_delta['wm_sd_mV']
            assert np.allclose(wd[V],diff[:,:,1][V],rtol=0,atol=1e-10)
            per[mode]={'attempts':int(V.size),'valid':int(V.sum()),'invalid_or_nominal_illegal':int((~V).sum()),
                       'strict_by_seed':strict.sum(1).tolist(),'raw_by_seed':raw.sum(1).tolist(),
                       'all_four_strict':int(strict.all(0).sum()),'all_four_raw':int(raw.all(0).sum()),
                       'strict_and_paired_by_seed':(strict&paired).sum(1).tolist(),
                       'all_four_strict_and_paired':int((strict&paired).all(0).sum()),
                       'margins':{k:stat(val[:,:,i][V]) for i,k in enumerate(METRICS)},
                       'paired_delta':{k:stat(diff[:,:,i][V]) for i,k in enumerate(METRICS)},
                       'positive_WM6_count':int(np.sum(V&(diff[:,:,1]>0))),
                       'positive_balanced_margin_count':int(np.sum(V&(bal_gain>0))),
                       'balanced_gain_mV':stat(bal_gain[V]),
                       'wm_mean_delta_mV':stat(component_mean_delta['wm_mean_mV'][V]),
                       'wm_sd_penalty_delta_mV':stat(-6*component_mean_delta['wm_sd_mV'][V]),
                       'rm_mean_delta_mV':stat(component_mean_delta['rm_mean_mV'][V]),
                       'rm_sd_penalty_delta_mV':stat(-6*component_mean_delta['rm_sd_mV'][V]),
                       'support_box_exit_delta_percentage_points':stat(100*component_mean_delta['support_box_exit_count'][V]/NMC)}
        result[str(wp)]={'legal':int(valid[wp].sum()),'both_nominal_nn_supported_and_legal':int((valid[wp]&support[wp].all(1)).sum()),
                         'arms':per,'all_modes_all_four':{g:int(np.logical_and.reduce([joint[m][g] for m in ARMS]).all(0).sum()) for g in ('strict','raw','pair_gate')}}
    out={'scope':'Two fixed isosized PU width changes versus same five prior frozen baselines. Model-only nonlinear MC; no actual safety, official score or adoption.',
         'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'input_hashes':checks,
         'seeds':SEEDS,'nmc':NMC,'AVT_V_um':A,'thresholds_mV_mV_uA':THRESHOLDS,
         'fixed_cell_count':5,'alternatives':result,'baseline_replay_seed_cell_calls':12,
         'alternative_draws_attempted':num_draws}
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('JOINT',[(wp,result[str(wp)]['all_modes_all_four']) for wp in WIDTHS],flush=True)
if __name__=='__main__':main()
