"""Fresh-tape, fixed PG-only intermediate area diagnostic; no new fit or design search."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,copy,json,itertools,time,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent; B=HERE.parent
sys.path[:0]=[str(B/p) for p in ('sram_nonlinear_mc','task1_vt_offset','sram_supported_pool')]
import nonlinear_mc as old
import offset_checkpoint_export as oc
from pool import setup_nn,nn_ratio
from mbcfet_kit.compact import SPEC,S_SP
# Fixed order puts 2.5% anchor first for paired component comparison.
SAVINGS=(.025,.0125,.015,.0175,.02,.0225)
SEEDS=(2026122621,2026122622,2026122623,2026122624)
FULL='full_geometry_residual'; UPPER='upper_marginal_nested_bc_p95_scenario'; KIT='kit_area'
PRIMARY=(FULL,UPPER); ARMS=tuple(old.ARMS);N=old.NMC
X=A=W=SUP=MODEL=CHK=None
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(a):
    z=np.asarray(a,float);assert z.size and np.isfinite(z).all()
    return {'min':float(z.min()),'mean':float(z.mean()),'median':float(np.median(z)),'max':float(z.max())}
def initialize():
    global X,A,W,SUP,MODEL,CHK
    X,A,_=old.locked_inputs()
    assert len(X['geometry'])==5 and np.allclose(X['area_savings'],SAVINGS[0],atol=1e-12,rtol=0)
    g=X['geometry'];base=X['widths']; assert all(v.all() for v in old.valid_geometry(g))
    assert np.array_equal(base[:,1],base[:,3]) and np.array_equal(base[:,2],base[:,4]) and np.array_equal(base[:,0],base[:,1])
    W=np.repeat(base[None,:,:],len(SAVINGS),axis=0)
    ref=SPEC['reference_sram']
    for a,s in enumerate(SAVINGS[1:],1):
        W[a,:,0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*S_SP)*(1-s)-W[a,:,2]-1.5*S_SP
    lo,hi=old.BOUNDS['W'];assert ((W>=lo)&(W<=hi)).all()
    assert np.array_equal(W[:,:,1:],np.repeat(base[None,:,1:],len(SAVINGS),axis=0))
    assert (W[1:,:,0]>base[:,0]).all()
    assert np.allclose(1-old.sram_area(W[:,:,2],W[:,:,1],W[:,:,0])/old.A0,np.asarray(SAVINGS)[:,None],rtol=0,atol=1e-12)
    _,pars=setup_nn()
    SUP=np.stack([(np.column_stack([nn_ratio(g,w[:,j],p,pars) for j,p in enumerate(old.POL)])<=1+1e-12).all(1) for w in W])
    assert SUP.shape==(6,5) and SUP[0].all()
    MODEL,meta,CHK=oc.load(B/'task1_vt_offset'/'checkpoint_private');assert MODEL.kit_area==A[KIT]
def panel(job):
    mode,j,c=job
    m=copy.copy(MODEL);m.avt_mode=mode;m.avt=A[mode].copy()
    g=dict(zip(old.DEV_KEYS,X['geometry'][c].tolist()));seed=SEEDS[j];rr=[];base=None;tape=None
    for ai,w in enumerate(W[:,c,:]):
        audit=old.Audit(m)
        try:
            y=old.sram_mc(audit,g,float(w[2]),float(w[1]),float(w[0]),N,np.random.default_rng(seed))
            assert audit.n==5 and all(np.asarray(z).shape==(N,) and np.isfinite(z).all() for z in y.values())
            assert np.array_equal(y['wm'],y['vm']-y['vw']) and np.array_equal(y['rm'],y['vm']-y['v0'])
            val=np.array([1e3*old.mean_minus_6sigma(y['rm']),1e3*old.mean_minus_6sigma(y['wm']),1e6*np.median(y['iread'])]);assert np.isfinite(val).all()
            h=audit.h.hexdigest()
            if ai==0:base=y;tape=h
            assert h==tape and np.array_equal(y['vm'],base['vm'])
            dm=float(1e3*(y['wm'].mean()-base['wm'].mean()))
            ds=float(-6e3*(y['wm'].std()-base['wm'].std()))
            ident=float(abs(np.mean(y['wm']-base['wm'])+np.mean(y['vw']-base['vw'])))
            assert ident<=1e-12
            if ai:assert abs(val[1]-rr[0]['metrics'][1]-dm-ds)<=1e-9
            rr.append({'valid':True,'metrics':val.tolist(),'box':int(audit.mask.sum()),'wm_mean_change_mV':dm,'wm_penalty_change_mV':ds,'vm_bitwise':True,'mean_balance_abs_V':ident,'tape':h})
        except (AssertionError,ValueError,FloatingPointError,OverflowError) as exc:
            rr.append({'valid':False,'error':type(exc).__name__})
            return {'mode':mode,'seed_index':j,'cell':c,'records':rr,'complete':False}
    return {'mode':mode,'seed_index':j,'cell':c,'records':rr,'complete':True}
def summarize(private,hashes,wall):
    assert len(private)==60
    complete=all(r['complete'] for r in private); calls=sum(len(r['records']) for r in private)
    invalid=sum(not it['valid'] for r in private for it in r['records'])
    out={'scope':'Fixed prior five controls, six specified savings including two anchors, fresh paired supplied-helper tapes. Primary residual + marginal p95 stress and naive sensitivity. Model-only, no adoption, no actual yield or score.',
         'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'input_hashes':hashes,'savings_pct':[100*s for s in SAVINGS],
         'fresh_seeds':list(SEEDS),'draws_per_call':N,'attempted_calls':calls,'attempted_model_draws':calls*N,'invalid_calls':invalid,'wall_seconds':wall,
         'all_panels_complete':complete,'model_fitting_performed':False,'strict_old_guard_area_min_pct':2.5,'new_primary_modes':PRIMARY,'naive_sensitivity':KIT}
    if not complete:
        out.update(gate='HOLD_INVALID',adoption=False);return out
    assert calls==360 and not invalid
    v=np.empty((6,3,4,5,3));boxes=np.empty((6,3,4,5));means=np.empty_like(boxes);pen=np.empty_like(boxes)
    hashes_by_seed={};same_vm=True;maxbalance=0.
    for r in private:
        qi=ARMS.index(r['mode']);j=r['seed_index'];c=r['cell']
        for a,it in enumerate(r['records']):
            v[a,qi,j,c]=it['metrics'];boxes[a,qi,j,c]=it['box'];means[a,qi,j,c]=it['wm_mean_change_mV'];pen[a,qi,j,c]=it['wm_penalty_change_mV']
            same_vm &= bool(it['vm_bitwise']);maxbalance=max(maxbalance,it['mean_balance_abs_V'])
            if j in hashes_by_seed: assert it['tape']==hashes_by_seed[j]
            else:hashes_by_seed[j]=it['tape']
    assert len(set(hashes_by_seed.values()))==4 and same_vm
    raw=(v>=old.THRESHOLDS['raw']).all(-1);strict=(v>=old.THRESHOLDS['strict']).all(-1)
    pi=np.array([ARMS.index(m) for m in PRIMARY]);ni=ARMS.index(KIT)
    arm={}
    for a,s in enumerate(SAVINGS):
        d=v[a]-v[0]; da=v[a]-v[1]
        rp=raw[a,pi].all((0,1));sp=strict[a,pi].all((0,1))
        ra=raw[a].all((0,1));sa=strict[a].all((0,1))
        gate=(s>=.025-1e-12)&SUP[a]&sa
        item={'area_saving_pct':float(100*s),'area_guard':bool(s>=.025-1e-12),'nominal_nn_supported':int(SUP[a].sum()),
               'primary_raw_all8_cells':int(rp.sum()),'supported_primary_raw_all8_cells':int((rp&SUP[a]).sum()),
               'primary_strict_circuit_all8_cells':int(sp.sum()),'supported_primary_strict_all8_cells':int((sp&SUP[a]).sum()),
               'all12_raw_cells':int(ra.sum()),'supported_all12_raw_cells':int((ra&SUP[a]).sum()),
               'all12_strict_circuit_cells':int(sa.sum()),'supported_all12_strict_circuit_cells':int((sa&SUP[a]).sum()),
               'old_strict_full_guard_cells':int(gate.sum()),'modes':{}}
        for qi,m in enumerate(ARMS):
            mm=v[a,qi];p=v[0,qi];q=da[qi];xx=raw[a,qi];yy=strict[a,qi]
            item['modes'][m]={'raw_calls':int(xx.sum()),'raw_all4_cells':int(xx.all(0).sum()),'raw_supported_all4_cells':int((xx.all(0)&SUP[a]).sum()),
                             'strict_circuit_calls':int(yy.sum()),'strict_circuit_all4_cells':int(yy.all(0).sum()),'strict_supported_all4_cells':int((yy.all(0)&SUP[a]).sum()),
                             'raw_component_fail_counts':{k:int((mm[:,:,j]<old.THRESHOLDS['raw'][j]).sum()) for j,k in enumerate(old.METRICS)},
                             'strict_component_fail_counts':{k:int((mm[:,:,j]<old.THRESHOLDS['strict'][j]).sum()) for j,k in enumerate(old.METRICS)},
                             'metrics':{k:stats(mm[:,:,j]) for j,k in enumerate(old.METRICS)},
                             'paired_change_vs_2p5':{k:stats(d[qi,:,:,j]) for j,k in enumerate(old.METRICS)},
                             'paired_change_vs_1p25':{k:stats(q[:,:,j]) for j,k in enumerate(old.METRICS)},
                             'wm_mean_change_mV_vs_2p5':stats(means[a,qi]),'wm_sixsd_penalty_change_mV_vs_2p5':stats(pen[a,qi]),
                             'wm6_strictly_gained_count':int((d[qi,:,:,1]>0).sum()),'rm6_strictly_lost_count':int((d[qi,:,:,0]<0).sum()),
                             'box_exit_pct':stats(100*boxes[a,qi]/N)}
        arm[str(s)]=item
    inters=[arm[str(s)] for s in SAVINGS[2:]]
    supported_primary=any(z['supported_primary_raw_all8_cells']>0 for z in inters)
    out.update(conditions=arm,all_vm_bitwise_invariant=True,max_wm_vw_mean_balance_abs_V=maxbalance,
               same_seed_tape_digests_match_everywhere=True,old_strict_guard_total_cells=sum(a['old_strict_full_guard_cells'] for a in arm.values()),
               intermediate_primary_raw_diagnostic_supported=supported_primary,
               gate='MODEL_ONLY_INTERMEDIATE_RAW_DIAGNOSTIC' if supported_primary else 'HOLD',
               adoption=False)
    return out
def main():
    start=time.monotonic();hashes={}
    for row in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=row.split(maxsplit=1);assert sha(HERE/p)==h,p;hashes[Path(p).name]=h
    assert not (HERE/'PRIVATE_panels.json').exists()
    initialize()
    print('LOCK_CHECK_COMPLETE','support counts',SUP.sum(1).tolist(),'checkpoint loaded, 360 calls predeclared','wall',time.monotonic()-start,flush=True)
    jobs=list(itertools.product(ARMS,range(4),range(5)));allrows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(panel,jobs,chunksize=1):
            allrows.append(row)
            if len(allrows)%5==0 or not row['complete']:
                (HERE/'PRIVATE_panels.json').write_text(json.dumps(allrows,allow_nan=False)+'\n')
                print('PANELS',len(allrows),'/60 completed; attempted calls',sum(len(r['records']) for r in allrows),'wall',time.monotonic()-start,flush=True)
    (HERE/'PRIVATE_panels.json').write_text(json.dumps(allrows,allow_nan=False)+'\n')
    out=summarize(allrows,hashes,time.monotonic()-start)
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'gate':out['gate'],'calls':out['attempted_calls'],'draws':out['attempted_model_draws'],'old_strict_guard_total_cells':out.get('old_strict_guard_total_cells'),'summary':{s:{k:d[k] for k in ('primary_raw_all8_cells','supported_primary_raw_all8_cells','primary_strict_circuit_all8_cells','all12_raw_cells','all12_strict_circuit_cells')} for s,d in out.get('conditions',{}).items()},'wall':out['wall_seconds']},indent=2),flush=True)
if __name__=='__main__':main()
