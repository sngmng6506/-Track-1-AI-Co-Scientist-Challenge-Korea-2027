"""Locked all-five supported-pool FD-pass nonlinear model-only kit MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib,sys,json,copy
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sram_supported_pool'),str(HERE.parent/'task1_vt_offset')]
from pool import DEV_KEYS,BOUNDS,valid_geometry,A0,sram_area
from offset_circuit_model import fit_model
from mbcfet_kit.variation import sram_mc,mean_minus_6sigma,MC_MAX
from mbcfet_kit.compact import SPEC
SEEDS=(271260,271261,271262,271263)
NMC=2000
METRICS=('RM6_mV','WM6_mV','median_Iread_uA')
POL=('n','n','p','n','p')
ARMS=('kit_area','full_geometry_residual','upper_marginal_nested_bc_p95_scenario')
THRESHOLDS={'strict':[8.,8.,31.],'raw':[0.,0.,30.]}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def locked_inputs():
    chk={}
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        digest,path=line.split(maxsplit=1); actual=sha(HERE/path)
        assert digest==actual,(path,digest,actual)
        chk[Path(path).name]=actual
    private=np.load(HERE.parent/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False)
    x={k:private[k] for k in private.files}
    assert x['geometry'].shape==(5,7) and x['widths'].shape==(5,5)
    assert tuple(x['geometry_keys'])==tuple(DEV_KEYS)
    assert tuple(x['roles'])==('pg','pd','pu','pd2','pu2') and tuple(x['polarity'])==POL
    assert tuple(x['metric_keys'])==('RM6_V','WM6_V','nominal_Iread_A')
    assert x['full_fd_strict'].all() and x['both_nn_supported'].all() and x['upper_fd_strict'].sum()==1
    assert np.sum(x['arm']=='original')==4 and np.sum(x['arm']=='combined1')==1
    assert all(a.all() for a in valid_geometry(x['geometry']))
    lo,hi=BOUNDS['W']; W=x['widths']; assert ((W>=lo)&(W<=hi)).all()
    assert np.array_equal(W[:,1],W[:,3]) and np.array_equal(W[:,2],W[:,4])
    assert (x['area_savings']>=.025-1e-12).all()
    assert np.allclose(1-sram_area(W[:,2],W[:,1],W[:,0])/A0,x['area_savings'],atol=1e-12,rtol=0)
    assert np.all(x['full_fd_metrics']*np.array([1e3,1e3,1e6])>=THRESHOLDS['strict'])
    p=json.loads((HERE.parent/'sram_supported_pool/aggregate.json').read_text())
    f=json.loads((HERE.parent/'sram_avt_contract/full_coefficients.json').read_text())['coefficient']
    u=json.loads((HERE.parent/'sram_avt_uncertainty/aggregate.json').read_text())['polarity']
    A={
        ARMS[0]:{p:f[p]['AVT_naive_V_um'] for p in 'np'},
        ARMS[1]:{p:f[p]['AVT_residual_V_um'] for p in 'np'},
        ARMS[2]:{p:u[p]['bootstrap']['nested_bc_residual']['p05_p50_p95_mV_um'][2]/1000. for p in 'np'},
    }
    for m,avt in A.items(): assert avt==p['results'][m]['avt_V_um']
    assert MC_MAX==NMC and SPEC['specs']['sram']['read_current_min_A']==30.e-6
    return x,A,chk

class Audit:
    """Inspect actual kit draw arrays; no mutation/filtering/clipping."""
    def __init__(self,model):
        self.m=model; self.n=0; self.mask=np.zeros(NMC,bool); self.h=hashlib.sha256()
    def __call__(self,d,typ,var):
        assert typ==POL[self.n]; self.n+=1
        for key in ('dLg','dTsh','dW','dTis','zvt'):
            z=np.asarray(var[key],dtype='<f8')
            assert z.shape==(NMC,) and np.isfinite(z).all()
            self.h.update(np.ascontiguousarray(z).tobytes())
        for key in ('Lg','Tsh','W','Tis'):
            v=d[key]+var['d'+key]; lo,hi=BOUNDS[key]
            self.mask|=(v<lo)|(v>hi)
        return self.m(d,typ,var)

def stat(z):
    z=np.asarray(z,float)
    return None if not len(z) else {'min':float(z.min()),'median':float(np.median(z)),'mean':float(z.mean()),'max':float(z.max())}

def main():
    x,A,chk=locked_inputs()
    base=fit_model('kit_area')
    assert base.kit_area==A[ARMS[0]]
    records={m:[] for m in ARMS}; tapes={}
    for mode in ARMS:
        m=copy.copy(base);m.avt_mode=mode;m.avt=A[mode].copy()
        for seed in SEEDS:
            row=[]
            for c in range(5):
                d=dict(zip(DEV_KEYS,x['geometry'][c].tolist()))
                w=x['widths'][c];a=Audit(m)
                r={'cell':c,'seed':seed,'valid':False}
                try:
                    M=sram_mc(a,d,float(w[2]),float(w[1]),float(w[0]),NMC,np.random.default_rng(seed))
                    assert a.n==5 and all(np.asarray(v).shape==(NMC,) and np.isfinite(v).all() for v in M.values())
                    v=np.array([1e3*mean_minus_6sigma(M['rm']),1e3*mean_minus_6sigma(M['wm']),1e6*np.median(M['iread'])])
                    assert np.isfinite(v).all()
                    tape=a.h.hexdigest()
                    if seed in tapes: assert tapes[seed]==tape
                    else: tapes[seed]=tape
                    r.update(valid=True,metrics=dict(zip(METRICS,map(float,v))),strict=bool(np.all(v>=THRESHOLDS['strict'])),raw=bool(np.all(v>=THRESHOLDS['raw'])),
                        rm_mean_mV=float(1e3*np.mean(M['rm'])),rm_sd_mV=float(1e3*np.std(M['rm'])),
                        wm_mean_mV=float(1e3*np.mean(M['wm'])),wm_sd_mV=float(1e3*np.std(M['wm'])),
                        support_box_exit_count=int(a.mask.sum()))
                except (ValueError, FloatingPointError, AssertionError) as e:
                    r.update(invalid_reason=type(e).__name__)
                row.append(r)
            records[mode].append(row)
            print(mode,seed,'valid',sum(r['valid'] for r in row),'strict',sum(r.get('strict',False) for r in row),'raw',sum(r.get('raw',False) for r in row),flush=True)
            (HERE/'PRIVATE_seed_cell_metrics.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    result={}; final={}
    fd={'full_geometry_residual':x['full_fd_metrics'],'upper_marginal_nested_bc_p95_scenario':x['upper_fd_metrics']}
    for mode,rows in records.items():
        val=np.array([[r['valid'] for r in row] for row in rows])
        v=np.array([[list(r['metrics'].values()) if r['valid'] else [np.nan]*3 for r in row] for row in rows])
        exitct=np.array([[r.get('support_box_exit_count',np.nan) for r in row] for row in rows])
        o={'attempts':int(val.size),'valid':int(val.sum()),'invalid':int((~val).sum()),
           'margins_all_valid_seed_cell':{k:stat(v[:,:,i][val]) for i,k in enumerate(METRICS)},
           'support_box_exit_pct_valid_tape':stat(100*exitct[val]/NMC),
           'seed_counts':{},'across_seeds':{},'component_fail_counts':{}}
        o['seed_counts']={str(seed):{'valid':int(V.sum()),'invalid':int((~V).sum()),'strict':int(np.sum(V&np.all(z>=THRESHOLDS['strict'],axis=1))),'raw':int(np.sum(V&np.all(z>=THRESHOLDS['raw'],axis=1))),
                     'margin_summary':{k:stat(z[V,i]) for i,k in enumerate(METRICS)}} for seed,z,V in zip(SEEDS,v,val)}
        for gate,threshold in THRESHOLDS.items():
            passing=val&np.all(v>=threshold,axis=2)
            ct=passing.sum(0)
            o['across_seeds'][gate]={'all_four_cells':int(np.sum(ct==4)),'any_cells':int(np.sum(ct>0)),'all_valid_cells':int(val.all(0).sum()),'pass_count_histogram_over_cells':np.bincount(ct,minlength=5).tolist(),'total_passing_seed_cells':int(passing.sum())}
            o['component_fail_counts'][gate]={k:int(np.sum(val&(v[:,:,i]<threshold[i]))) for i,k in enumerate(METRICS)}
            final[mode,gate]=passing
        if mode in fd:
            diff=v-fd[mode][None,:,:]*np.array([1e3,1e3,1e6])
            o['MC_minus_FD_nominal_current_or_margin']={k:stat(diff[:,:,i][val]) for i,k in enumerate(METRICS)}
        result[mode]=o
    all_valid=all(result[m]['invalid']==0 for m in ARMS)
    pub={'scope':'Prospective four independent fixed seeds on all five prior full residual strict-FD pass cells; supplied-kit nonlinear sram_mc driven by full-training OffsetCircuitModel. No selection, new geometry, physical evidence, hidden truth, actual yield or official score. The p95 coefficient scenario is not joint confidence.',
         'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'input_hashes':chk,
         'fixed_cells':5,'fixed_origin_counts':{'original':4,'combined1':1},'seeds':SEEDS,'nmc':NMC,'AVT_V_um':A,'thresholds_mV_mV_uA':THRESHOLDS,
         'raw_mc_scenarios_attempted':len(ARMS)*len(SEEDS)*5*NMC,'all_fully_valid':all_valid,'arm_results':result,
         'all_mode_seed_joint':{g:{'passing_seed_cell_across_all_3':int(np.logical_and.reduce([final[m,g] for m in ARMS]).sum()),'passing_cells_all_12':int(np.logical_and.reduce([final[m,g] for m in ARMS]).all(0).sum())} for g in THRESHOLDS}}
    (HERE/'public_summary.json').write_text(json.dumps(pub,indent=2,allow_nan=False)+'\n')
    print('JOINT',pub['all_mode_seed_joint'],flush=True)
if __name__=='__main__':main()
