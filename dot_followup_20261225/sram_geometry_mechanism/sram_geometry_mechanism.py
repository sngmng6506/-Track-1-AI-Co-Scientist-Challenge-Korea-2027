"""Fixed-area global nominal geometry perturbations on historical SRAM stencil."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib,argparse,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/p) for p in ('delivery','practical','task1_vt_offset')]
from sram_locked_reconstruction import (
    make_cells, evaluate, support_probability, DEV_KEYS, BOUNDS, process_ok,
    sram_metrics, POL, AXES, SIGMA, STEP, TARGETS
)
from offset_circuit_model import fit_model
from circuit_model import R19_REPORTED

CHANGES=(('Lg',.25),('Tsh',.15),('Tis',.20),('Tsp',.25),('Vth0',.005))

def maximum_delta(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        return max(maximum_delta(a[k],b[k]) for k in a if k!='minutes')
    if isinstance(a,list):
        assert len(a)==len(b)
        return max(maximum_delta(x,y) for x,y in zip(a,b))
    return abs(float(a)-float(b))

def eval_stencil(model,g,w):
    n=len(w);assert n>0
    ds=[dict(g,W=w[:,i]) for i in range(5)]
    base=[model(d,p) for d,p in zip(ds,POL)]
    mdl=sram_metrics(*base)
    grads={'rm':[],'wm':[]};calls=0
    for role in range(5):
        for axis,s in zip(AXES,SIGMA):
            vals=[]
            for sign in (-1,1):
                pert=base.copy()
                pert[role]=model(ds[role],POL[role],{axis:sign*STEP*s})
                vals.append(sram_metrics(*pert));calls+=n
            for k in grads: grads[k].append((vals[1][k]-vals[0][k])/(2*STEP))
    assert calls==50*n
    sd={k:np.linalg.norm(np.stack(v,axis=1),axis=1) for k,v in grads.items()}
    ret=dict(rm6=mdl['rm']-6*sd['rm'],wm6=mdl['wm']-6*sd['wm'],iread=mdl['iread'],
             rmsd=sd['rm'],wmsd=sd['wm'],rmean=mdl['rm'],wmean=mdl['wm'])
    assert all(v.shape==(n,) and np.isfinite(v).all() for v in ret.values())
    return ret,calls

def stats(x,scale=1.):
    a=np.asarray(x)*scale
    if not len(a):return None
    return dict(mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()))

def summary(x,red):
    strict=(x['rm6']>=.008)&(x['wm6']>=.008)&(x['iread']>=31e-6)&(red>=.025-1e-12)
    raw=(x['rm6']>=0)&(x['wm6']>=0)&(x['iread']>=30e-6)
    y=dict(strict_pass=int(strict.sum()),raw_point_proxy_pass=int(raw.sum()),
           rm6_ge8=int((x['rm6']>=.008).sum()),wm6_ge8=int((x['wm6']>=.008).sum()),
           iread_ge31=int((x['iread']>=31e-6).sum()),rm6_mV=stats(x['rm6'],1e3),
           wm6_mV=stats(x['wm6'],1e3),balanced_mV=stats(np.minimum(x['rm6'],x['wm6']),1e3),
           iread_uA=stats(x['iread'],1e6))
    y['areas']={str(int(round(1000*a))):dict(n=int(v.sum()),strict=int(strict[v].sum()),raw=int(raw[v].sum()),
            max_balanced_mV=float(np.minimum(x['rm6'][v],x['wm6'][v]).max()*1e3) if v.any() else None)
               for a in TARGETS for v in [np.isclose(red,a,rtol=0,atol=1e-12)]}
    return y,strict,raw

def run(mode):
    start=time.perf_counter()
    g,w,red=make_cells()
    assert len(w)==480
    take=np.arange(0,480,5)
    g0={k:v[take] for k,v in g.items()};w0=w[take];red0=red[take]
    assert np.allclose(w0[:,0],w0[:,1]) and len(w0)==96
    model=fit_model('kit_area');model.avt_mode=mode
    model.avt=model.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
    old=json.loads((HERE.parent/'vt_offset_sram'/(mode+'_aggregate.json')).read_text())['result']['offset_RBF']['locked_metrics']
    hist,arrays=evaluate(model,g,w,red)
    hist={k:v for k,v in hist.items() if k!='minutes'}
    fp=maximum_delta(hist,old);assert fp<1e-9,fp
    base,calls=eval_stencil(model,g0,w0)
    fpd=max(float(np.max(abs(base[k]-a[:,:,0].ravel()))) for k,a in zip(('rm6','wm6','iread','rmsd','wmsd'),arrays))
    # Vectorization batch shapes can create floating-point CP differences;
    # all reported nominal/evaluator metrics must agree to explicit tiny tolerance.
    assert fpd<=1e-10,fpd
    basem,_,_=summary(base,red0)
    out={'mode':mode,'scope':'fixed global geometry FD diagnostic (model nominal + linearized six-sigma), not actual MC/scorer/adoption',
         'archived_480_fingerprint_max_abs':fp,'uniform_control_96_fingerprint_max_abs':fpd,
         'controls':basem,'control_support_probability':stats(support_probability(g0,w0)),
         'directions':{},'fixed_stencil_scenarios':calls}
    for key,step in CHANGES:
        for sign in (-1,1):
            label=key+('+' if sign>0 else '-')
            gp={k:v.copy() for k,v in g0.items()}
            gp[key]+=sign*step
            legal=np.ones(len(w0),dtype=bool)
            for k in DEV_KEYS:legal&=(gp[k]>=BOUNDS[k][0])&(gp[k]<=BOUNDS[k][1])
            legal&=process_ok(gp)
            count=int(legal.sum())
            rec={'step':sign*step,'legal_pairs':count,'nominal_illegal_pairs':len(w0)-count}
            if count==0:
                rec['status']='HOLD no legal endpoints'
            else:
                sub={k:v[legal] for k,v in gp.items()}
                try:
                    x,calls=eval_stencil(model,sub,w0[legal])
                    out['fixed_stencil_scenarios']+=calls
                    before={k:v[legal] for k,v in base.items()}
                    y,strict,raw=summary(x,red0[legal])
                    y0,strict0,raw0=summary(before,red0[legal])
                    delta={k:x[k]-before[k] for k in x}
                    bal=np.minimum(x['rm6'],x['wm6'])-np.minimum(before['rm6'],before['wm6'])
                    bal3=bal>=.003
                    rm_nw=delta['rm6']>=-1e-12
                    ir_nw=delta['iread']>=-1e-12
                    paired=bal3&rm_nw&ir_nw
                    rec.update(status='EVALUATED',before=y0,after=y,
                               paired_balanced_gain_ge3=int(bal3.sum()),
                               paired_balanced_ge3_read_nonworse=int(paired.sum()),
                               rm6_nonworse=int(rm_nw.sum()),iread_nonworse=int(ir_nw.sum()),
                               strict_paired_improvement=int((strict&paired).sum()),
                               raw_new=int((raw&~raw0).sum()),raw_lost=int((~raw&raw0).sum()),
                               delta={k:stats(delta[k],1e6 if k=='iread' else 1e3) for k in delta},
                               delta_balanced_mV=stats(bal,1e3),
                               support_box_exit_before=stats(support_probability({k:v[legal] for k,v in g0.items()},w0[legal])),
                               support_box_exit_after=stats(support_probability(sub,w0[legal])))
                except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
                    rec['status']='HOLD_INVALID_STENCIL'
                    rec['error']=str(e)
            out['directions'][label]=rec
            print(mode,label,rec['status'],count,rec.get('paired_balanced_ge3_read_nonworse'),rec.get('strict_paired_improvement'),flush=True)
    out.update(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               lock_sha256=hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
               total_strict_paired_improvement=sum(q.get('strict_paired_improvement',0) for q in out['directions'].values()),
               total_paired_balanced_ge3_read_nonworse=sum(q.get('paired_balanced_ge3_read_nonworse',0) for q in out['directions'].values()),
               valid_pairs=sum(q['legal_pairs'] for q in out['directions'].values() if q['status']=='EVALUATED'),
               elapsed_seconds=time.perf_counter()-start)
    (HERE/(mode+'_aggregate.json')).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('COMPLETE',mode,out['total_paired_balanced_ge3_read_nonworse'],out['total_strict_paired_improvement'],out['valid_pairs'],out['elapsed_seconds'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('kit_area','r19_reported'));run(a.parse_args().mode)
