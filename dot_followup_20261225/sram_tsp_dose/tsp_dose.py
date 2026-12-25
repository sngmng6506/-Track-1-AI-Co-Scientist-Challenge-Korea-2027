"""Fixed Tsp decrement dose response after small-step mechanism result."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import argparse,sys,time,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_geometry_mechanism'))
from sram_geometry_mechanism import make_cells,eval_stencil,summary,maximum_delta,stats,fit_model,R19_REPORTED,process_ok,DEV_KEYS,BOUNDS,support_probability
def run(mode):
    t=time.perf_counter(); g,w,red=make_cells(); idx=np.arange(0,len(w),5)
    g0={k:x[idx] for k,x in g.items()};w=w[idx];red=red[idx];assert len(w)==96
    model=fit_model('kit_area');model.avt_mode=mode;model.avt=model.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
    base,calls=eval_stencil(model,g0,w);bm,_,_=summary(base,red)
    old=json.loads((HERE.parent/'sram_geometry_mechanism'/f'{mode}_aggregate.json').read_text())
    assert maximum_delta(bm,old['controls'])<=1e-10
    out={'scope':'post-result exploratory Tsp-only fixed uniform96 dose response; model FD not actual MC/score or adoption','mode':mode,'base':bm,'base_summary_parity':maximum_delta(bm,old['controls']),
         'steps':{},'stencil_scenarios':calls}
    legal0=None;prev_full=None
    for step in (-.25,-.75,-1.0):
        gp={k:v.copy() for k,v in g0.items()};gp['Tsp']+=step
        legal=np.ones(len(w),bool)
        for k in DEV_KEYS: legal&=(gp[k]>=BOUNDS[k][0])&(gp[k]<=BOUNDS[k][1])
        legal&=process_ok(gp)
        rec=dict(legal=int(legal.sum()),illegal=int((~legal).sum()))
        if not legal.any():rec['status']='HOLD_NO_LEGAL'
        else:
            try:
                x,calls=eval_stencil(model,{k:v[legal] for k,v in gp.items()},w[legal]);out['stencil_scenarios']+=calls
                before={k:v[legal] for k,v in base.items()};m,s,r=summary(x,red[legal]);m0,s0,r0=summary(before,red[legal])
                delta={k:x[k]-before[k] for k in x}
                bal=np.minimum(x['rm6'],x['wm6'])-np.minimum(before['rm6'],before['wm6'])
                paired=(bal>=.003)&(delta['rm6']>=-1e-12)&(delta['iread']>=-1e-12)
                rec.update(status='EVALUATED',before=m0,after=m,balanced_gain_ge3=int((bal>=.003).sum()),balanced_gain_ge3_rm6_read_nonworse=int(paired.sum()),
                           strict_paired=int((s&paired).sum()),new_raw_point_proxy=int((r&~r0).sum()),raw_point_proxy_lost=int((~r&r0).sum()),
                           rm6_nonworse=int((delta['rm6']>=-1e-12).sum()),iread_nonworse=int((delta['iread']>=-1e-12).sum()),
                           wm6_nonworse=int((delta['wm6']>=-1e-12).sum()),
                           delta_balanced_mV=stats(bal,1e3),delta={k:stats(v,1e6 if k=='iread' else 1e3) for k,v in delta.items()},
                           support_box_exit_after=stats(support_probability({k:v[legal] for k,v in gp.items()},w[legal])))
                if step==-.25:
                    # Reproduce previous small-step aggregate with identical 90 legal rows.
                    p=maximum_delta(m,old['directions']['Tsp-']['after'])
                    assert p<=1e-10
                    rec['small_step_after_summary_parity']=p
                    legal0=legal.copy()
                    prev_full={k:np.full(len(w),np.nan) for k in x}
                    for k,v in x.items():prev_full[k][legal]=v
                else:
                    assert legal0 is not None and np.all(~legal|legal0)
                    prev={k:v[legal] for k,v in prev_full.items()}
                    prevm,_,_=summary(prev,red[legal])
                    more=np.minimum(x['rm6'],x['wm6'])-np.minimum(prev['rm6'],prev['wm6'])
                    rec.update(matched_small_step=prevm,matched_small_step_balanced_gain_mV=stats(more,1e3),
                               matched_small_step_delta={k:stats(x[k]-prev[k],1e6 if k=='iread' else 1e3) for k in x})
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:rec.update(status='HOLD_INVALID',error=str(e))
        out['steps'][str(step)]=rec
        print(mode,step,rec['status'],rec.get('legal'),rec.get('balanced_gain_ge3_rm6_read_nonworse'),rec.get('strict_paired'),flush=True)
    out['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();out['lock_sha256']=hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest()
    out['elapsed_seconds']=time.perf_counter()-t
    (HERE/f'{mode}_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('kit_area','r19_reported'));run(a.parse_args().mode)
