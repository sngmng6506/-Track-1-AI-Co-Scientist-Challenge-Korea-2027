"""Frozen Tsh boundary precision diagnostic; no model/candidate or gate change."""
import os,sys,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy.optimize import brentq
P=Path(__file__).resolve();R=P.parent.parent
sys.path[:0]=[str(R/'delivery'),str(R/'latent_kernel')]
from task2_iso_replay import SmoothLeakageCircuitModel, SPEC
from hybrid_circuit_model import HybridCircuitModel
from mbcfet_kit import VDD, ids, logic_metrics
from mbcfet_kit.compact import C_WIRE,FANOUT

def independent(cn,cp,iters):
    cin=.7*(cn['Cint']+cp['Cint'])+2*(cn['Cside']+cp['Cside']);cout=2*(cn['Cside']+cp['Cside'])+cn['Cj']+cp['Cj'];cl=FANOUT*cin+cout+C_WIRE
    ie=lambda c:.5*(ids(c,VDD,VDD/2,iters=iters)+ids(c,VDD/2,VDD,iters=iters))
    delay=.5*(cl*VDD/(2*ie(cn))+cl*VDD/(2*ie(cp)))
    leak=.5*(ids(cn,0.,VDD,iters=iters)+ids(cp,0.,VDD,iters=iters))
    return {'tpd':float(delay),'leak':float(leak)}

def run(model):
    ref=dict(SPEC['reference_device'],W=20.);d=dict(ref,Tsh=ref['Tsh']+next(s['step'] for s in SPEC['knob_steps'] if s['knob']=='Tsh'));limit=SPEC['bounds']['Vth0'][1]
    rr=(model(ref,'n'),model(ref,'p'));ep=(model(dict(d,Vth0=limit),'n'),model(dict(d,Vth0=limit),'p'));out={}
    for it in (24,48,64):
        b=independent(*rr,it);endpoint=independent(*ep,it)
        if it==24:
            for a,cp in ((b,rr),(endpoint,ep)):
                actual=logic_metrics(*cp);assert all(np.isclose(a[k],actual[k],rtol=1e-14,atol=0) for k in ('tpd','leak'))
        def at(v):
            g=dict(d,Vth0=v);return independent(model(g,'n'),model(g,'p'),it)
        def residual(v):return np.log(at(v)['leak']/b['leak'])
        assert residual(.49)>0 and residual(.51)<0
        x=float(brentq(residual,.49,.51,xtol=1e-14));a=at(x);root_pct=100*(a['tpd']/b['tpd']-1);ep_pct=100*(endpoint['tpd']/b['tpd']-1)
        out[str(it)]={'root_overrun_V':x-limit,'root_leak_residual_pct':100*(a['leak']/b['leak']-1),'endpoint_leak_excess_pct':100*(endpoint['leak']/b['leak']-1),'root_delay_vs_endpoint_abs_pp':abs(root_pct-ep_pct),'seven_knob_mean_abs_error_change_upper_pp':abs(root_pct-ep_pct)/7,'nominal_range_gate':'HOLD' if x>limit else 'PASS'}
    out['root_precision_shift_V']={k:abs(out[k]['root_overrun_V']-out['24']['root_overrun_V']) for k in ('48','64')};out['kit_outer_bisection_final_width_V']=(.7-.2)/2**30;return out

if __name__=='__main__':
    print(json.dumps({name:run(ctor()) for name,ctor in [('B',SmoothLeakageCircuitModel),('B_RBF',HybridCircuitModel)]},indent=2,allow_nan=False))
