"""Frozen seven Task2 knobs, same B replay gates; no optimization, MC or official score."""
import sys,json,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'delivery'))
from task2_iso_replay import replay, metrics, leak, SPEC, CircuitModel, SmoothLeakageCircuitModel
from hybrid_circuit_model import HybridCircuitModel

def compare(a,b):
    a={q['knob']:q for q in a};b={q['knob']:q for q in b};assert set(a)==set(b);k=list(a)
    d=[abs(a[x]['tpd_iso_pct']-b[x]['tpd_iso_pct']) for x in k]
    return dict(mean_abs_delay_pp=float(np.mean(d)),max_abs_delay_pp=float(np.max(d)),rank_matches=int(sum(a[x]['rank']==b[x]['rank'] for x in k)),sign_matches=int(sum(np.sign(a[x]['tpd_iso_pct'])==np.sign(b[x]['tpd_iso_pct']) for x in k)),raw_n_Ioff_sign_matches=int(sum(np.sign(a[x]['Ioff'])==np.sign(b[x]['Ioff']) for x in k)))
def replay_or_hold(model):
    try:return replay(model)
    except ValueError as e:
        ref=dict(SPEC['reference_device'],W=20.);r=metrics(model,ref);fails=[]
        for step in SPEC['knob_steps']:
            d=dict(ref);d[step['knob']]+=step['step']
            try:
                y=leak(model,dict(d,Vth0=np.linspace(.2,.7,101)));z=np.log(y/r['leak']);diff=np.diff(np.log(y));fails.append(dict(knob=step['knob'],finite_positive=bool(np.isfinite(y).all() and np.all(y>0)),nondecreasing_steps=int(np.sum(diff>=0)),max_log_leak_diff=float(np.max(diff)),sign_crossings=int(np.sum(z[1:]*z[:-1]<0)+np.sum(z==0)),proper_bracket=bool(z[0]>0 and z[-1]<0)))
            except ValueError as err:fails.append(dict(knob=step['knob'],error=str(err)))
        return dict(engineering_gate='HOLD',reason=str(e),diagnostic=fails),None,None

def main():
    out={};rows={}
    for name,ctor in [('anchor',CircuitModel),('B',SmoothLeakageCircuitModel),('B_RBF',HybridCircuitModel)]:
        t=time.monotonic();s,r,c=replay_or_hold(ctor());s['elapsed_s']=time.monotonic()-t
        if c:s['max_grid_log_leak_diff']=max(q['max_grid_log_leak_diff'] for q in c)
        out[name]=s;rows[name]=r
    if rows['B_RBF'] is not None:
        out['comparison']={name:compare(rows['B_RBF'],rows[name]) for name in ('anchor','B') if rows[name] is not None}
    out['note']='Each arm matched to its own reference leakage; not R11, not observed hidden score. Unconstrained root outside nominal range is HOLD, never clamped.'
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
