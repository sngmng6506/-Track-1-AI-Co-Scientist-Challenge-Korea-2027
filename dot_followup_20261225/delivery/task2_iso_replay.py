"""Fixed 7-knob Task2 engineering replay against kit evaluator. No hidden truth, MC, or submission. Nominal-range HOLD is distinct from numerical root PASS."""
import argparse, os, json, sys, time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'practical'))
import numpy as np
from scipy.optimize import brentq
from circuit_model import CircuitModel
from smooth_leakage_circuit_model import SmoothLeakageCircuitModel
from mbcfet_kit import SPEC, extract, cgg, VDD, logic_metrics, process_ok

def metrics(model,d):
    n=model(d,'n');p=model(d,'p');e=extract(n);l=logic_metrics(n,p)
    return dict(Ieff=e['Ieff'],Ioff=e['Ioff'],Cgg=cgg(n,VDD),Rs=n['Rs'],tpd=l['tpd'],leak=l['leak'])

def leak(model,d):
    return logic_metrics(model(d,'n'),model(d,'p'))['leak']

def replay(model):
    ref=dict(SPEC['reference_device'],W=20.); lim=SPEC['bounds']['Vth0'];r=metrics(model,ref);rows=[];checks=[]
    for step in SPEC['knob_steps']:
        d=dict(ref);d[step['knob']]+=step['step'];m=metrics(model,d)
        grid=np.linspace(.2,.7,101);y=leak(model,dict(d,Vth0=grid));res=np.log(y/r['leak'])
        valid=bool(np.all(np.isfinite(y)) and np.all(y>0) and np.all(np.diff(y)<0) and res[0]>0 and res[-1]<0)
        crossings=int(np.sum(res[1:]*res[:-1]<0)+np.sum(res==0))
        if not valid or crossings!=1: raise ValueError('no unique observed bracket/monotonic grid; no clipping')
        x=float(brentq(lambda v:float(np.log(leak(model,dict(d,Vth0=v))/r['leak'])),.2,.7,xtol=1e-14));a=metrics(model,dict(d,Vth0=x));lo,hi=.2,.7
        for _ in range(30):
            mid=(lo+hi)*.5
            if leak(model,dict(d,Vth0=mid))>r['leak']:lo=mid
            else:hi=mid
        b=metrics(model,dict(d,Vth0=hi))
        row={k:float(100*(m[k]/r[k]-1)) for k in ('Ieff','Ioff','Cgg','Rs')};row['tpd_iso_pct']=float(100*(a['tpd']/r['tpd']-1));assert np.isfinite(list(row.values())).all()
        within=bool(lim[0]<=x<=lim[1]);ck=dict(knob=step['knob'],root=x,in_nominal=within,leak_pct=float(100*(a['leak']/r['leak']-1)),max_grid_log_leak_diff=float(np.max(np.diff(np.log(y)))),grid_crossings=crossings,baseline_abs_tpd_delta_pp=float(abs(100*(b['tpd']-a['tpd'])/r['tpd'])),process_ok=bool(process_ok(d)))
        if not within:
            endpoint=lim[1] if x>lim[1] else lim[0];e=metrics(model,dict(d,Vth0=endpoint));ck['out_of_nominal_V']=float(abs(endpoint-x));ck['endpoint_leak_pct']=float(100*(e['leak']/r['leak']-1));ck['endpoint_tpd_iso_pct']=float(100*(e['tpd']/r['tpd']-1))
        rows.append(dict(knob=step['label'],**row));checks.append(ck)
    rows.sort(key=lambda q:q['tpd_iso_pct']); assert len(rows)==7 and len({q['knob'] for q in rows})==7
    for i,q in enumerate(rows,1): q['rank']=i
    nsum=dict(numerical_pass=sum(c['process_ok'] and c['grid_crossings']==1 and c['max_grid_log_leak_diff']<0 and abs(c['leak_pct'])<=1e-5 and c['baseline_abs_tpd_delta_pp']<=1e-5 for c in checks),nominal_range_pass=sum(c['in_nominal'] for c in checks),max_abs_self_leak_pct=max(abs(c['leak_pct']) for c in checks),max_abs_bisection_delta_pp=max(c['baseline_abs_tpd_delta_pp'] for c in checks),outside_nominal=[{k:c[k] for k in ('knob','out_of_nominal_V','endpoint_leak_pct')} for c in checks if not c['in_nominal']])
    nsum['engineering_gate']='PASS' if nsum['numerical_pass']==7 else 'HOLD';nsum['nominal_range_gate']='PASS' if nsum['nominal_range_pass']==7 else 'HOLD'
    return nsum,rows,checks

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--private-rows',action='store_true');args=parser.parse_args();out={};results={}
    for label,ctor in [('anchor',CircuitModel),('B',SmoothLeakageCircuitModel)]:
        t=time.monotonic();s,r,c=replay(ctor());s['elapsed_s']=time.monotonic()-t;out[label]=s;results[label]=(r,c)
    a={q['knob']:q for q in results['anchor'][0]};b={q['knob']:q for q in results['B'][0]};diff=[abs(a[k]['tpd_iso_pct']-b[k]['tpd_iso_pct']) for k in a]
    out['comparison']=dict(mean_abs_delay_pp=float(np.mean(diff)),max_abs_delay_pp=float(np.max(diff)),rank_matches=int(sum(a[k]['rank']==b[k]['rank'] for k in a)),sign_matches=int(sum(np.sign(a[k]['tpd_iso_pct'])==np.sign(b[k]['tpd_iso_pct']) for k in a)),note='Recovered cubic vs B, own reference per arm; not R11, hidden score, or approval')
    if args.private_rows: out['PRIVATE']=results
    print(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
