"""One fixed physically motivated nominal capacitance change per prior point."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.stats import qmc
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';sys.path.insert(0,str(P))
import smooth_leakage_circuit_model as sm
from mbcfet_kit import compact as c
m=sm.fit_model('kit_area');keys=[k for k in c.DEV_KEYS if k!='Vth0']+['Wn','Wp'];bounds=np.array([c.BOUNDS[k if k not in ('Wn','Wp') else 'W'] for k in keys]);x=qmc.scale(qmc.Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1]);x=x[c.process_ok({k:x[:,keys.index(k)] for k in keys if k not in ('Wn','Wp')})];assert len(x)==125
points=json.load(open(HERE.parent/'rare'/'private_points.json'));assert len(points)==6
order=['Tsp','ksp','Tis'];direction={'Tsp':1.,'ksp':-1.,'Tis':1.}
def legal(d):return bool(c.process_ok(d)) and all(c.BOUNDS[k][0]<=d[k]<=c.BOUNDS[k][1] for k in c.DEV_KEYS) and all(c.BOUNDS['W'][0]<=d[k]<=c.BOUNDS['W'][1] for k in ['Wn','Wp'])
def calc(d):
    if not legal(d):raise ValueError('nominal input outside constraints')
    dn={k:d[k] for k in c.DEV_KEYS};dp=dn.copy();dn['W']=d['Wn'];dp['W']=d['Wp'];cn=m(dn,'n');cp=m(dp,'p');out=c.logic_metrics(cn,cp);vals=np.array([out['cl'],cn['Cside']+cp['Cside'],out['tpd'],out['leak']],float)
    if not np.isfinite(vals).all() or not np.all(vals>0):raise ValueError('invalid nominal output')
    return vals
def log_deriv(d,knob):
    a,b=c.BOUNDS[knob];h=.01*(b-a);p=d.copy();q=d.copy();p[knob]+=h;q[knob]-=h
    if not legal(p) or not legal(q):return None
    return (np.log(calc(p))-np.log(calc(q)))/(2*h)
results=[]
for j,pt in enumerate(points):
    i=int(pt['index']);assert 0<=i<len(x);base=dict(zip(keys,x[i]));base['Vth0']=float(pt['Vth0']);baseout=calc(base);Vd=log_deriv(base,'Vth0');rec={'opaque':j,'class':pt['class'],'eligible_knobs':0,'status':'STOP_NO_GRADIENT','derivatives':{}};choices=[]
    for knob in order:
        L,H=c.BOUNDS[knob];h=.1*(H-L)*direction[knob];der=log_deriv(base,knob);cand=base.copy();cand[knob]+=h;detail={'stencil_valid':der is not None,'step_legal':legal(cand),'Vth_stencil_valid':Vd is not None}
        if der is not None:
            change=der*h;detail.update(linear_fixed_CL_decrease=float(1-np.exp(change[0])),linear_fixed_Cside_decrease=float(1-np.exp(change[1])),linear_fixed_delay_decrease=float(1-np.exp(change[2])))
            if Vd is not None and Vd[2]>0:
                dv=-change[2]/Vd[2];leakdec=1-np.exp(change[3]+Vd[3]*dv);detail.update(projected_headroom_mV=float(1e3*dv),projected_same_delay_leakage_decrease=float(leakdec));ok=legal(cand) and 1-np.exp(change[0])>=.005 and change[1]<0 and 1-np.exp(change[2])>=.005 and dv>=.002 and base['Vth0']+dv<=.5 and leakdec>=.02;detail['eligible']=bool(ok)
                if ok:choices.append((float(leakdec),knob,cand))
        rec['derivatives'][knob]=detail
    rec['eligible_knobs']=len(choices)
    if not choices:results.append(rec);print(json.dumps(rec),flush=True);continue
    lc,knob,new=max(choices,key=lambda a:(a[0],-order.index(a[1])));rec['chosen_knob']=knob;f0=calc(new);rec['fixed_actual_CL_decrease']=float(1-f0[0]/baseout[0]);rec['fixed_actual_delay_decrease']=float(1-f0[2]/baseout[2]);rec['fixed_actual_Cside_decrease']=float(1-f0[1]/baseout[1])
    if rec['fixed_actual_CL_decrease']<.005 or f0[2]>=baseout[2]:rec['status']='FAIL_ACTUAL_STEP';results.append(rec);print(json.dumps(rec),flush=True);continue
    vlo=base['Vth0'];vhi=.5;vg=np.linspace(vlo,vhi,9);dg=[]
    for v in vg:temp=new.copy();temp['Vth0']=float(v);dg.append(calc(temp)[2])
    if not np.all(np.diff(dg)>0) or dg[-1]<baseout[2]:rec['status']='FAIL_RESTORE_BRACKET';results.append(rec);print(json.dumps(rec),flush=True);continue
    for _ in range(24):
        v=(vlo+vhi)/2;temp=new.copy();temp['Vth0']=v
        if calc(temp)[2]<baseout[2]:vlo=v
        else:vhi=v
    new['Vth0']=(vlo+vhi)/2;f=calc(new);rec.update(actual_headroom_mV=float(1e3*(new['Vth0']-base['Vth0'])),actual_same_delay_relative_error=float(abs(f[2]/baseout[2]-1)),actual_CL_decrease=float(1-f[0]/baseout[0]),actual_Cside_decrease=float(1-f[1]/baseout[1]),actual_nominal_leakage_decrease=float(1-f[3]/baseout[3]));ok=legal(new) and rec['actual_headroom_mV']>=2 and rec['actual_same_delay_relative_error']<=1e-6 and rec['actual_CL_decrease']>=.005 and rec['actual_nominal_leakage_decrease']>=.02
    assert all(new[k]==base[k] for k in base if k not in [knob,'Vth0']);rec['status']='PASS_SCREEN_ONLY' if ok else 'FAIL_FINAL_GATE';results.append(rec);print(json.dumps(rec),flush=True)
counts={s:sum(x['status']==s for x in results) for s in set(x['status'] for x in results)};print('counts',counts);(HERE/'capacitance_mechanism_aggregate.json').write_text(json.dumps({'counts':counts,'results':results},indent=2,allow_nan=False))
