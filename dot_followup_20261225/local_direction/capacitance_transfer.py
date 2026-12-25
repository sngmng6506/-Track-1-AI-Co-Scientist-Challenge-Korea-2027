"""Test only prior four nominal-cap mechanism proposals in fixed p99 proxy."""
import sys,types,time,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical';sys.path.insert(0,str(P))
import smooth_leakage_circuit_model as sm
t0=time.monotonic();adapter=sm.fit_model('kit_area');exact=sm.invert_cp;shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:adapter;real=sys.modules['circuit_model'];sys.modules['circuit_model']=shim
src=(P/'conditional_logic.py').read_bytes();ns={'__name__':'cap_transfer','__file__':str(P/'conditional_logic.py')}
try:exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
finally:sys.modules['circuit_model']=real
keys=ns['keys'];c=ns['c'];bounds=ns['bounds'];low=bounds[:,0];classes={'A':(.75,6.60),'B':(.35,6.85)};shape=ns['qmc'].scale(ns['qmc'].Sobol(len(keys),scramble=True,seed=271204).random_base2(7),low,bounds[:,1]);shape=shape[c.process_ok({k:shape[:,i] for i,k in enumerate(keys) if k not in ('Wn','Wp')})];assert len(shape)==125
points=json.load(open(HERE.parent/'rare'/'private_points.json'));assert len(points)==6;changes={0:('ksp',-.3),1:('ksp',-.3),3:('Tis',+.4),4:('ksp',-.3)};ix=np.array(list(changes));base=np.vstack([shape[points[j]['index']] for j in ix]);proposal=base.copy()
for k,idx in enumerate(ix):
    knob,step=changes[int(idx)];proposal[k,keys.index(knob)]+=step;assert np.count_nonzero(proposal[k]!=base[k])==1
x=np.stack([base,proposal],axis=1).reshape(-1,len(keys));cls=[points[j]['class'] for j in ix];slim=np.repeat([classes[a][0] for a in cls],2);dlim=np.repeat([classes[a][1] for a in cls],2);grid=np.linspace(.25,.5,17);delay=ns['delay'];risk=ns['risk'];support=ns['support'];delta=ns['delta'];assert delta==.001090908 and ns['leakcap']==3e-9/1.35
def legal(xx,ss):return ((xx>=low)&(xx<=bounds[:,1])).all(1)&c.process_ok({k:xx[:,i] for i,k in enumerate(keys) if k not in ('Wn','Wp')})&(support(xx)<=ss)
def restore(xx,ss,dd):
    n=len(xx);out=np.full(n,np.nan);why=np.full(n,'geometry/support',dtype=object);i=np.flatnonzero(legal(xx,ss))
    if not len(i):return out,why
    yy=xx[i];D=np.array([delay(yy,np.full(len(i),z)) for z in grid]).T;mono=ns['monotonic'](D,False);g=mono&(D[:,0]<=dd[i]);why[i[~mono]]='delay nonmonotone';why[i[mono&~g]]='low-Vth speed';i=i[g];D=D[g];yy=yy[g];n=len(i)
    if not n:return out,why
    dl=dd[i];last=np.max(np.where(D<=dl[:,None],np.arange(17)[None,:],-1),axis=1);assert (last>=0).all();end=last==16;lo=grid[last].copy();hi=grid[np.minimum(last+1,16)].copy();fl=D[np.arange(n),last].copy();fh=D[np.arange(n),np.minimum(last+1,16)].copy();active=np.flatnonzero(~end);valid=np.ones(n,bool)
    for _ in range(16):
        if not len(active):break
        mid=(lo[active]+hi[active])/2;fm=delay(yy[active],mid);e1=1e-6*np.maximum(np.abs(fm),np.abs(fl[active]));e2=1e-6*np.maximum(np.abs(fm),np.abs(fh[active]));valid[active]&=(fm>=fl[active]-e1)&(fm<=fh[active]+e2);safe=fm<=dl[active];lo[active]=np.where(safe,mid,lo[active]);hi[active]=np.where(safe,hi[active],mid);fl[active]=np.where(safe,fm,fl[active]);fh[active]=np.where(safe,fh[active],fm)
    final=valid&(delay(yy,lo)<=dl)&legal(yy,ss[i]);why[i[~valid]]='midpoint order';why[i[valid&~final]]='final speed/support';out[i[final]]=lo[final];why[i[final]]='OK';return out,why
results=[]
try:
    v,why=restore(x,slim,dlim);vv=v.reshape(-1,2);wy=why.reshape(-1,2);good=np.isfinite(vv).all(1);refdiff=np.abs(vv[:,0]-np.array([points[j]['Vth0'] for j in ix]));good&=(refdiff<=.25/16/2**16+1e-13);allx=x.reshape(-1,2,len(keys))
    for j in range(len(ix)):
        rec={'opaque':int(ix[j]),'class':cls[j],'knob':changes[int(ix[j])][0],'restore_status':wy[j].tolist(),'base_frozen_Vth_match':bool(refdiff[j]<=.25/16/2**16+1e-13) if np.isfinite(refdiff[j]) else False,'base_frozen_Vth_abs_difference_V':float(refdiff[j]) if np.isfinite(refdiff[j]) else None}
        if not good[j]:rec['status']='HOLD_RESTORE'
        else:
            bx=allx[j];bv=vv[j];p1024=risk(bx,bv,ns['q1024']);p4096=risk(bx,bv,ns['norm_sob'](12,271208));a=np.vstack([p1024,p4096]);assert np.isfinite(a).all() and (a>=0).all() and (a<=1).all();sp=delay(bx,bv);su=support(bx);assert (sp<=dlim[2*j:2*j+2]).all() and (su<=slim[2*j:2*j+2]).all()
            rec.update(status='TRANSFER_COMPLETE',Vth0_restored_gain_mV=float((bv[1]-bv[0])*1e3),speed_ps=sp.tolist(),support_prob=su.tolist(),speed_pass=bool((sp<=dlim[2*j:2*j+2]).all()),support_pass=bool((su<=slim[2*j:2*j+2]).all()),stressed={'q1024_base_proposal':a[0].tolist(),'q4096_base_proposal':a[1].tolist(),'relative_reductions':(1-a[:,1]/a[:,0]).tolist() if (a[:,0]>0).all() else None,'proposal_over_target':(a[:,1]/delta).tolist(),'both_absolute_pass':bool((a[:,1]<=delta).all())})
            old=ns['leakcap'];ns['leakcap']=3e-9
            try:b=np.vstack([risk(bx,bv,ns['q1024']),risk(bx,bv,ns['norm_sob'](12,271208))])
            finally:ns['leakcap']=old
            rec['raw_diagnostic']={'cap_A':3e-9,'target':.01,'q1024_base_proposal':b[0].tolist(),'q4096_base_proposal':b[1].tolist(),'proposal_over_target':(b[:,1]/.01).tolist(),'both_raw_pass_diagnostic':bool((b[:,1]<=.01).all())}
        results.append(rec);print('PAIR',json.dumps(rec,allow_nan=False),flush=True)
except Exception as e:print('HOLD',repr(e),flush=True);raise
finally:sm.invert_cp=exact
summary={'results':results,'nominal_stopped':2,'transfer_complete':sum(r['status']=='TRANSFER_COMPLETE' for r in results),'stressed_passes':sum(r.get('stressed',{}).get('both_absolute_pass',False) for r in results),'source_sha256':hashlib.sha256(src).hexdigest(),'adapter_sha256':hashlib.sha256((P/'smooth_leakage_circuit_model.py').read_bytes()).hexdigest(),'wall_s':time.monotonic()-t0};print('AGGREGATE',json.dumps(summary,allow_nan=False),flush=True);(HERE/'capacitance_transfer_aggregate.json').write_text(json.dumps(summary,allow_nan=False,indent=2))
