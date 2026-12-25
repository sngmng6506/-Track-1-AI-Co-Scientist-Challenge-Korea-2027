"""Frozen speed-first feasibility screen on prior shapes; no new MC/coordinates."""
import sys,types,time,hashlib,json,argparse
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
parser=argparse.ArgumentParser();parser.add_argument("--private-points",help="Local-only diagnostic point export. Never publish output.");parser.add_argument("--skip-highres",action="store_true",help="Only after reference high-resolution run already completed; local indexing reproduction.");args=parser.parse_args()
if args.skip_highres and not args.private_points:parser.error("--skip-highres requires --private-points")
from smooth_leakage_circuit_model import fit_model
t0=time.monotonic();adapter=fit_model('kit_area')
shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:adapter;sys.modules['circuit_model']=shim
src=(P/'conditional_logic.py').read_bytes()
print('SOLVER_SHA256',hashlib.sha256(src).hexdigest(),'ADAPTER_SHA256',hashlib.sha256((P/'smooth_leakage_circuit_model.py').read_bytes()).hexdigest(),flush=True)
ns={'__name__':'replay','__file__':str(P/'conditional_logic.py')};exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
c=ns['c'];keys=ns['keys'];b=ns['bounds'];x=ns['qmc'].scale(ns['qmc'].Sobol(len(keys),scramble=True,seed=271204).random_base2(7),b[:,0],b[:,1]);x=x[c.process_ok({k:x[:,keys.index(k)] for k in keys if k not in ('Wn','Wp')})]
assert len(x)==125
grid=np.linspace(.25,.5,17);delay=ns['delay'];risk=ns['risk'];sup=ns['support'](x);delta=ns['delta'];assert delta==.001090908 and ns['leakcap']==3e-9/1.35
D=np.array([delay(x,np.full(len(x),v)) for v in grid]).T
good=ns['monotonic'](D,False)
# Risk direction empirical on prior locked 17-grid; not continuous certificate.
out={'legal':len(x),'delay_grid_monotone':int(good.sum()),'risk_grid_monotone_prior':125,'classes':{},'skip_highres':args.skip_highres};private_points=[]
print('GRID_DONE',len(x),'monotone',int(good.sum()),'wall',time.monotonic()-t0,flush=True)
for name,slim,dlim in [('A',.75,6.60),('B',.35,6.85)]:
 support_ok=(sup<=slim);g=good&support_ok&(D[:,0]<=dlim);ii=np.flatnonzero(g);n=len(ii)
 rec={'support_count':int(support_ok.sum()),'speed_support_initial':n,'grid_nonmonotone_in_support':int((support_ok&~good).sum()),'low_v_delay_fail_in_support':int((support_ok&good&(D[:,0]>dlim)).sum())}
 if not n:
  rec.update({'eligible_final':0,'coarse_pass':0,'fine_pass':0,'both_pass':0,'highres_tested':0,'highres_pass_descriptive':0});out['classes'][name]=rec;continue
 yy=x[ii];dd=D[ii];last=np.max(np.where(dd<=dlim,np.arange(17)[None,:],-1),axis=1);assert (last>=0).all();end=(last==16)
 lo=grid[last].copy();hi=grid[np.minimum(last+1,16)].copy();dl=dd[np.arange(n),last].copy();dh=dd[np.arange(n),np.minimum(last+1,16)].copy()
 active=np.flatnonzero(~end);valid=np.ones(n,bool)
 for _ in range(16):
  if not len(active):break
  mid=(lo[active]+hi[active])/2;dm=delay(yy[active],mid);tol1=1e-6*np.maximum(np.abs(dm),np.abs(dl[active]));tol2=1e-6*np.maximum(np.abs(dm),np.abs(dh[active]));order=(dm>=dl[active]-tol1)&(dm<=dh[active]+tol2);valid[active]&=order
  safe=dm<=dlim;lo[active]=np.where(safe,mid,lo[active]);hi[active]=np.where(safe,hi[active],mid);dl[active]=np.where(safe,dm,dl[active]);dh[active]=np.where(safe,dh[active],dm)
 final_d=delay(yy,lo);final_support=ns['support'](yy);eligible=valid&(final_d<=dlim)&(final_support<=slim)
 rec.update({'upper_grid_endpoint_count':int(end.sum()),'bisection_order_reject':int((~valid).sum()),'final_speed_support_fail':int((valid&~eligible).sum()),'eligible_final':int(eligible.sum()),'max_bisect_bracket_width_V':float(np.max((hi-lo)[eligible])) if eligible.any() else None})
 if not eligible.any():
  rec.update({'coarse_pass':0,'fine_pass':0,'both_pass':0,'highres_tested':0,'highres_pass_descriptive':0});out['classes'][name]=rec;continue
 ix=ii[eligible];yy=yy[eligible];vv=lo[eligible];final_d=final_d[eligible]
 rec['min_speed_ps']=float(final_d.min());rec['max_speed_ps']=float(final_d.max());print('SPEED_READY',name,'n',len(yy),'wall',time.monotonic()-t0,flush=True)
 p256=risk(yy,vv,ns['q256']);p1024=risk(yy,vv,ns['q1024']);both=(p256<=delta)&(p1024<=delta);j=int(np.argmin(p1024))
 rec.update({'coarse_pass':int((p256<=delta).sum()),'fine_pass':int((p1024<=delta).sum()),'both_pass':int(both.sum()),'min_p256':float(p256.min()),'min_p1024':float(p1024.min()),'min_p1024_over_delta':float(p1024[j]/delta),'min_p1024_minus_delta':float(p1024[j]-delta),'p256_at_min_p1024':float(p256[j]),'delay_ps_at_min_p1024':float(final_d[j]),'max_256_1024_abs':float(np.max(np.abs(p256-p1024)))})
 if both.any():sel=np.flatnonzero(both);diagmode='all_joint_coarse_fine_passes'
 else:sel=np.argsort(p1024,kind='stable')[:3];diagmode='top3_fine_descriptive_only'
 if args.private_points:
  private_points.extend({'class':name,'index':int(ix[k]),'Vth0':float(vv[k])} for k in sel)
 if not args.skip_highres:
  p4096=risk(yy[sel],vv[sel],ns['norm_sob'](12,271208))
  rec.update({'highres_mode':diagmode,'highres_tested':len(sel),'highres_coarse_values':p256[sel].tolist(),'highres_fine_values':p1024[sel].tolist(),'highres_probabilities':p4096.tolist(),'highres_pass_descriptive':int((p4096<=delta).sum()),'all_three_pass':int(((p256[sel]<=delta)&(p1024[sel]<=delta)&(p4096<=delta)).sum())})
 out['classes'][name]=rec;print('CLASS',name,json.dumps(rec,allow_nan=False),flush=True)
if args.private_points:Path(args.private_points).write_text(json.dumps(private_points,allow_nan=False))
out['wall_seconds']=time.monotonic()-t0
print(json.dumps(out,indent=2,allow_nan=False),flush=True)
