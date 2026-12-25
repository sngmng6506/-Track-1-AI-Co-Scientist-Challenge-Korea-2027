"""Frozen local speed-restored risk descent. Private points only, aggregates emitted."""
import sys,types,time,hashlib,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
import smooth_leakage_circuit_model as sm
from fast_intrinsic_inverse import intrinsic_inverse
t0=time.monotonic();adapter=sm.fit_model('kit_area');exact=sm.invert_cp
shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:adapter;real=sys.modules['circuit_model'];sys.modules['circuit_model']=shim
src=(P/'conditional_logic.py').read_bytes();ns={'__name__':'local_descent','__file__':str(P/'conditional_logic.py')}
try:exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
finally:sys.modules['circuit_model']=real
keys=ns['keys'];c=ns['c'];bounds=ns['bounds'];low=bounds[:,0];width=bounds[:,1]-low;d=len(keys);classes={'A':(.75,6.60),'B':(.35,6.85)}
shape=ns['qmc'].scale(ns['qmc'].Sobol(d,scramble=True,seed=271204).random_base2(7),low,bounds[:,1]);shape=shape[c.process_ok({k:shape[:,i] for i,k in enumerate(keys) if k not in ('Wn','Wp')})];assert len(shape)==125
points=json.loads((P.parent/'rare'/'private_points.json').read_text());assert len(points)==6 and sum(p['class']=='A' for p in points)==3 and len({(p['class'],p['index']) for p in points})==6
x=np.vstack([shape[p['index']] for p in points]);v=np.array([p['Vth0'] for p in points]);cls=np.array([p['class'] for p in points]);slim=np.array([classes[k][0] for k in cls]);dlim=np.array([classes[k][1] for k in cls]);grid=np.linspace(.25,.5,17);delay=ns['delay'];risk=ns['risk'];support=ns['support'];delta=ns['delta'];assert delta==.001090908 and ns['leakcap']==3e-9/1.35
def legal(xx,ss):
    return ((xx>=low)&(xx<=bounds[:,1])).all(1)&c.process_ok({k:xx[:,i] for i,k in enumerate(keys) if k not in ('Wn','Wp')})&(support(xx)<=ss)
def restore(xx,ss,dd):
    n=len(xx);out=np.full(n,np.nan);why=np.full(n,'geometry/support',dtype=object);i=np.flatnonzero(legal(xx,ss))
    if not len(i):return out,why
    yy=xx[i];D=np.array([delay(yy,np.full(len(i),z)) for z in grid]).T
    mono=ns['monotonic'](D,False);g=mono&(D[:,0]<=dd[i]);why[i[~mono]]='delay nonmonotone';why[i[mono&~g]]='low-Vth speed';i=i[g];D=D[g];yy=yy[g];n=len(i)
    if not n:return out,why
    dl=dd[i];last=np.max(np.where(D<=dl[:,None],np.arange(17)[None,:],-1),axis=1);assert (last>=0).all();end=last==16
    lo=grid[last].copy();hi=grid[np.minimum(last+1,16)].copy();fl=D[np.arange(n),last].copy();fh=D[np.arange(n),np.minimum(last+1,16)].copy()
    active=np.flatnonzero(~end);valid=np.ones(n,bool)
    for _ in range(16):
        if not len(active):break
        mid=(lo[active]+hi[active])/2;fm=delay(yy[active],mid)
        e1=1e-6*np.maximum(np.abs(fm),np.abs(fl[active]));e2=1e-6*np.maximum(np.abs(fm),np.abs(fh[active]));valid[active]&=(fm>=fl[active]-e1)&(fm<=fh[active]+e2)
        safe=fm<=dl[active];lo[active]=np.where(safe,mid,lo[active]);hi[active]=np.where(safe,hi[active],mid);fl[active]=np.where(safe,fm,fl[active]);fh[active]=np.where(safe,fh[active],fm)
    final=valid&(delay(yy,lo)<=dl)&legal(yy,ss[i]);why[i[~valid]]='midpoint order';why[i[valid&~final]]='final speed/support';out[i[final]]=lo[final];why[i[final]]='OK'
    return out,why
def checksums():
    return {k:hashlib.sha256((P/k).read_bytes()).hexdigest() for k in ['conditional_logic.py','smooth_leakage_circuit_model.py','fast_intrinsic_inverse.py']}
results={'status':'HOLD','sha256':checksums(),'keys':keys,'classes':{}}
try:
    assert legal(x,slim).all() and (delay(x,v)<=dlim).all();sm.invert_cp=intrinsic_inverse
    base=risk(x,v,ns['q256']);assert np.isfinite(base).all() and (base>0).all()
    xa=np.repeat(x,d*2,axis=0).reshape(len(x),d,2,d)
    for j in range(d):xa[:,j,0,j]-=.01*width[j];xa[:,j,1,j]+=.01*width[j]
    flat=xa.reshape(-1,d);ss=np.repeat(slim,d*2);ds=np.repeat(dlim,d*2);both=legal(flat,ss).reshape(len(x),d,2).all(2)
    use=np.repeat(both.ravel(),2);vi=np.full(len(flat),np.nan);why=np.full(len(flat),'pair geometry/support',dtype=object);vi[use],why[use]=restore(flat[use],ss[use],ds[use])
    both2=np.isfinite(vi.reshape(len(x),d,2)).all(2);use2=np.repeat(both2.ravel(),2);rf=np.full(len(flat),np.nan);rf[use2]=risk(flat[use2],vi[use2],ns['q256'])
    rr=rf.reshape(len(x),d,2);ok=both2&(np.isfinite(rr)&(rr>0)).all(2);grad=np.zeros((len(x),d));grad[ok]=(np.log(rr[:,:,1][ok])-np.log(rr[:,:,0][ok]))/.02
    norm=np.linalg.norm(grad,axis=1);direction=np.divide(-grad,norm[:,None],out=np.zeros_like(grad),where=norm[:,None]>0)
    step=np.array([.03,.06]);px=(x[:,None,:]+direction[:,None,:]*width[None,None,:]*step[None,:,None]).reshape(-1,d);ps=np.repeat(slim,2);pd=np.repeat(dlim,2)
    pv,pwhy=restore(px,ps,pd);usable=np.isfinite(pv)&np.repeat(norm>0,2);pr=np.full(len(px),np.nan);pr[usable]=risk(px[usable],pv[usable],ns['q256']);pr=pr.reshape(len(x),2);rc=1-pr/base[:,None]
    can=usable.reshape(len(x),2)&np.isfinite(pr)&(rc>=.30);j=np.argmin(np.where(can,pr,np.inf),axis=1);select=can.any(1);ii=np.flatnonzero(select);sel=2*ii+j[ii];sm.invert_cp=exact;detail=[]
    if len(ii):
        ev,ewhy=restore(px[sel],ps[sel],pd[sel]);good=np.isfinite(ev)
        for k,i in enumerate(ii):
            rec={'class':str(cls[i]),'step':float(step[j[i]]),'fast_coarse_improvement':float(rc[i,j[i]]),'exact_restore':str(ewhy[k])}
            if good[k]:
                bx=np.stack([x[i],px[sel[k]]]);bv=np.array([v[i],ev[k]]);exact_d=delay(bx,bv);exact_s=support(bx)
                e256=risk(bx,bv,ns['q256']);e1024=risk(bx,bv,ns['q1024']);e4096=risk(bx,bv,ns['norm_sob'](12,271208));allp=np.vstack([e256,e1024,e4096])
                rec.update({'exact_Vth_abs_fast_difference_V':float(abs(ev[k]-pv[sel[k]])),'exact_risk_base':allp[:,0].tolist(),'exact_risk_proposal':allp[:,1].tolist(),'exact_relative_improvements':(1-allp[:,1]/allp[:,0]).tolist() if (allp[:,0]>0).all() else None,'exact_delay_ps':exact_d.tolist(),'support_pass':bool((exact_s<=slim[i]).all()),'speed_pass':bool((exact_d<=dlim[i]).all()),'exact_fine_both_pass':bool((allp[1:,1]<=delta).all()),'all_three_including_coarse_pass':bool((allp[:,1]<=delta).all())})
            detail.append(rec);print('FINALIST',json.dumps(rec,allow_nan=False),flush=True)
    for k in classes:
        m=cls==k;vals=rc[m];axis=grad[m];axisok=ok[m]
        results['classes'][k]={'bases':int(m.sum()),'geometry_pairs':int(both[m].sum()),'speed_pairs':int(both2[m].sum()),'usable_axes':int(axisok.sum()),'usable_axis_positive_gradient':{name:int(((axis[:,l]>0)&axisok[:,l]).sum()) for l,name in enumerate(keys)},'usable_axis_negative_gradient':{name:int(((axis[:,l]<0)&axisok[:,l]).sum()) for l,name in enumerate(keys)},'usable_axis_mean_abs_gradient':{name:float(np.abs(axis[:,l][axisok[:,l]]).mean()) if axisok[:,l].any() else None for l,name in enumerate(keys)},'nonzero_directions':int((norm[m]>0).sum()),'coarse_base_risk_range':[float(base[m].min()),float(base[m].max())],'eligible_proposals':int(usable.reshape(-1,2)[m].sum()),'proposal_guard_counts':{s:int((pwhy.reshape(-1,2)[m]==s).sum()) for s in sorted(set(pwhy.tolist()))},'finite_coarse_risk_min':float(np.nanmin(pr[m])) if np.isfinite(pr[m]).any() else None,'best_coarse_improvement':float(np.nanmax(vals)) if np.isfinite(vals).any() else None,'coarse_30pct_passes':int(can[m].sum()),'selected_bases':int(select[m].sum()),'exact_fine_both_passes':sum(t.get('exact_fine_both_pass',False) and t.get('speed_pass',False) and t.get('support_pass',False) for t in detail if t['class']==k)}
    results.update({'status':'COMPLETE','selected_count':len(ii),'exact_finalists':detail,'wall_s':time.monotonic()-t0})
except Exception as e:results.update({'status':'HOLD','failure':str(e),'wall_s':time.monotonic()-t0});print('HOLD',repr(e),flush=True)
finally:sm.invert_cp=exact
print('AGGREGATE',json.dumps(results,allow_nan=False),flush=True)
(P.parent/'local_direction'/'local_descent_aggregate.json').write_text(json.dumps(results,allow_nan=False,indent=2))
