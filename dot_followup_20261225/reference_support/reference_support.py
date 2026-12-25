"""Input-only fixed reference geometry support; not an outcome or safety estimate."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import qmc,norm
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent
KIT=next((HERE.parent.parent/'track1_in'/'extracted').iterdir())
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
AX=('Lg','Tsh','W','Tis')
LOG_IND=[0,1,2,3,4,7]
QUANTS=[0,.25,.5,.75,.9,.99,1]
def stats(x):return [float(z) for z in np.quantile(x,QUANTS)]
def shafile(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fraw(x):
    a=np.array(x,dtype=float,copy=True)
    if not np.all(a[...,LOG_IND]>0):raise ValueError('nonpositive logged input; no clipping')
    a[...,LOG_IND]=np.log(a[...,LOG_IND]);return a
def loo(x):
    d=cdist(x,x);np.fill_diagonal(d,np.inf);u=d.min(1)
    return np.quantile(u,[.5,.9,.99])
def box_exits(a,box):
    out=(a<box[:,0])|(a>box[:,1]);return out
def stencil(q,seed,sig,base):
    v=qmc.Sobol(5,scramble=True,seed=seed).random_base2(q);assert ((v>0)&(v<1)).all()
    z=norm.ppf(v)*np.r_[sig,.012];a=np.repeat(np.array(base)[None,:],len(v),axis=0)
    for j,k in enumerate(AX):a[:,GEO.index(k)]+=z[:,j]
    return a
def analytic_exit(n,p,box,sig):
    ok=1.
    for i,k in enumerate(AX):
        j=GEO.index(k); low=max(box[j,0]-n[j],box[j,0]-p[j]); high=min(box[j,1]-n[j],box[j,1]-p[j])
        ok*=max(0., ndtr(high/sig[i])-ndtr(low/sig[i]))
    return float(1-ok)
def main():
    spec=json.loads((KIT/'data'/'spec.json').read_text())
    box=np.array([spec['bounds'][k]for k in GEO],float);span=np.diff(box,axis=1).ravel();assert (span>0).all()
    g=spec['variation']['global_die_to_die_sigma'];sig=np.array([g[k+'_nm']for k in AX]);assert g['Vth_V']==.012
    ref={**spec['reference_device'],'Vth0':spec['reference_logic']['Vth0']}
    rr={p:np.array([{**ref,'W':spec['reference_logic']['W'+p]}[k] for k in GEO]) for p in 'np'}
    keys=[k for k in GEO if k not in ('Vth0','W')]+['Wn','Wp']
    dims=np.array([spec['bounds']['W' if k in ('Wn','Wp')else k]for k in keys]);shape=qmc.scale(qmc.Sobol(len(keys),scramble=True,seed=271204).random_base2(7),dims[:,0],dims[:,1])
    # Exact kit process_ok (given geometry only): import strictly formula, not model.
    import sys
    sys.path.insert(0,str(KIT));from mbcfet_kit.compact import process_ok
    shape=shape[process_ok({k:shape[:,i]for i,k in enumerate(keys)if k not in ('Wn','Wp')})];assert len(shape)==125
    pts=json.loads((HERE.parent/'rare'/'private_points.json').read_text());assert len(pts)==6
    old={p:[]for p in 'np'}
    for pt in pts:
        d={k:shape[pt['index'],i]for i,k in enumerate(keys)};d['Vth0']=pt['Vth0']
        for p in 'np':old[p].append(np.array([{**d,'W':d['W'+p]}[k]for k in GEO]))
    out={'scope':'Input-only nominal TRAIN geometry and fixed model-query stencil; descriptive proximity, not coverage guarantee or circuit label','polarities':{},'both':{},'qspec':QUANTS}
    combined={}
    for p in 'np':
        f=KIT/'data'/f'device_train_{p}.csv';d=pd.read_csv(f,usecols=GEO);assert len(d)==1200 and not d.duplicated().any()
        X=d[GEO].to_numpy();emp=np.stack([X.min(0),X.max(0)],1)
        XX=(X-box[:,0])/span;A=fraw(X);mean=A.mean(0);sd=A.std(0);assert (sd>0).all()
        S=(A-mean)/sd;ln=loo(XX);ls=loo(S);assert (ln>0).all()and(ls>0).all()
        def measure(a):
            raw=(a-box[:,0])/span;q=(fraw(a)-mean)/sd;dn=cdist(raw,XX).min(1);ds=cdist(q,S).min(1)
            exs=box_exits(a,box);exe=box_exits(a,emp)
            return {'rows':len(a),'exact_matches':int((dn==0).sum()),'spec_exit':int(exs.any(1).sum()),'empirical_exit':int(exe.any(1).sum()),
              'spec_exit_by_axis':{k:int(v)for k,v in zip(GEO,exs.sum(0))},'empirical_exit_by_axis':{k:int(v)for k,v in zip(GEO,exe.sum(0))},
              'normalized_NN_quants':stats(dn),'standardized_NN_quants':stats(ds),
              'normalized_within_radius_025_count':int((dn<=.25).sum()),'normalized_within_loo_q90_count':int((dn<=ln[1]).sum()),
              'standardized_within_loo_q90_count':int((ds<=ls[1]).sum()),'standardized_within_loo_q99_count':int((ds<=ls[2]).sum())},(exs.any(1),exe.any(1),dn<=ln[1],ds<=ls[1],ds<=ls[2])
        x=rr[p];xrow=x[None,:];nominal,m=measure(xrow)
        # No individual neighboring row, only nominal reference's own relative position and CDF.
        nominal.update(spec_position_fractions={k:float(v)for k,v in zip(GEO,(x-box[:,0])/span)},
            empirical_cdf={k:float(v)for k,v in zip(GEO,(X<=x).mean(0))},
            empirical_gap_over_spec_span={k:float(v)for k,v in zip(GEO,np.maximum(np.maximum(emp[:,0]-x,x-emp[:,1]),0)/span)},
            neighbors_within_025=int((cdist((xrow-box[:,0])/span,XX)<=.25).sum()),
            neighbors_within_standardized_loo_q90=int((cdist((fraw(xrow)-mean)/sd,S)<=ls[1]).sum()))
        oldnom,_=measure(np.array(old[p]));st={}
        for q,seed in ((10,271207),(12,271208)):
            a=stencil(q,seed,sig,x);s,flags=measure(a);combined.setdefault(str(2**q),{})[p]=flags;st[str(2**q)]={'reference':s,'old_candidate_aggregate':{}}
            # For earlier six shapes report ranges of fractions across points, no coordinates.
            oldst=[measure(stencil(q,seed,sig,y))[0]for y in old[p]]
            for k in ('spec_exit','empirical_exit','normalized_within_loo_q90_count','standardized_within_loo_q90_count','standardized_within_loo_q99_count'):
                z=np.array([m[k]/(2**q)for m in oldst]);st[str(2**q)]['old_candidate_aggregate'][k+'_fraction_min_median_max']=[float(v)for v in (z.min(),np.median(z),z.max())]
            for k in ('standardized_NN_quants','normalized_NN_quants'):
                z=np.array([m[k][2]for m in oldst]);st[str(2**q)]['old_candidate_aggregate'][k+'_median_min_median_max']=[float(v)for v in (z.min(),np.median(z),z.max())]
        out['polarities'][p]={'train_rows':len(d),'LOO_q50_q90_q99_normalized':ln.tolist(),'LOO_q50_q90_q99_standardized':ls.tolist(),
          'nominal_reference':nominal,'old_candidate_nominal_aggregate':oldnom,'stencil':st}
    for n,z in combined.items():
        a,b=z['n'],z['p'];out['both'][n]={'nodes':int(n),'spec_exit_either':int((a[0]|b[0]).sum()),'empirical_exit_either':int((a[1]|b[1]).sum()),'normalized_loo_q90_both':int((a[2]&b[2]).sum()),'standardized_loo_q90_both':int((a[3]&b[3]).sum()),'standardized_loo_q99_both':int((a[4]&b[4]).sum())}
    out['analytic_reference_spec_box_exit']=analytic_exit(rr['n'],rr['p'],box,sig)
    aa=np.array([analytic_exit(n,p,box,sig)for n,p in zip(old['n'],old['p'])]);out['analytic_old_spec_box_exit_min_median_max']=[float(v)for v in (aa.min(),np.median(aa),aa.max())]
    out['no_labels_read']=True
    out['source_sha256']=shafile(Path(__file__));out['lock_sha256']=shafile(HERE/'LOCK.md')
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for p,v in out['polarities'].items():
        print(p, v['LOO_q50_q90_q99_standardized'],v['nominal_reference']['standardized_NN_quants'][0],v['stencil']['4096'])
    print('combined',out['both'],'analytic',out['analytic_reference_spec_box_exit'],out['analytic_old_spec_box_exit_min_median_max'])
if __name__=='__main__':main()
