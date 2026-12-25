"""No simulator or model. Observed reported CP arithmetic and fixed input bins."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
KIT=next((HERE.parent.parent/'track1_in'/'extracted').iterdir())
X=['Lg','Tsh','Tis','Tsp','ksp','logN','W']
R=['Rc','Rv','Rx']; C=['Cgc','Cfr','Cis']; OBS='Cgg_vd0_vg0.65'
RAW=R+C+['Cint',OBS]
TOTAL=['Rs','Cside','C_budget','Cgg_observed']
SEED={'n':271410,'p':271411}; BOOT=1024
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rho(x,y):
    a=rankdata(x,axis=0,method='average');b=rankdata(y,axis=0,method='average')
    a-=a.mean(0);b-=b.mean(0)
    sa=np.sqrt(np.sum(a**2,axis=0));sb=np.sqrt(np.sum(b**2,axis=0));assert (sa>0).all() and (sb>0).all()
    return (a/sa).T@(b/sb)
def stats(a,scale=1.):
    a=np.asarray(a)*scale
    q=np.quantile(a,[.05,.5,.95])
    return {'mean':float(a.mean()),'p05':float(q[0]),'median':float(q[1]),'p95':float(q[2])}
def pack(d):
    r=d[R].to_numpy(float);c=d[C].to_numpy(float);ci=d[['Cint']].to_numpy(float)
    b=np.concatenate((ci,2*c),axis=1)
    z=np.column_stack((r.sum(1),c.sum(1),b.sum(1),d[OBS].to_numpy(float)))
    assert np.isfinite(z).all() and (z>0).all()
    return r,c,b,z
def contrast(a,b,z,top,bot,keep=None):
    # a: raw components; b: index of denominator in z
    if keep is None: keep=np.ones(len(z),bool)
    st=top&keep; sb=bot&keep
    assert st.sum()>0 and sb.sum()>0
    means=z[keep,b].mean()
    tot=100*(z[st,b].mean()-z[sb,b].mean())/means
    delta=100*(a[st].mean(0)-a[sb].mean(0))/means
    err=abs(delta.sum()-tot)
    assert err<=1e-10
    return float(tot),delta,err
def one(p):
    file=KIT/'data'/f'device_train_{p}.csv'
    d=pd.read_csv(file,usecols=['design_id','type']+X+RAW)
    assert len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all()
    x=d[X].to_numpy(float);y=d[RAW].to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(y).all() and (y>0).all()
    r,c,b,z=pack(d)
    comps=[r,c,b,z[:,3:4]]
    cn=[R,C,['Cint','2Cgc','2Cfr','2Cis'],['Cgg_observed']]
    shares={}
    for a,t,nn in zip(comps[:3],TOTAL[:3],cn[:3]):
        sh=a/a.sum(1,keepdims=True)
        assert np.allclose(sh.sum(1),1,rtol=0,atol=1e-14)
        shares[t]={name:stats(sh[:,i],100) for i,name in enumerate(nn)}
    corr=rho(x,np.column_stack((y,z)))
    corr_fields=RAW+TOTAL
    mask=43-x[:,X.index('Lg')]-2*x[:,X.index('Tsp')]>=10
    assert mask.sum()=={'n':1184,'p':1179}[p]
    cut=np.quantile(x,[.25,.75],axis=0,method='linear')
    hi=x>=cut[1];lo=x<=cut[0]
    assert not (hi&lo).any()
    out={}
    for j,knob in enumerate(X):
        o={'low_rows':int(lo[:,j].sum()),'high_rows':int(hi[:,j].sum()),
           'legal_low_rows':int((lo[:,j]&mask).sum()),'legal_high_rows':int((hi[:,j]&mask).sum()),
           'signed_Spearman':{nm:float(corr[j,k]) for k,nm in enumerate(corr_fields)},
           'contrasts':{}}
        for k,t in enumerate(TOTAL):
            a,nn=comps[k],cn[k]
            full,delta,e=contrast(a,k,z,hi[:,j],lo[:,j])
            legal,ld,le=contrast(a,k,z,hi[:,j],lo[:,j],mask)
            o['contrasts'][t]={'total_pct':full,'component_pct':dict(zip(nn,map(float,delta))),
                'legal_total_pct':legal,'legal_component_pct':dict(zip(nn,map(float,ld))),
                'max_additivity_abs_pct_point':float(max(e,le))}
        out[knob]=o
    # same row indices and fixed group labels used for all endpoints
    rng=np.random.default_rng(SEED[p]);reps=rng.integers(0,len(x),size=(BOOT,len(x)))
    bs=np.empty((BOOT,len(X),len(TOTAL)))
    for i,ii in enumerate(reps):
        zz=z[ii]; hm=hi[ii]; lm=lo[ii]
        assert hm.sum(0).min()>0 and lm.sum(0).min()>0
        means=zz.mean(0)
        bs[i]=100*((hm.T@zz)/hm.sum(0)[:,None]-(lm.T@zz)/lm.sum(0)[:,None])/means
    reversals=0;material=0;shift=0.
    for j,knob in enumerate(X):
        for k,t in enumerate(TOTAL):
            o=out[knob]['contrasts'][t]
            full=o['total_pct'];legal=o['legal_total_pct']
            o['row_bootstrap_total_pct_quantiles']=np.quantile(bs[:,j,k],[.025,.5,.975]).tolist()
            o['row_bootstrap_sign_agreement']=float((np.sign(bs[:,j,k])==np.sign(full)).mean())
            shift=max(shift,abs(full-legal))
            if abs(full)>=5:
                material+=1
                reversals+=int(np.sign(full)!=np.sign(legal))
    # Budget vs observed endpoint monotone agreement is a descriptive check, neither truth calibration nor exact cap load.
    return {'rows':len(d),'legal_contact_rows':int(mask.sum()),'shares_pct':shares,
      'totals':{nm:stats(z[:,k],1. if k==0 else 1e18) for k,nm in enumerate(TOTAL)},
      'totals_units':{'Rs':'ohm one side','Cside':'aF one side','C_budget':'aF full-inversion raw CP sum','Cgg_observed':'aF supplied endpoint'},
      'observed_over_raw_budget':stats(z[:,3]/z[:,2]),'raw_budget_less_than_obs_count':int((z[:,2]<z[:,3]).sum()),
      'budget_vs_observed_Spearman':float(rho(z[:,2:3],z[:,3:4])[0,0]),
      'knob_results':out,'legal_contact_sensitivity':{'material_total_comparisons':material,'sign_reversals':reversals,'max_abs_total_shift_pct_point':float(shift)}}
def main():
    result={'scope':'reported noisy nominal CP component composition, direct observed Cgg, high/low raw input descriptive quartiles; no simulator or model; no official effect/score',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'seed':SEED,'bootstrap_draws_per_pol':BOOT,'by_pol':{p:one(p) for p in 'np'}}
    out=HERE/'aggregate.json';assert not out.exists()
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for p,b in result['by_pol'].items():
        print(p,'shares means', {t:{s:round(a['mean'],3) for s,a in vv.items()} for t,vv in b['shares_pct'].items()})
        print('Cgg/budget',b['observed_over_raw_budget'],'rho',b['budget_vs_observed_Spearman'],'budget less than observed',b['raw_budget_less_than_obs_count'])
        for k,o in b['knob_results'].items():
            print(k, {t:round(a['total_pct'],4) for t,a in o['contrasts'].items()})
        print('legal',b['legal_contact_sensitivity'])
if __name__=='__main__':main()
