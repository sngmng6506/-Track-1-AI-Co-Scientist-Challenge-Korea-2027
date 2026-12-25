"""Fixed direct-curve kernel competitor, frozen development views only.

No hidden/test labels or geometry accessed. No CP inference/circuit claims for
the direct competitor; no original model adoption or candidate selection.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('pilot','recovered','bounded','frontier')]
import root_pilot as r,cubic_pilot as c
from ioff_inverse_pilot import invert_vt
from smooth_interval import bounds,encode,decode_smooth
from frontier_audit import outcome,aggregate
from mbcfet_kit.compact import ids,VDD,process_ok
VIEWS=('lowW','joint','random','highW','opposite_joint')
MODELS=('recovered_cubic','B','direct_cubic_trend','residual_RBF')
ZERO=[28,36]
INFORMATIVE=np.r_[0:28,29:36,37:58]
POSITIVE=np.r_[29:36,37:58]
ALPHA=.1
LAMBDA=.001
def need(flag,msg):
    if not bool(flag):raise RuntimeError(msg)

def masks(d):
    m={v:r.split(d,v) for v in VIEWS[:3]}
    m['highW']=(d.W>=d.W.quantile(.8)).to_numpy()
    m['opposite_joint']=((d.Lg>=d.Lg.quantile(.7))&(d.Tsh<=d.Tsh.quantile(.3))).to_numpy()
    return m

def features(tr,te):
    s=StandardScaler().fit(r.feature_raw(tr));z=s.transform(r.feature_raw(tr));zh=s.transform(r.feature_raw(te))
    p3=PolynomialFeatures(3,include_bias=False).fit(z);sp=StandardScaler().fit(p3.transform(z))
    return z,zh,sp.transform(p3.transform(z)),sp.transform(p3.transform(zh))

def carrier(tr,te,cols,X,Xh):
    z,_=c.recover(tr,cols)
    sh=r.shares(tr);rz=z-c.offset(tr,True);sz=StandardScaler().fit(rz)
    mdl=Ridge(alpha=ALPHA).fit(X,sz.transform(rz))
    base=sz.inverse_transform(mdl.predict(Xh))+c.offset(te,True)
    ca=r.forward(base,te.W.to_numpy(),sh)
    cp_train=r.decode(z,tr.W.to_numpy(),sh);cp_held=r.decode(base,te.W.to_numpy(),sh)
    y=tr[cols[14]].to_numpy();L,H=bounds(cp_train,ids,VDD)
    l=encode(y,L,H);sy=StandardScaler().fit(l[:,None]);head=Ridge(alpha=ALPHA).fit(X,sy.transform(l[:,None]))
    latent=sy.inverse_transform(head.predict(Xh).reshape(-1,1)).ravel()
    ynew=decode_smooth(latent,*bounds(cp_held,ids,VDD))
    new,di=invert_vt(base,te.W.to_numpy(),sh,ynew)
    need(new is not None and di['other6_bitwise_equal'],'B inverse held failed')
    cb=r.forward(new,te.W.to_numpy(),sh)
    # Old scoring is the exact same per_errors function; physical CP validity
    # remains distinct from positivity of direct curves.
    for z0 in (base,new):
        cp=r.decode(z0,te.W.to_numpy(),sh)
        need(all(np.isfinite(cp[k]).all() and np.all(cp[k]>0) for k in r.CP_KEYS),'invalid carrier CP')
        need(np.all(cp['n']>=1),'invalid carrier ideality')
    return ca,cb

def to_log_targets(y):
    need(y.shape[1]==58 and np.isfinite(y).all(),'bad observed target')
    need(np.all(y[:,ZERO]==0.) and np.all(y[:,POSITIVE]>0.),'positive/zero observed target contract')
    t=y[:,INFORMATIVE].copy();t[:,28:]=np.log10(t[:,28:])
    return t

def from_log_targets(t):
    need(t.shape[1]==56 and np.isfinite(t).all(),'bad predicted target')
    y=np.zeros((len(t),58),dtype=float)
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        y[:,INFORMATIVE]=np.column_stack([t[:,:28],10.**t[:,28:]])
    return y

def direct_kernel(tr,cols,z,zh,X,Xh):
    sy=StandardScaler().fit(to_log_targets(tr[cols].to_numpy(float)))
    t=sy.transform(to_log_targets(tr[cols].to_numpy(float)))
    trend=Ridge(alpha=ALPHA).fit(X,t);pred=trend.predict(Xh)
    e=t-trend.predict(X)
    distances=pdist(z,'euclidean');pos=distances[distances>0]
    need(len(pos)>0 and np.isfinite(pos).all(),'invalid train pairwise distances')
    ell=float(np.median(pos))
    K=np.exp(-cdist(z,z,'sqeuclidean')/(2*ell*ell))
    H=np.exp(-cdist(zh,z,'sqeuclidean')/(2*ell*ell))
    K.flat[::len(K)+1]+=LAMBDA
    sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True)
    correction=H@sol
    return from_log_targets(sy.inverse_transform(pred)),from_log_targets(sy.inverse_transform(pred+correction)),{
        'ell':ell,'lambda':LAMBDA,'alpha':ALPHA,
        'train_residual_rms_standardized':float(np.sqrt(np.mean(e**2))),
        'held_correction_rms_standardized':float(np.sqrt(np.mean(correction**2))),
        'normal_resid_max':float(np.max(np.abs(K@sol-e)))
    }

def compatibility(f):
    finite=np.isfinite(f).all(axis=1)
    structure=(f[:,ZERO]==0).all(axis=1)&(f[:,POSITIVE]>0).all(axis=1)
    need(np.all(finite&structure),'nonfinite/nonpositive curve predictions; STOP no censoring or clipping')
    tol=1e-10
    lg=np.log10(f[:,POSITIVE]);d0=lg[:,:7];d1=lg[:,7:14];cv=lg[:,14:]
    viol={}
    def count(k,d):viol[k]=int(np.any(d < -tol,axis=1).sum())
    count('IdVg_lowVd_decrease',np.diff(f[:,:14],axis=1))
    count('IdVg_highVd_decrease',np.diff(f[:,14:28],axis=1))
    count('IdVd_halfVg_decrease',np.diff(d0,axis=1))
    count('IdVd_fullVg_decrease',np.diff(d1,axis=1))
    count('CggVg_decrease',np.diff(cv,axis=1))
    count('IdVg_crossVd_inverted',f[:,14:28]-f[:,:14])
    count('IdVd_crossVg_inverted',d1-d0)
    # 43 and 27 denote identical device bias (Vg=Vd=VDD).
    mismatch=np.abs(np.log10(f[:,43])-f[:,27])
    return {'curve_invalid':int((~(finite&structure)).sum()),'negative_increment_rows':viol,
            'same_bias_endpoint_max_abs_decades':float(mismatch.max()),
            'same_bias_endpoint_mean_abs_decades':float(mismatch.mean()),
            'same_bias_endpoint_gt_1e-8_rows':int(np.sum(mismatch>1e-8))}

def summarize(tr,te,cols,f):
    q=r.per_errors(te[cols].to_numpy(float),f);n=len(te)
    u={'IV':float(q[0].mean()),'CV':float(q[1].mean()),'composite':float(q[2].mean()),
       'p95_Ioff':float(np.quantile(q[3],.95)),'rows':n,'compatibility':compatibility(f)}
    proc=process_ok({k:te[k].to_numpy() for k in r.GEO});pc=int(proc.sum())
    ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();pi=10.**f[:,27];pl=10.**f[:,14]
    need(pc>0 and np.isfinite(pi).all() and np.all(pi>0) and np.isfinite(pl).all() and np.all(pl>0),'invalid decision inputs')
    caps=np.quantile(tr.Ioff,np.arange(1,10)/10);lo,hi=np.log10(caps[[0,-1]])
    br=np.unique(np.r_[lo,hi,np.log10(tl[proc]),np.log10(pl[proc])]);br=br[(br>=lo)&(br<=hi)]
    u['frontier']={'grid':aggregate([outcome(t,ti,tl,pi,pl,proc) for t in caps],np.ones(9),pc),
                   'continuum':aggregate([outcome(10**t,ti,tl,pi,pl,proc) for t in (br[1:]+br[:-1])/2],np.diff(br),pc)}
    return u,q

def old_fingerprint(label,arm,new):
    pol,view=label.split('_',1)
    if view in VIEWS[:3]:
        path=HERE.parent/'bounded'/f'smooth_{pol}'/'metrics.json'
        if not path.exists():return None
        old=json.loads(path.read_text())[view]['candidate'] if arm=='B' else json.loads((HERE.parent/'recovered'/f'ioff_inverse_results_{pol}'/'metrics.json').read_text())[view]['anchor']
    else:
        path=HERE.parent/'bounded'/'additional_views_aggregate.json'
        if not path.exists():return None
        old=json.loads(path.read_text())[label]['metrics']['B' if arm=='B' else 'anchor']
    diff=max(abs(new[k]-old[k]) for k in ('IV','CV','composite','p95_Ioff'))
    need(diff<1e-10,'old carrier fingerprint mismatch: '+label+' '+arm)
    return diff

def pooled(cells,keys,all_q,model):
    rows=[cells[k]['models'][model] for k in keys]
    ans={'memberships':sum(x['rows'] for x in rows)}
    ans['equal_view_curve']={k:float(np.mean([x[k] for x in rows])) for k in ('IV','CV','composite','p95_Ioff')}
    qq=[np.concatenate([all_q[(k,model)][j] for k in keys]) for j in range(4)]
    ans['pooled_memberships_curve']={'IV':float(qq[0].mean()),'CV':float(qq[1].mean()),'composite':float(qq[2].mean()),'p95_Ioff':float(np.quantile(qq[3],.95))}
    for mode in ('grid','continuum'):
        xx=[v['frontier'][mode] for v in rows]
        zz={key:float(np.mean([x[key] for x in xx])) for key in xx[0] if key!='conditional_regret'}
        zz['conditional_regret']=zz['regret_mass']/zz['safe_mass'] if zz['safe_mass']>0 else None
        ans['equal_view_'+mode]=zz
    ans['compatibility']={'invalid_memberships':sum(x['compatibility']['curve_invalid'] for x in rows),
                          'decrease_memberships':{k:sum(x['compatibility']['negative_increment_rows'][k] for x in rows) for k in rows[0]['compatibility']['negative_increment_rows']},
                          'endpoint_max_abs_decades':max(x['compatibility']['same_bias_endpoint_max_abs_decades'] for x in rows),
                          'endpoint_gt_1e-8_memberships':sum(x['compatibility']['same_bias_endpoint_gt_1e-8_rows'] for x in rows)}
    return ans

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE/'artifacts'/'kernel_competitor.json');args=a.parse_args()
    t=time.perf_counter();cells={};all_q={};fingerprints={}
    for pol in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{pol}.csv')
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','input contract mismatch')
        for view,h in masks(d).items():
            label=f'{pol}_{view}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(set(tr.design_id).isdisjoint(te.design_id),'split leak')
            z,zh,X,Xh=features(tr,te)
            fa,fb=carrier(tr,te,cols,X,Xh);ft,fk,diagnostic=direct_kernel(tr,cols,z,zh,X,Xh)
            cr={'train':len(tr),'held':len(te),'kernel_diagnostic':diagnostic,'models':{}}
            for model,f in zip(MODELS,(fa,fb,ft,fk)):
                cr['models'][model],all_q[(label,model)]=summarize(tr,te,cols,f)
                if model in ('recovered_cubic','B'):
                    fingerprints[label+'/'+model]=old_fingerprint(label,model,cr['models'][model])
            cells[label]=cr
            print(label,diagnostic['ell'],{m:round(cr['models'][m]['composite'],9) for m in MODELS},flush=True)
    keys=list(cells);first=[k for k in keys if k.split('_',1)[1] in VIEWS[:3]];extra=[k for k in keys if k not in first]
    groups={'all10':keys,'original6':first,'additional4':extra}
    result={'purpose':'fixed development-view direct-curve comparison; no hidden inputs/labels, CP inference or contest submission',
            'lock_sha256':hashlib.sha256((HERE/'KERNEL_COMPETITOR_LOCK.md').read_bytes()).hexdigest(),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'curve_fingerprints_max_abs':fingerprints,'cells':cells,
            'aggregate':{g:{m:pooled(cells,k,all_q,m) for m in MODELS} for g,k in groups.items()},
            'elapsed_seconds':time.perf_counter()-t}
    need(result['aggregate']['all10']['B']['memberships']==1873,'held membership count differs')
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result['aggregate']['all10'],indent=2),flush=True)
if __name__=='__main__':main()
