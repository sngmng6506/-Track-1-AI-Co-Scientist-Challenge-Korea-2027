"""Locked direct curve regression vs physical anchor/B; aggregate-only TRAIN holdouts."""
import os,sys,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P/'practical'))
from smooth_leakage_circuit_model import invert_cp
from circuit_model import KIT,GEO,feature_raw,recover,offset,shares,forward,VDD,ids,per_errors
sys.path.insert(0,str(P/'bounded'))
from smooth_interval import encode,bounds,decode_smooth
from root_pilot import decode,split,IVD
from mbcfet_kit import process_ok
POS=np.r_[IVD,44:58];USED=np.r_[0:28,POS]
VIEWS=('lowW','joint','random','highW','opposite_joint','lowVth','highVth')
def direct(X,Xh,y):
    assert np.isfinite(y).all() and np.all(y[:,POS]>0) and np.all(y[:,[28,36]]==0.)
    t=y[:,USED].copy();t[:,28:]=np.log10(t[:,28:]);sy=StandardScaler().fit(t);m=Ridge(alpha=.1).fit(X,sy.transform(t));h=sy.inverse_transform(m.predict(Xh));out=np.zeros((len(Xh),58));out[:,:28]=h[:,:28];out[:,POS]=10**h[:,28:];return out
def predict(tr,te,cols):
    s=StandardScaler().fit(feature_raw(tr));p=PolynomialFeatures(3,include_bias=False).fit(s.transform(feature_raw(tr)));t=StandardScaler().fit(p.transform(s.transform(feature_raw(tr))));f=lambda d:t.transform(p.transform(s.transform(feature_raw(d))))
    X=f(tr);Xh=f(te);y=tr[cols].to_numpy();W=te.W.to_numpy();dp=direct(X,Xh,y);z,_=recover(tr,cols);sh=shares(tr);q=z-offset(tr,True)
    sz=StandardScaler().fit(q);m=Ridge(alpha=.1).fit(X,sz.transform(q));anchor=sz.inverse_transform(m.predict(Xh))+offset(te,True);a=decode(anchor,W,sh)
    L,H=bounds(decode(z,tr.W.to_numpy(),sh),ids,VDD);latent=encode(y[:,14],L,H);sl=StandardScaler().fit(latent[:,None]);ml=Ridge(alpha=.1).fit(X,sl.transform(latent[:,None]));ht=decode_smooth(sl.inverse_transform(ml.predict(Xh).reshape(-1,1)).ravel(),*bounds(a,ids,VDD));vt,e=invert_cp(a,ht);b=anchor.copy();b[:,0]=np.log(vt);assert np.array_equal(b[:,1:],anchor[:,1:])
    return {'anchor':forward(anchor,W,sh),'B':forward(b,W,sh),'direct':dp},e
def curve(y,f):
    errs=per_errors(y,f);good=np.isfinite(f).all(1)&(f[:,28]==0)&(f[:,36]==0)&np.all(f[:,POS]>0,axis=1)
    if not good.all():raise ValueError('invalid predicted curve; no clipping')
    slices=((0,14),(14,28),(28,36),(36,44),(44,58));bad=np.column_stack([np.any(np.diff(f[:,i:j],axis=1)<0,axis=1) for i,j in slices]);cross=np.any(f[:,14:28]<f[:,:14],axis=1)
    return dict(IV=float(errs[0].mean()),CV=float(errs[1].mean()),composite=float(errs[2].mean()),p95_Ioff=float(np.quantile(errs[3],.95)),rows=len(f),invalid=int(np.sum(~good)),any_nonmonotonic=int(np.sum(bad.any(axis=1))),by_curve_nonmonotonic=bad.sum(axis=0).tolist(),high_drain_below_low_drain=int(cross.sum()),shared_ion_log_max=float(np.max(abs(np.log10(f[:,43])-f[:,27]))),CV_negative_step_max_relative=float(np.max(np.maximum(0.,-np.diff(f[:,44:58],axis=1)/f[:,44:57]))),CV_negative_step_row_gt_0p1pct=int(np.sum(np.any(-np.diff(f[:,44:58],axis=1)/f[:,44:57]>.001,axis=1))))
def list_outcome(cap,truth_i,truth_l,pred_i,pred_l,proc,k):
    tf=proc&(truth_l<=cap);pf=proc&(pred_l<=cap);order=np.argsort(-pred_i,kind='stable');ids=order[pf[order]][:k];chosen=len(ids)>0;exists=bool(tf.any());n=len(ids);safe=int(tf[ids].sum());regret=0.;hit=False
    if safe:
        oracle_i=float(truth_i[tf].max());best=float(truth_i[ids[tf[ids]]].max());regret=float((oracle_i-best)/oracle_i);hit=regret<=0
    return dict(any_safe=float(safe>0),all_safe_nonempty=float(chosen and safe==n),any_false=float(safe<n),num_false=float(n-safe),num_selected=float(n),oracle_in_list=float(hit),missed_feasible=float(exists and safe==0),empty_despite_feasible=float(exists and not chosen),correct_abstain=float(not exists and not chosen),safe_regret_mass=regret,oracle_exists=float(exists))
def aggregate(A,w):
    w=np.asarray(w,float);w/=w.sum();out={k:float(np.sum(w*np.asarray([r[k] for r in A]))) for k in A[0]};out['conditional_regret']=out['safe_regret_mass']/out['any_safe'] if out['any_safe']>0 else None;out['false_selected_member_fraction']=out['num_false']/out['num_selected'] if out['num_selected']>0 else None;return out
def top(tr,te,f):
    trueI=te.Ion.to_numpy();trueL=te.Ioff.to_numpy();pi=10**f[:,27];pl=10**f[:,14];proc=process_ok({k:te[k].to_numpy() for k in GEO});caps=np.quantile(tr.Ioff,np.arange(1,10)/10);lo,hi=np.log10(caps[[0,-1]])
    b=np.unique(np.r_[lo,hi,np.log10(trueL[proc]),np.log10(pl[proc])]);b=b[(b>=lo)&(b<=hi)];cont=10**((b[1:]+b[:-1])/2);assert len(b)>1 and proc.any()
    return {str(k):{'grid':aggregate([list_outcome(t,trueI,trueL,pi,pl,proc,k) for t in caps],np.ones(len(caps))),'continuum':aggregate([list_outcome(t,trueI,trueL,pi,pl,proc,k) for t in cont],np.diff(b))} for k in (1,5)}
def mask(d,v):
    if v=='lowVth':return (d.Vth0<=d.Vth0.quantile(.2)).to_numpy()
    if v=='highVth':return (d.Vth0>=d.Vth0.quantile(.8)).to_numpy()
    if v=='highW':return (d.W>=d.W.quantile(.8)).to_numpy()
    if v=='opposite_joint':return ((d.Lg>=d.Lg.quantile(.7))&(d.Tsh<=d.Tsh.quantile(.3))).to_numpy()
    return split(d,v)
def main():
    R={}
    for pol in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(d)==1200 and len(cols)==58 and d.design_id.is_unique
        for v in VIEWS:
            m=mask(d,v);tr=d.loc[~m].copy();te=d.loc[m].sort_values('design_id').copy();assert set(tr.design_id).isdisjoint(te.design_id) and not set(map(tuple,tr[GEO].to_numpy()))&set(map(tuple,te[GEO].to_numpy()))
            out,e=predict(tr,te,cols);y=te[cols].to_numpy();cell={'train':len(tr),'held':len(te),'inverse_error':e,'truth_curves':curve(y,y),'arms':{}}
            for arm,pred in out.items():cell['arms'][arm]={'curve':curve(y,pred),'top':top(tr,te,pred)}
            R[pol+'_'+v]=cell;print('CELL',pol,v,json.dumps({a:x['curve'] for a,x in cell['arms'].items()}),flush=True)
    subsets={'aligned10':{k:v for k,v in R.items() if not k.endswith(('highW','opposite_joint'))},'additional_W_opposite4':{k:v for k,v in R.items() if k.endswith(('highW','opposite_joint'))},'common6':{k:v for k,v in R.items() if k.split('_',1)[1] in ('lowW','joint','random')},'original_W_opposite10':{k:v for k,v in R.items() if not k.endswith(('lowVth','highVth'))}}
    print(json.dumps(dict(summaries={k:summarize(v) for k,v in subsets.items()}),indent=2,allow_nan=False))
def summarize(R):
    S={'cells':len(R),'held_memberships':sum(c['held'] for c in R.values()),'arms':{}}
    for arm in ('anchor','B','direct'):
        t=[c['arms'][arm] for c in R.values()];C=[v['curve'] for v in t];cs={k:float(np.mean([c[k] for c in C])) for k in ('IV','CV','composite','p95_Ioff')};cs.update({k:int(sum(c[k] for c in C)) for k in ('rows','invalid','any_nonmonotonic','high_drain_below_low_drain')});cs['by_curve_nonmonotonic']=np.sum([c['by_curve_nonmonotonic'] for c in C],axis=0).tolist();cs['shared_ion_log_max']=max(c['shared_ion_log_max'] for c in C);cs['CV_negative_step_max_relative']=max(c['CV_negative_step_max_relative'] for c in C);cs['CV_negative_step_row_gt_0p1pct']=sum(c['CV_negative_step_row_gt_0p1pct'] for c in C);ts={}
        for k in ('1','5'):
            ts[k]={}
            for v in ('grid','continuum'):
                xx=[z['top'][k][v] for z in t];u={a:float(np.mean([h[a] for h in xx])) for a in xx[0] if a not in ('conditional_regret','false_selected_member_fraction')};u['conditional_regret']=u['safe_regret_mass']/u['any_safe'] if u['any_safe'] else None;u['false_selected_member_fraction']=u['num_false']/u['num_selected'] if u['num_selected'] else None;ts[k][v]=u
        S['arms'][arm]={'curve':cs,'top':ts}
    S['B_lower_than_direct_cells']={k:sum(c['arms']['B']['curve'][k]<c['arms']['direct']['curve'][k] for c in R.values()) for k in ('IV','CV','composite','p95_Ioff')};return S
if __name__=='__main__':main()
