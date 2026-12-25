"""Fixed observed nominal secants along seven Task2 knobs. No hidden truth, no candidate selection.
Geometry-only matching (all knobs and high-Vth Tsh). Endpoints held out of BOTH matched-model fits.
Ioff is exact observed curve point; Ieff proxy interpolates the missing .325V drain point of Id-Vd.
Exact simulator iso-leak FO3 truth is not observed; finite secants have residual confounding.
"""
import os, sys, json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P/'practical'))
from smooth_leakage_circuit_model import invert_cp
from circuit_model import KIT, GEO, shares, forward, feature_raw, recover, offset, VDD, ids
sys.path.insert(0,str(P/'bounded'))
from smooth_interval import encode,decode_smooth,bounds
from root_pilot import decode
from mbcfet_kit import SPEC, process_ok
HIGH=.45
MIN_PAIRS=10
LO=.5;HI=1.5
MAX_OTHER=.15;L2_OTHER=.25
MIN_COLS=['design_id']+GEO
OFF='logId_vd0.65_vg0.00'
I1='Id_vg0.65_vd0.279';I2='Id_vg0.65_vd0.371';I3='Id_vg0.325_vd0.650'
steps=SPEC['knob_steps']
def match(d, step, high=False):
    x=d[GEO].to_numpy(float)
    limits=np.asarray([SPEC['bounds'][k] for k in GEO],float)
    span=limits[:,1]-limits[:,0]
    valid=np.asarray(process_ok({k:d[k].to_numpy() for k in GEO}),bool)&np.all((limits[:,0]<=x)&(x<=limits[:,1]),axis=1)
    if high:valid&=(d.Vth0.to_numpy()>=HIGH)
    ids=d.design_id.to_numpy()
    ii,jj=np.triu_indices(len(d),1)
    k=GEO.index(step['knob']);s=float(step['step']);delta=(x[jj]-x[ii])/span
    target=abs(delta[:,k]);other=np.delete(delta,k,axis=1)
    target_rel=target*span[k]/abs(s);nui=np.linalg.norm(other,axis=1)
    ok=(target_rel>=LO)&(target_rel<=HI)&(np.abs(other).max(axis=1)<=MAX_OTHER)&(nui<=L2_OTHER)&(nui<=target)&valid[ii]&valid[jj]
    c=np.flatnonzero(ok)
    order=np.lexsort((ids[jj[c]],ids[ii[c]],abs(target_rel[c]-1),nui[c]));used=set();picked=[]
    for w in c[order]:
        a,b=int(ii[w]),int(jj[w])
        if a in used or b in used:continue
        used|={a,b};picked.append(w)
    picked=np.asarray(picked,int)
    orient=(delta[picked,k]*s)>0;a=np.where(orient,ii[picked],jj[picked]);b=np.where(orient,jj[picked],ii[picked]);assert len(np.unique(np.r_[a,b]))==len(a)+len(b)
    info=dict(knob=step['knob'],view='Tsh_highVth' if high else 'all_legal',legal_rows=int(valid.sum()),eligible_pairs=len(c),disjoint_pairs=len(a),qualified=len(a)>=MIN_PAIRS,status='LOCKED' if len(a)>=MIN_PAIRS else 'ABSTAIN_INSUFFICIENT')
    for key,z in [('nuisance_l2',nui),('target_step_ratio',target_rel),('nuisance_over_target',nui/np.maximum(target,1e-100))]:
        info[key+'_min_median_max']=[float(z[picked].min()),float(np.median(z[picked])),float(z[picked].max())] if len(picked) else None
    return a,b,info
def fit(tr,te,cols):
    s=StandardScaler().fit(feature_raw(tr));p=PolynomialFeatures(3,include_bias=False).fit(s.transform(feature_raw(tr)));t=StandardScaler().fit(p.transform(s.transform(feature_raw(tr))))
    f=lambda d:t.transform(p.transform(s.transform(feature_raw(d))))
    X=f(tr);Xh=f(te);z,_=recover(tr,cols);sh=shares(tr);q=z-offset(tr,True);sy=StandardScaler().fit(q);m=Ridge(alpha=.1).fit(X,sy.transform(q));base=sy.inverse_transform(m.predict(Xh))+offset(te,True);W=te.W.to_numpy()
    ca=decode(base,W,sh)
    L,H=bounds(decode(z,tr.W.to_numpy(),sh),ids,VDD);latent=encode(tr[OFF].to_numpy(),L,H)
    so=StandardScaler().fit(latent[:,None]);mo=Ridge(alpha=.1).fit(X,so.transform(latent[:,None]));logtarget=decode_smooth(so.inverse_transform(mo.predict(Xh).reshape(-1,1)).ravel(),*bounds(ca,ids,VDD));vt,diag=invert_cp(ca,logtarget)
    b=base.copy();b[:,0]=np.log(vt);assert np.array_equal(base[:,1:],b[:,1:])
    return {'anchor':forward(base,W,sh),'B':forward(b,W,sh)},diag
def currents(y,cols):
    out=np.column_stack((y[:,cols.index(OFF)],np.log10(.5*(.5*(y[:,cols.index(I1)]+y[:,cols.index(I2)])+y[:,cols.index(I3)]))))
    assert np.isfinite(out).all()
    return out
def assess(ob,pred,a,b):
    y=ob[b]-ob[a];h=pred[b]-pred[a];out={}
    for k,ix in [('logIoff',0),('logIeff_proxy',1)]:
        yy=y[:,ix];hh=h[:,ix];e=hh-yy
        out[k]={'MAE_delta':float(np.mean(abs(e))),'RMSE_delta':float(np.sqrt(np.mean(e*e))),'bias_delta':float(np.mean(e)),'sign_match_n':int(np.sum(np.sign(hh)==np.sign(yy))),'n':len(yy),'observed_ties':int(np.sum(yy==0))}
    return out
def main():
    frozen={};R=[]
    for pol in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv',usecols=MIN_COLS).sort_values('design_id').reset_index(drop=True);assert len(d)==1200 and d.design_id.is_unique
        pairs=[match(d,step) for step in steps]+[match(d,next(s for s in steps if s['knob']=='Tsh'),True)]
        held=np.unique(np.concatenate([np.r_[a,b] for a,b,i in pairs if i['qualified']])) if any(i['qualified'] for a,b,i in pairs) else np.array([],int)
        print('LOCKED',pol,json.dumps({'pairs':[i for a,b,i in pairs],'held_unique':int(len(held))}),flush=True)
        frozen[pol]=(d.design_id.to_numpy(),pairs,held)
    fits={}
    for pol,(names,pairs,held) in frozen.items():
        if not len(held):
            R.extend(dict(polarity=pol,**i) for _,_,i in pairs);continue
        df=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv').sort_values('design_id').reset_index(drop=True);assert np.array_equal(df.design_id.to_numpy(),names)
        cols=[k for k in df if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58
        tr=df.drop(index=held);te=df.iloc[held].copy();assert set(tr.design_id).isdisjoint(te.design_id)
        assert not set(map(tuple,tr[GEO].to_numpy()))&set(map(tuple,te[GEO].to_numpy()))
        pred,diag=fit(tr,te,cols);truth=currents(te[cols].to_numpy(),cols);fits[pol]={'train_rows':len(tr),'held_unique':len(te),'inversion_max_log_error':diag}
        for a,b,i in pairs:
            rec=dict(polarity=pol,**i)
            if i['qualified']:
                j=np.searchsorted(held,a);k=np.searchsorted(held,b);assert np.array_equal(held[j],a) and np.array_equal(held[k],b)
                rec['status']='COMPLETE';rec['results']={arm:assess(truth,currents(y,cols),j,k) for arm,y in pred.items()}
            R.append(rec)
    qual=[r for r in R if r['status']=='COMPLETE'];summary=dict(cells=len(qual),total_cells=len(R),matched_pair_memberships=sum(r['disjoint_pairs'] for r in qual),fits=fits,metrics={})
    for m in ('logIoff','logIeff_proxy'):
        summary['metrics'][m]={'B_lower_MAE_cells':sum(r['results']['B'][m]['MAE_delta']<r['results']['anchor'][m]['MAE_delta'] for r in qual)}
        for arm in ('anchor','B'):
            L=[r['results'][arm][m] for r in qual];summary['metrics'][m][arm]={'equalcell_MAE':float(np.mean([q['MAE_delta'] for q in L])) if L else None,'sign_match_n':sum(q['sign_match_n'] for q in L),'sign_denom':sum(q['n'] for q in L)}
    print(json.dumps(dict(summary=summary,cells=R),indent=2,allow_nan=False))
if __name__=='__main__':main()
