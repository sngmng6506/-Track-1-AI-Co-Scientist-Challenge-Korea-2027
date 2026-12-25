"""Private ASK2027 recovery comparison. Run on user-supplied kit only."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO,rawz,shares,forward,decode,split,feature_raw,score,per_errors,IVD
from mbcfet_kit.compact import PHIT,NSH,VDD, VG_GRID,VD_GRID,id_int
from scipy.special import expit

def recover(d, cols):
    n=len(d); y=d[cols].to_numpy(float)
    vtlin=d.Vtlin.to_numpy(); vtsat=d.Vtsat.to_numpy(); db=(vtlin-vtsat)/.6
    vt=vtlin+.05*db; ide=d.SS.to_numpy()/(1000*PHIT*np.log(10))
    assert np.all(vt>0) and np.all(db>0) and np.all(ide>1)
    fv=.15+.85*expit((VG_GRID[None,:]-vt[:,None])/(ide[:,None]*PHIT))
    C=y[:,44:]; fc=fv-fv.mean(1)[:,None]; cc=C-C.mean(1)[:,None]
    cint=(fc*cc).sum(1)/(fc*fc).sum(1)
    cside=(C.mean(1)-cint*fv.mean(1))/2
    I=np.column_stack([10**y[:,:28],y[:,IVD]])
    vg=np.r_[VG_GRID,VG_GRID,np.repeat(VDD/2,7),np.repeat(VDD,7)][None,:]
    vd=np.r_[np.repeat(.05,14),np.repeat(VDD,14),VD_GRID[1:],VD_GRID[1:]][None,:]
    assert np.all(I>0)
    p={'Vt0':vt[:,None], 'dibl':db[:,None], 'n':ide[:,None], 'K':np.ones((n,1))}
    lnI=np.log(I)
    def lnks(R):
        v=id_int(p,vg-I*R[:,None],vd-2*I*R[:,None])
        if np.any(v<=0) or not np.all(np.isfinite(v)): raise ValueError('nonpositive internal current')
        return lnI-np.log(v)
    def loss(R):
        q=lnks(R);return np.mean((q-q.mean(1)[:,None])**2,axis=1)
    a=np.zeros(n); hi0=.999*np.min(vd/(2*I),axis=1); b=hi0.copy(); ratio=(np.sqrt(5)-1)/2
    for _ in range(64):
        c=b-ratio*(b-a);f=a+ratio*(b-a)
        keep=loss(c)<=loss(f)
        a=np.where(keep,a,c);b=np.where(keep,f,b)
    rs=(a+b)/2; obj=loss(rs)
    if np.any(rs<=1e-10*hi0) or np.any(rs>=(1-1e-10)*hi0): raise ValueError('boundary extraction')
    kk=np.exp(lnks(rs).mean(1))
    physical=np.column_stack([vt,db,ide-1,kk,rs,cint,cside]);assert np.all(np.isfinite(physical)) and np.all(physical>0)
    h=1e-5*np.maximum(1.,rs)
    assert np.all(rs>h) and np.all(rs+h<hi0)
    derivative=(loss(rs+h)-loss(rs-h))/(2*h)
    return np.log(physical),dict(mean_profile_obj=float(np.mean(obj)),max_profile_obj=float(np.max(obj)),max_stationarity=float(np.max(np.abs(derivative))),min_R_fraction=float(np.min(rs/hi0)),max_R_fraction=float(np.max(rs/hi0)))

def offset(d, use):
    y=np.zeros((len(d),7))
    if use:
        p=2*NSH*(d.W.to_numpy()+d.Tsh.to_numpy())
        y[:,3]=np.log(p); y[:,5]=np.log(p*d.Lg.to_numpy())
    return y

def one(df,view,cols):
    ts=time.perf_counter();m=split(df,view); tr=df[~m].copy();te=df[m].copy()
    assert not set(map(tuple,tr[GEO].to_numpy()))&set(map(tuple,te[GEO].to_numpy()))
    s=StandardScaler().fit(feature_raw(tr));p=PolynomialFeatures(2,include_bias=False).fit(s.transform(feature_raw(tr)))
    t=StandardScaler().fit(p.transform(s.transform(feature_raw(tr))))
    feat=lambda d:t.transform(p.transform(s.transform(feature_raw(d))))
    X=feat(tr);Xh=feat(te)
    raw=rawz(tr);rec,diag=recover(tr,cols);sh=shares(tr)
    fraw=forward(raw,tr.W.to_numpy(),sh);frec=forward(rec,tr.W.to_numpy(),sh)
    y=tr[cols].to_numpy();diag.update({'raw_train_IV':float(per_errors(y,fraw)[0].mean()),'recovered_train_IV':float(per_errors(y,frec)[0].mean()),'raw_train_CV':float(per_errors(y,fraw)[1].mean()),'recovered_train_CV':float(per_errors(y,frec)[1].mean())})
    metrics={};rows=[]
    for name,z,use in [('raw_none',raw,False),('recovered_none',rec,False),('raw_carrier',raw,True),('recovered_carrier',rec,True)]:
        rz=z-offset(tr,use);scale=StandardScaler().fit(rz); mdl=Ridge(alpha=.1).fit(X,scale.transform(rz))
        pred=scale.inverse_transform(mdl.predict(Xh))+offset(te,use)
        f=forward(pred,te.W.to_numpy(),sh); r,row=score(te,f,pred,sh,cols,tr);metrics[name]=r
        rows.append(pd.DataFrame(dict(design_id=te.design_id.to_numpy(),view=view,model=name,IV=row[0],CV=row[1],composite=row[2],Ioff_error=row[3],Ion_pred=row[4],Ioff_pred=row[5],valid=row[6])))
    return dict(train=len(tr),held=len(te),recovery=diag,elapsed=time.perf_counter()-ts,results=metrics),pd.concat(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--polarity',required=True,choices=['n','p']);args=p.parse_args()
    df=pd.read_csv(KIT/'data'/f'device_train_{args.polarity}.csv');cols=[c for c in df if c.startswith(('logId_','Id_','Cgg_'))]
    assert len(cols)==58 and len(df)==1200
    out=HERE/f'recovered_results_{args.polarity}';out.mkdir(exist_ok=True)
    allr={};frames=[]
    for view in ['lowW','joint','random']:
        res,rows=one(df,view,cols);allr[view]=res;frames.append(rows);print(args.polarity,view,json.dumps(res),flush=True)
        (out/'metrics.json').write_text(json.dumps(allr,indent=2,allow_nan=False));pd.concat(frames).to_csv(out/'held_predictions.csv',index=False)
    # Separate post-fit extraction quality (not predictor performance).
    z,diag=recover(df,cols);sh=shares(df);f=forward(z,df.W.to_numpy(),sh);raw=forward(rawz(df),df.W.to_numpy(),sh)
    y=df[cols].to_numpy(); q=per_errors(y,f);q0=per_errors(y,raw)
    diag.update({'recovered_IV':float(q[0].mean()),'recovered_CV':float(q[1].mean()),'recovered_Ioff_p95':float(np.quantile(q[3],.95)),'raw_IV':float(q0[0].mean()),'raw_CV':float(q0[1].mean()),'raw_Ioff_p95':float(np.quantile(q0[3],.95))})
    (out/'extraction_diagnostic.json').write_text(json.dumps(diag,indent=2,allow_nan=False));print('extraction',diag,flush=True)
if __name__=='__main__':main()
