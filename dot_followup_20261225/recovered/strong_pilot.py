"""Private reproducible pilot. No competition submission; no raw output publication."""
import argparse, hashlib, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parent
KIT=next((ROOT.parent.parent/'track1_in'/'extracted').iterdir())
sys.path.insert(0,str(KIT))
from mbcfet_kit.compact import ids,cgg,idvg,idvd,cvg,VG_GRID,VD_GRID,VDD,finalize,process_ok,CP_KEYS
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
KEYS=['Vt0','dibl','n','K','Rs','Cint','Cside']
IVD=np.r_[29:36,37:44]
USED=np.r_[0:28,IVD,44:58]
LAMBDA=.01
from recovery_pilot import recover, offset

def rawz(df):
    a=np.column_stack([df.Vt0,df.dibl,df.n-1,df.K,df.Rc+df.Rv+df.Rx,df.Cint,df.Cgc+df.Cfr+df.Cis])
    assert np.all(a>0) and np.all(np.isfinite(a))
    return np.log(a)

def shares(df):
    return [np.mean(df[k].to_numpy()/df[k].sum(axis=1).to_numpy()[:,None],axis=0) for k in [['Rc','Rv','Rx'],['Cgc','Cfr','Cis']]]

def decode(z, width, share):
    a=np.exp(z); a[:,2]+=1
    cp={k:a[:,i] for i,k in enumerate(KEYS)}
    cp.update({k:a[:,4]*share[0][i] for i,k in enumerate(['Rc','Rv','Rx'])})
    cp.update({k:a[:,6]*share[1][i] for i,k in enumerate(['Cgc','Cfr','Cis'])})
    cp=finalize(cp,width)
    return cp

def forward(z, width, share):
    cp=decode(z,width,share)
    p={k:np.asarray(v)[:,None] for k,v in cp.items()}
    a=np.column_stack([np.log10(ids(p, VG_GRID, .05)),np.log10(ids(p, VG_GRID,VDD)),ids(p,VDD/2,VD_GRID),ids(p,VDD,VD_GRID),cgg(p,VG_GRID)])
    assert a.shape==(len(z),58)
    return a

def split(d,view):
    if view=='lowW': return (d.W<=d.W.quantile(.2)).to_numpy()
    if view=='joint': return ((d.Lg<=d.Lg.quantile(.3))&(d.Tsh>=d.Tsh.quantile(.7))).to_numpy()
    h=[hashlib.sha256(('ASK2027-full-pilot-v1:'+str(i)).encode()).hexdigest() for i in d.design_id]
    ix=np.argsort(h)[:240]; mask=np.zeros(len(d),bool); mask[ix]=True; return mask

def feature_raw(d):
    a=d[GEO].to_numpy(float).copy()
    a[:,[0,1,2,3,4,7]]=np.log(a[:,[0,1,2,3,4,7]])
    return a

def weights(y):
    assert np.all(y[:,IVD]>0) and np.all(y[:,44:]>0)
    return np.column_stack([np.ones_like(y[:,:28])/np.sqrt(28),1/y[:,IVD]/np.sqrt(14),1/y[:,44:]/np.sqrt(14)])

def per_errors(y,f):
    lg=np.mean(np.abs(f[:,:28]-y[:,:28]),axis=1)
    ivd=np.mean(np.abs((f[:,IVD]-y[:,IVD])/y[:,IVD]),axis=1)
    cv=np.mean(np.abs((f[:,44:]-y[:,44:])/y[:,44:]),axis=1)
    return (lg+ivd)/.2,cv,(lg+ivd+cv)/.3,np.abs(f[:,14]-y[:,14])

def score(d, f, z, share, cols, train):
    y=d[cols].to_numpy(float)
    iv,cv,comp,ioff=per_errors(y,f)
    cp=decode(z,d.W.to_numpy(),share)
    valid=np.isfinite(f).all(1)&(f[:,28]==0)&(f[:,36]==0)
    for k in CP_KEYS: valid &= np.isfinite(cp[k])&(cp[k]>0)
    valid &= cp['n']>=1
    err={k:float(np.mean(np.abs((cp[k]-d[k].to_numpy())/d[k].to_numpy()))) for k in CP_KEYS}
    predion=10**f[:,27];predioff=10**f[:,14];threshold=float(train.Ioff.median())
    proc=process_ok({k:d[k].to_numpy() for k in GEO})
    eligible=(predioff<=threshold)&proc; actual=(d.Ioff.to_numpy()<=threshold)&proc
    best=float(d.Ion.to_numpy()[actual].max()) if actual.any() else None
    selected=int(np.argmax(np.where(eligible,predion,-np.inf))) if eligible.any() else None
    actual_selected=float(d.Ion.iloc[selected]) if selected is not None else None
    good=bool(actual[selected]) if selected is not None else False
    regret=(best-actual_selected)/best if good and best is not None else None
    return dict(IV=float(iv.mean()),CV=float(cv.mean()),composite=float(comp.mean()),p95_Ioff=float(np.quantile(ioff,.95)),invalid=int((~valid).sum()),cp_MARE=err,
                feasible_count=int(actual.sum()),pred_feasible_count=int(eligible.sum()),no_pick=selected is None,false_feasible=(selected is not None and not good),regret=regret,threshold=threshold), (iv,cv,comp,ioff,predion,predioff,valid)

def fit_one(df,view,cols):
    ts=time.perf_counter(); mask=split(df,view); train=df.loc[~mask].copy(); held=df.loc[mask].copy()
    a=set(map(tuple,train[GEO].to_numpy())); b=set(map(tuple,held[GEO].to_numpy())); assert not a&b
    scal=StandardScaler().fit(feature_raw(train)); poly=PolynomialFeatures(3,include_bias=False).fit(scal.transform(feature_raw(train)))
    scp=StandardScaler().fit(poly.transform(scal.transform(feature_raw(train))))
    feat=lambda d: scp.transform(poly.transform(scal.transform(feature_raw(d))))
    X=feat(train); Xh=feat(held); P=np.column_stack([np.ones(len(X)),X]); Ph=np.column_stack([np.ones(len(Xh)),Xh])
    rec,_=recover(train,cols); oz=offset(train,True); oh=offset(held,True); yz=rec-oz; zs=StandardScaler().fit(yz)
    lm=Ridge(alpha=.1).fit(X,zs.transform(yz))
    a0=lm.predict(X); ah=lm.predict(Xh); sh=shares(train); y=train[cols].to_numpy(float); yh=held[cols].to_numpy(float)
    F=lambda z,d:forward(zs.inverse_transform(z)+offset(d,True),d.W.to_numpy(),sh)
    f0=F(a0,train); fh=F(ah,held); wt=weights(y)
    # Single-row verification against official sweep functions.
    val=decode(zs.inverse_transform(a0[:1])+oz[:1],train.W.to_numpy()[:1],sh)
    kit=np.column_stack([np.log10(idvg(val,.05)),np.log10(idvg(val,VDD)),idvd(val,VDD/2),idvd(val,VDD),cvg(val)])
    assert np.allclose(kit,f0[:1],rtol=1e-12,atol=1e-30)
    r= (f0[:,USED]-y[:,USED])*wt
    def jac(step):
        j=[]
        for k in range(7):
            e=np.zeros(7);e[k]=step
            j.append(((F(a0+e,train)-F(a0-e,train))[:,USED]/(2*step))*wt)
        return np.stack(j,axis=2)
    J=jac(.001); J2=jac(.0005)
    jcheck=float(np.linalg.norm(J-J2)/np.linalg.norm(J2))
    H=np.einsum('nka,nkb->nab',J,J); g=np.einsum('nka,nk->na',J,r)
    rhs=-np.einsum('ni,na->ia',P,g).ravel()/len(P)
    XX=np.einsum('ni,nj->nij',P,P).reshape(len(P),-1)
    result={}; records=[]; fits={}
    for model in ['anchor','full','diag']:
        if model=='anchor': v=ah; f=fh; extra={}
        else:
            HH=H if model=='full' else H*np.eye(7)[None,:,:]
            mat=(XX.T@HH.reshape(len(P),-1)/len(P)).reshape(P.shape[1],P.shape[1],7,7).transpose(0,2,1,3).reshape(P.shape[1]*7,-1)
            mat=(mat+mat.T)/2+LAMBDA*np.eye(len(rhs))
            sol=np.linalg.solve(mat,rhs); B=sol.reshape(P.shape[1],7); v=ah+Ph@B; f=F(v,held)
            train_delta=P@B
            exact_train=F(a0+train_delta,train)
            lin=r+np.einsum('nka,na->nk',J,train_delta)
            exact=(exact_train[:,USED]-y[:,USED])*wt
            extra=dict(condition=float(np.linalg.cond(mat)),normal_resid=float(np.linalg.norm(mat@sol-rhs)),train_resid_sq=float(np.mean(np.sum(exact**2,1))),linearized_resid_sq=float(np.mean(np.sum(lin**2,1))),max_step=float(np.abs(train_delta).max()))
        res, row=score(held,f,zs.inverse_transform(v)+oh,sh,cols,train); res.update(extra); result[model]=res
        records.append(pd.DataFrame(dict(design_id=held.design_id.to_numpy(),view=view,model=model,IV=row[0],CV=row[1],composite=row[2],Ioff_error=row[3],Ion_pred=row[4],Ioff_pred=row[5],valid=row[6])))
    return dict(train=len(train),held=len(held),jcheck=jcheck,anchor_train_loss=float(np.mean(np.sum(r**2,axis=1))),elapsed=time.perf_counter()-ts,results=result),pd.concat(records)

def main():
    p=argparse.ArgumentParser();p.add_argument('--polarity',required=True,choices=['n','p']);args=p.parse_args()
    df=pd.read_csv(KIT/'data'/f'device_train_{args.polarity}.csv'); cols=[c for c in df if c.startswith(('logId_','Id_','Cgg_'))]
    assert len(cols)==58 and len(df)==1200
    out=ROOT/f'strong_results_{args.polarity}';out.mkdir(exist_ok=True)
    allr={}; frames=[]
    for view in ['lowW','joint','random']:
        result, rows=fit_one(df,view,cols); allr[view]=result; frames.append(rows); print(args.polarity,view,json.dumps(result),flush=True)
        (out/'metrics.json').write_text(json.dumps(allr,indent=2,allow_nan=False)); pd.concat(frames).to_csv(out/'held_predictions.csv',index=False)
if __name__=='__main__': main()
