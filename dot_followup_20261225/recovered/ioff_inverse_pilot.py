"""One training-only leakage-coordinate head with physical Vt0 inverse."""
import argparse,json,time
import cubic_pilot as c
import root_pilot as r
from mbcfet_kit.compact import ids,VDD,process_ok
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
def invert_vt(anchor,W,share,log_target):
    cp=r.decode(anchor,W,share);I=np.power(10.,log_target);lo=np.full(len(I),1e-9);hi=np.full(len(I),2.)
    def off(vt):
        z=dict(cp);z['Vt0']=vt;return ids(z,0.,VDD)
    il=off(lo);ih=off(hi);invalid=(~np.isfinite(I))|(I<=0)|(~np.isfinite(il))|(~np.isfinite(ih))|(I>il)|(I<ih)
    if invalid.any():return None,{'invalid_bracket':int(invalid.sum())}
    for _ in range(48):
        mid=(lo+hi)*.5;im=off(mid);go=im>I;lo=np.where(go,mid,lo);hi=np.where(go,hi,mid)
    vt=(lo+hi)*.5;new=anchor.copy();new[:,0]=np.log(vt);check=r.forward(new,W,share);err=np.abs(check[:,14]-log_target)
    ok=bool(np.isfinite(new).all() and np.isfinite(check).all() and (err<1e-5).all())
    return (new if ok else None),{'invalid_bracket':0,'inverse_max_abs_log_error':float(err.max()),'invalid_inverse':int(np.sum((~np.isfinite(err))|(err>=1e-5))),'other6_bitwise_equal':bool(np.array_equal(new[:,1:],anchor[:,1:]))}
def eval_front(te,tr,pred):
    y=te.sort_values('design_id').reset_index(drop=True);z=pred.loc[y.design_id].reset_index(drop=True);P=np.asarray(process_ok({k:y[k].to_numpy() for k in r.GEO}),bool)
    Tion=y.Ion.to_numpy();Tioff=y.Ioff.to_numpy();Iion=z.Ion_pred.to_numpy();Ioff=z.Ioff_pred.to_numpy();outs=[];counts={'optimal':0,'sub':0,'false':0,'miss':0,'abstain':0}
    for q,thr in zip(np.arange(1,10)/10,np.quantile(tr.Ioff,np.arange(1,10)/10)):
        t=P&(Tioff<=thr);f=P&(Ioff<=thr);oracle=np.argmax(np.where(t,Tion,-np.inf)) if t.any() else None;chosen=np.argmax(np.where(f,Iion,-np.inf)) if f.any() else None
        if chosen is None:kind='miss' if oracle is not None else 'abstain'
        elif not t[chosen]:kind='false'
        elif chosen==oracle:kind='optimal'
        else:kind='sub'
        counts[kind]+=1;regret=(Tion[oracle]-Tion[chosen])/Tion[oracle] if kind in ('optimal','sub') else None
        outs.append({'q':float(q),'kind':kind,'regret':None if regret is None else float(regret)})
    return {'counts':counts,'conditional_regret':float(np.mean([x['regret'] for x in outs if x['regret'] is not None])) if counts['optimal']+counts['sub']>0 else None,'grid':outs}
def run(typ):
    d=pd.read_csv(r.KIT/'data'/f'device_train_{typ}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
    old=pd.read_csv(c.HERE/f'cubic_results_{typ}/held_predictions.csv');oldj=json.load(open(c.HERE/f'cubic_results_{typ}/metrics.json'));allr={};records=[]
    for view in ('lowW','joint','random'):
        st=time.perf_counter();hd=r.split(d,view);tr=d.loc[~hd].copy();te=d.loc[hd].copy();sx=StandardScaler().fit(r.feature_raw(tr));poly=PolynomialFeatures(3,include_bias=False).fit(sx.transform(r.feature_raw(tr)));sp=StandardScaler().fit(poly.transform(sx.transform(r.feature_raw(tr))));feat=lambda f:sp.transform(poly.transform(sx.transform(r.feature_raw(f))))
        X=feat(tr);Xh=feat(te);z,_=c.recover(tr,cols);sh=r.shares(tr);zt=z-c.offset(tr,True);sy=StandardScaler().fit(zt);lm=Ridge(alpha=.1).fit(X,sy.transform(zt));anchor=sy.inverse_transform(lm.predict(Xh))+c.offset(te,True);f0=r.forward(anchor,te.W.to_numpy(),sh);m0,row0=r.score(te,f0,anchor,sh,cols,tr)
        oq=old.query("view==@view and model=='recovered_carrier'").set_index('design_id').loc[te.design_id];target0=np.column_stack(row0[:6]);old0=oq[['IV','CV','composite','Ioff_error','Ion_pred','Ioff_pred']].to_numpy(float);maxdiff=float(np.max(abs(old0-target0)));assert np.allclose(old0,target0,rtol=1e-11,atol=1e-13);assert abs(m0['IV']-oldj[view]['results']['recovered_carrier']['IV'])<1e-12
        y=tr[cols[14]].to_numpy()[:,None];sio=StandardScaler().fit(y);lmio=Ridge(alpha=.1).fit(X,sio.transform(y));log_target=sio.inverse_transform(lmio.predict(Xh).reshape(-1,1)).ravel();new,diag=invert_vt(anchor,te.W.to_numpy(),sh,log_target)
        res={'pol':typ,'view':view,'train':len(tr),'held':len(te),'anchor':m0,'anchor_saved_max_abs':maxdiff,'inverse':diag}
        if new is None:res['status']='HOLD_INVALID_INVERSION';allr[view]=res;continue
        ff=r.forward(new,te.W.to_numpy(),sh);m1,row1=r.score(te,ff,new,sh,cols,tr);assert diag['other6_bitwise_equal']
        gate=dict(zero_invalid=m1['invalid']==0,edge_IV_5pct=m1['IV']<=.95*m0['IV'] if view!='random' else None,edge_Ioff_5pct=m1['p95_Ioff']<=.95*m0['p95_Ioff'] if view!='random' else None,edge_CV_noharm=m1['CV']<=1.05*m0['CV'] if view!='random' else None,random_comp=m1['composite']<=1.02*m0['composite'] if view=='random' else None)
        pf0=pd.DataFrame({'design_id':te.design_id.to_numpy(),'Ion_pred':row0[4],'Ioff_pred':row0[5]}).set_index('design_id');pf1=pd.DataFrame({'design_id':te.design_id.to_numpy(),'Ion_pred':row1[4],'Ioff_pred':row1[5]}).set_index('design_id')
        res.update({'candidate':m1,'direct_scalar_logMAE':float(np.mean(abs(log_target-te[cols[14]].to_numpy()))),'anchor_logMAE':float(np.mean(row0[3])),'frontier_anchor':eval_front(te,tr,pf0),'frontier_inverse':eval_front(te,tr,pf1),'gate':gate,'gate_pass':all(v for v in gate.values() if v is not None),'status':'COMPLETE','seconds':time.perf_counter()-st});allr[view]=res
        for name,row in [('anchor',row0),('inverse',row1)]:records.append(pd.DataFrame(dict(design_id=te.design_id.to_numpy(),view=view,model=name,IV=row[0],CV=row[1],composite=row[2],Ioff_error=row[3],Ion_pred=row[4],Ioff_pred=row[5],valid=row[6])))
        print(typ,view,m0['IV'],m1['IV'],m0['p95_Ioff'],m1['p95_Ioff'],res['gate_pass'],flush=True)
    out=c.HERE/f'ioff_inverse_results_{typ}';out.mkdir(exist_ok=True);(out/'metrics.json').write_text(json.dumps(allr,indent=2,allow_nan=False));pd.concat(records).to_csv(out/'held_predictions.csv',index=False);print('ALL PASS',len(allr)==3 and all(x.get('gate_pass',False) for x in allr.values()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--polarity',choices=list('np'),required=True);run(p.parse_args().polarity)
