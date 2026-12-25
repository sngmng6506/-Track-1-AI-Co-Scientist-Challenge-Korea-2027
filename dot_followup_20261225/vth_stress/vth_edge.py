"""Locked full-data Vth0 edge diagnostic. TRAIN nominal only; private aggregate."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[key]='1'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('recovered','pilot','frontier','bounded')]
import root_pilot as r,cubic_pilot as c
from ioff_inverse_pilot import invert_vt
from smooth_interval import encode,decode_smooth,bounds
from frontier_audit import outcome,aggregate
from mbcfet_kit.compact import ids,VDD,process_ok

def main():
    result={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv')
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        assert len(d)==1200 and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00' and d.design_id.is_unique
        for v,h in {'lowVth':d.Vth0<=d.Vth0.quantile(.2),'highVth':d.Vth0>=d.Vth0.quantile(.8)}.items():
            tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            assert len(tr)==960 and len(te)==240
            assert set(tr.design_id).isdisjoint(te.design_id)
            assert set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy())))
            s=StandardScaler().fit(r.feature_raw(tr))
            p3=PolynomialFeatures(3,include_bias=False).fit(s.transform(r.feature_raw(tr)))
            sp=StandardScaler().fit(p3.transform(s.transform(r.feature_raw(tr))))
            f=lambda x:sp.transform(p3.transform(s.transform(r.feature_raw(x))))
            X=f(tr);Xh=f(te);z,_=c.recover(tr,cols);sh=r.shares(tr)
            rz=z-c.offset(tr,True);sz=StandardScaler().fit(rz);model=Ridge(alpha=.1).fit(X,sz.transform(rz))
            base=sz.inverse_transform(model.predict(Xh))+c.offset(te,True)
            f0=r.forward(base,te.W.to_numpy(),sh)
            a,row0=r.score(te,f0,base,sh,cols,tr)
            signed=lambda ff: float(np.quantile(np.maximum(0,te[cols[14]].to_numpy()-ff[:,14]),.95))
            a['p95_Ioff_optimism']=signed(f0)
            metrics={'anchor':a};rows={'anchor':row0};diag={}
            L,H=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD)
            LH=bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD)
            y=tr[cols[14]].to_numpy();assert np.all(L<y) and np.all(y<H)
            for mode in ('unbounded','B'):
                target=y if mode=='unbounded' else encode(y,L,H)
                ys=StandardScaler().fit(target[:,None])
                head=Ridge(alpha=.1).fit(X,ys.transform(target[:,None]))
                lat=ys.inverse_transform(head.predict(Xh).reshape(-1,1)).ravel()
                yp=lat if mode=='unbounded' else decode_smooth(lat,*LH)
                if not (np.all(np.isfinite(yp)) and np.all(LH[0]<yp) and np.all(yp<LH[1])):
                    metrics[mode]={'invalid_brackets':int(np.sum(~np.isfinite(yp)|(LH[0]>=yp)|(yp>=LH[1])))};continue
                new,di=invert_vt(base,te.W.to_numpy(),sh,yp);diag[mode]=di
                if new is None:
                    metrics[mode]={'inversion_failed':True};continue
                assert di['other6_bitwise_equal']
                ff=r.forward(new,te.W.to_numpy(),sh)
                metrics[mode],rows[mode]=r.score(te,ff,new,sh,cols,tr)
                metrics[mode]['p95_Ioff_optimism']=signed(ff)
            gates={}
            B=metrics['B'];U=metrics['unbounded']
            if 'IV' not in B or 'IV' not in U:
                gates['both_physically_valid']=False
            else:
                gates={k:B[k]<=1.05*U[k] for k in ('IV','CV','p95_Ioff')}
                gates.update(anchor_IV=B['IV']<=.95*a['IV'],anchor_Ioff=B['p95_Ioff']<=.95*a['p95_Ioff'],anchor_CV=B['CV']<=1.05*a['CV'],
                             anchor_optimism=B['p95_Ioff_optimism']<=a['p95_Ioff_optimism'],valid=B['invalid']==0 and U['invalid']==0)
            proc=process_ok({k:te[k].to_numpy() for k in r.GEO})
            ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();caps=np.quantile(tr.Ioff,np.arange(1,10)/10)
            lo,hi=np.log10(caps[[0,-1]]);front={}
            assert proc.sum()>0
            for mode,row in rows.items():
                pi,pl=row[4],row[5]
                ev=lambda th:outcome(th,ti,tl,pi,pl,proc)
                br=np.unique(np.r_[lo,hi,np.log10(tl[proc]),np.log10(pl[proc])])
                br=br[(br>=lo)&(br<=hi)]
                mid=10**((br[1:]+br[:-1])/2)
                front[mode]={'grid':aggregate([ev(th) for th in caps],np.ones(9),int(proc.sum())),
                             'continuum':aggregate([ev(th) for th in mid],np.diff(br),int(proc.sum()))}
            decision={}
            for kind in ('grid','continuum'):
                decision[kind]={'false_nonincrease':'B' in front and front['B'][kind]['false_selected']<=front['anchor'][kind]['false_selected']+1e-12,
                                'zero_miss':'B' in front and front['B'][kind]['missed_feasible']<=1e-12}
            result[f'{p}_{v}']={'train':len(tr),'held':len(te),'process_count':int(proc.sum()),'metrics':metrics,'curve_gates':gates,'frontier':front,'decision_cell_gates':decision,'inverse':diag}
            print(p,v,'curve',gates,'decision',decision,flush=True)
    eq={}
    for mode in ('anchor','unbounded','B'):
        eq[mode]={}
        for kind in ('grid','continuum'):
            cells=[a['frontier'][mode][kind] for a in result.values() if mode in a['frontier']]
            if len(cells)!=4:
                continue
            q={k:float(np.mean([x[k] for x in cells])) for k in cells[0] if k!='conditional_regret'}
            q['conditional_regret']=q['regret_mass']/q['safe_mass'] if q['safe_mass']>0 else None
            eq[mode][kind]=q
    decision_eq={}
    for kind in ('grid','continuum'):
        A=eq['anchor'].get(kind);B=eq['B'].get(kind)
        decision_eq[kind]={'safe_optimal_non_decrease':A is not None and B is not None and B['safe_optimal']+1e-12>=A['safe_optimal'],
                           'conditional_regret_nonincrease':A is not None and B is not None and B['conditional_regret'] is not None and A['conditional_regret'] is not None and B['conditional_regret']<=A['conditional_regret']+1e-12}
    out={'cells':result,'equal_cell':eq,'decision_equal_gates':decision_eq}
    print(json.dumps(out,indent=2,allow_nan=False))
    (HERE/'vth_edge_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
