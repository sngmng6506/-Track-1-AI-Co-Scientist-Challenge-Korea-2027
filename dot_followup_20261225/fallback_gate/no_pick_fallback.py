"""Fixed no-pick-only cubic fallback evaluation, existing TRAIN holdouts only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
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

def old_preds(p,v,te):
    a=pd.read_csv(HERE.parent/f'bounded/smooth_{p}/held_predictions.csv',float_precision='round_trip')
    pred={}
    for tag,mode in [('anchor','anchor'),('smooth','B')]:
        s=a[(a.view==v)&(a.model==tag)].sort_values('design_id')
        assert len(s)==len(te) and np.array_equal(s.design_id,te.design_id) and s.valid.all()
        pred[mode]=(s.Ion_pred.to_numpy(),s.Ioff_pred.to_numpy())
    return pred

def rebuild_preds(tr,te,cols):
    s=StandardScaler().fit(r.feature_raw(tr));p3=PolynomialFeatures(3,include_bias=False).fit(s.transform(r.feature_raw(tr)))
    sp=StandardScaler().fit(p3.transform(s.transform(r.feature_raw(tr))))
    f=lambda x:sp.transform(p3.transform(s.transform(r.feature_raw(x))))
    X=f(tr);Xh=f(te);z,_=c.recover(tr,cols);sh=r.shares(tr);rz=z-c.offset(tr,True);sz=StandardScaler().fit(rz)
    model=Ridge(alpha=.1).fit(X,sz.transform(rz));base=sz.inverse_transform(model.predict(Xh))+c.offset(te,True)
    f0=r.forward(base,te.W.to_numpy(),sh);_,a=r.score(te,f0,base,sh,cols,tr)
    L,H=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD);LH=bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD)
    y=tr[cols[14]].to_numpy();assert np.all(L<y) and np.all(y<H)
    target=encode(y,L,H);ys=StandardScaler().fit(target[:,None]);head=Ridge(alpha=.1).fit(X,ys.transform(target[:,None]))
    lat=ys.inverse_transform(head.predict(Xh).reshape(-1,1)).ravel();yp=decode_smooth(lat,*LH)
    assert np.all(np.isfinite(yp)) and np.all(LH[0]<yp) and np.all(yp<LH[1])
    new,di=invert_vt(base,te.W.to_numpy(),sh,yp);assert new is not None and di['other6_bitwise_equal']
    ff=r.forward(new,te.W.to_numpy(),sh);_,b=r.score(te,ff,new,sh,cols,tr)
    return {'anchor':(a[4],a[5]),'B':(b[4],b[5])}

def evaluate(te,tr,pred):
    proc=process_ok({k:te[k].to_numpy() for k in r.GEO});ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy()
    ai,al=pred['anchor'];bi,bl=pred['B']
    assert all(np.all(np.isfinite(x)) and np.all(x>0) for x in (ai,al,bi,bl,ti,tl)) and proc.sum()>0
    caps=np.quantile(tr.Ioff,np.arange(1,10)/10);lo,hi=np.log10(caps[[0,-1]])
    br=np.unique(np.r_[lo,hi,np.log10(tl[proc]),np.log10(al[proc]),np.log10(bl[proc])]);br=br[(br>=lo)&(br<=hi)]
    out={}
    for kind,values,weights in [('grid',caps,np.ones(9)),('continuum',10**((br[1:]+br[:-1])/2),np.diff(br))]:
        rows={'anchor':[],'B':[],'fallback':[]};active=[];transition={}
        w=weights/weights.sum()
        for th,mass in zip(values,w):
            a=outcome(th,ti,tl,ai,al,proc);b=outcome(th,ti,tl,bi,bl,proc)
            use=not (proc&(bl<=th)).any() and (proc&(al<=th)).any()
            c=a if use else b
            rows['anchor'].append(a);rows['B'].append(b);rows['fallback'].append(c);active.append(use)
            if use:
                key=b['status']+'->'+c['status'];transition[key]=transition.get(key,0.)+float(mass)
        agg={k:aggregate(v,weights,int(proc.sum())) for k,v in rows.items()}
        agg['activation_mass']=float(w@np.asarray(active,float));agg['activation_intervals']=int(sum(active));agg['transition']=transition
        out[kind]=agg
    return out

def compare(x,y,tol=1e-10):
    # None means absent safe selection, and both may be None.
    for k,v in y.items():
        if k not in x:continue
        if v is None:assert x[k] is None
        elif isinstance(v,(float,int)):assert abs(x[k]-v)<=tol,(k,x[k],v)

def gate(a,b):
    return {'false_nonincrease':b['false_selected']<=a['false_selected']+1e-12,'zero_miss':b['missed_feasible']<=1e-12}

def average(cells,kind,mode):
    v=[x[kind][mode] for x in cells]
    q={k:float(np.mean([x[k] for x in v])) for k in v[0] if k!='conditional_regret'}
    q['conditional_regret']=q['regret_mass']/q['safe_mass'] if q['safe_mass']>0 else None
    return q

def eqgate(a,b):
    return {'safe_optimal_non_decrease':b['safe_optimal']+1e-12>=a['safe_optimal'],
            'conditional_regret_nonincrease':a['conditional_regret'] is not None and b['conditional_regret'] is not None and b['conditional_regret']<=a['conditional_regret']+1e-12}

def main():
    result={};vth_prev=json.loads((HERE.parent/'vth_stress/vth_edge_aggregate.json').read_text())['cells']
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        assert len(d)==1200 and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00' and d.design_id.is_unique
        prev=json.loads((HERE.parent/f'bounded/smooth_{p}/metrics.json').read_text())
        for v in ('lowW','joint','random','lowVth','highVth'):
            old=v in ('lowW','joint','random')
            h=r.split(d,v) if old else (d.Vth0<=d.Vth0.quantile(.2) if v=='lowVth' else d.Vth0>=d.Vth0.quantile(.8))
            tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            assert set(tr.design_id).isdisjoint(te.design_id)
            assert set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy())))
            pred=old_preds(p,v,te) if old else rebuild_preds(tr,te,cols)
            x=evaluate(te,tr,pred)
            for kind in ('grid','continuum'):
                base_old=prev[v]['frontier'] if old else vth_prev[f'{p}_{v}']['frontier']
                for mode in ('anchor','B'):compare(x[kind][mode],base_old['smooth' if old and mode=='B' else mode][kind])
                x[kind]['gates_B_vs_anchor']=gate(x[kind]['anchor'],x[kind]['B']);x[kind]['gates_fallback_vs_anchor']=gate(x[kind]['anchor'],x[kind]['fallback'])
                x[kind]['gates_fallback_vs_B']=gate(x[kind]['B'],x[kind]['fallback'])
            result[f'{p}_{v}']={'held':len(te),'train':len(tr),'family':'original' if old else 'Vth',**x}
            print(p,v,{kind:{'activation':q['activation_mass'],'transition':q['transition'],'gates':q['gates_fallback_vs_anchor']} for kind,q in x.items()},flush=True)
    families={}
    for fam in ('original','Vth','all'):
        cs=[x for x in result.values() if fam=='all' or x['family']==fam]
        q={}
        for kind in ('grid','continuum'):
            q[kind]={mode:average(cs,kind,mode) for mode in ('anchor','B','fallback')}
            a=q[kind]['anchor'];b=q[kind]['B'];f=q[kind]['fallback']
            for n,x,y in [('B_vs_anchor',a,b),('fallback_vs_anchor',a,f),('fallback_vs_B',b,f)]:
                g=eqgate(x,y);q[kind]['gates_'+n]=g
                q[kind]['all_pass_'+n]=bool(all(g.values()) and all(all(cell[kind]['gates_'+n].values()) for cell in cs))
            q[kind]['activation_mass_equal_cell']=float(np.mean([x[kind]['activation_mass'] for x in cs]))
        families[fam]=q
    out={'cells':result,'equal_cell':families,'prior_parity':'all anchor/B metrics agree to 1e-10'}
    print(json.dumps(out,indent=2,allow_nan=False))
    (HERE/'fallback_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
