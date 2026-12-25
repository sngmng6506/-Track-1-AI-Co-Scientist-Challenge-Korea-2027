"""Fixed cosine support gate for frozen scalar latent-RBF residual."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
from latent_kernel import (r,c,invert_vt,bounds,encode,decode_smooth,ids,VDD,need,ALPHA,LAMBDA,
                           StandardScaler,PolynomialFeatures,Ridge,pdist,cdist,cho_factor,cho_solve,
                           summarize,gates,pooled)
MODELS=('B','B_RBF','B_support')
def fit_support(tr,te,cols):
    # Exactly same frozen B train pipeline, plus a fixed residual-KRR scalar head.
    s=StandardScaler().fit(r.feature_raw(tr));x=s.transform(r.feature_raw(tr));xh=s.transform(r.feature_raw(te))
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    z,_=c.recover(tr,cols);sh=r.shares(tr);rz=z-c.offset(tr,True);sc=StandardScaler().fit(rz);md=Ridge(alpha=ALPHA).fit(X,sc.transform(rz));base=sc.inverse_transform(md.predict(Xh))+c.offset(te,True)
    l,h=bounds(r.decode(z,tr.W.to_numpy(),sh),ids,VDD);y=tr[cols[14]].to_numpy();t=encode(y,l,h)
    need(np.max(np.abs(decode_smooth(t,l,h)-y))<1e-9,'train roundtrip')
    ys=StandardScaler().fit(t[:,None]);target=ys.transform(t[:,None]);head=Ridge(alpha=ALPHA).fit(X,target)
    trend=head.predict(Xh).reshape(-1,1);e=target-head.predict(X).reshape(-1,1);need(e.shape==(len(tr),1) and trend.shape==(len(te),1),'scalar target shape')
    d=pdist(x,'euclidean');d=d[d>0];need(len(d)>0 and np.isfinite(d).all(),'pair distances')
    ell=float(np.median(d));K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));H=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2));K.flat[::len(K)+1]+=LAMBDA
    sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True);res=H@sol
    # Freeze support from train geometry alone; the residual head is unchanged.
    train_dist=cdist(x,x,'euclidean')
    np.fill_diagonal(train_dist,np.inf)
    nn=train_dist.min(axis=1)
    a,b=np.quantile(nn,[.9,.99])
    qdist=cdist(xh,x,'euclidean').min(axis=1)
    need(np.isfinite(nn).all() and np.isfinite(qdist).all() and np.isfinite(a) and np.isfinite(b) and a<b,'invalid train q90/q99 support gate')
    w=(1+np.cos(np.pi*np.clip((qdist-a)/(b-a),0,1)))/2
    need(np.isfinite(w).all() and np.all((w>=0)&(w<=1)) and np.all(w[qdist<=a]==1) and np.all(w[qdist>=b]==0),'invalid taper')
    support={'train_nn_q90':float(a),'train_nn_q99':float(b),'held_nn_quantiles':[float(v) for v in np.quantile(qdist,[0,.25,.5,.75,.9,.99,1])],
             'gate_weight_mean':float(w.mean()),'gate_weight_quantiles':[float(v) for v in np.quantile(w,[0,.25,.5,.75,1])],
             'full_weight':int((w==1).sum()),'zero_weight':int((w==0).sum()),'partial_weight':int(((w>0)&(w<1)).sum()),
             'held_gated_correction_rms_standardized':float(np.sqrt(np.mean((w[:,None]*res)**2)))}
    diag={'support':support,'ell':ell,'lambda':LAMBDA,'alpha':ALPHA,'train_residual_rms_standardized':float(np.sqrt(np.mean(e**2))),
          'held_correction_rms_standardized':float(np.sqrt(np.mean(res**2))),
          'normal_equation_max_abs_residual':float(np.max(np.abs(K@sol-e)))}
    lh=bounds(r.decode(base,te.W.to_numpy(),sh),ids,VDD);arms={};errors={}
    for arm,u in zip(MODELS,(trend,trend+res,trend+w[:,None]*res)):
        try:
            lat=ys.inverse_transform(u.reshape(-1,1)).ravel();yp=decode_smooth(lat,*lh)
            need(np.all(lh[0]<yp) and np.all(yp<lh[1]),'non-strict bracket')
            cp,di=invert_vt(base,te.W.to_numpy(),sh,yp)
            diag[arm]=di;need(cp is not None and di['other6_bitwise_equal'],'invalid inversion')
            need(np.array_equal(cp[:,1:],base[:,1:]),'other six CP changed')
            de=r.decode(cp,te.W.to_numpy(),sh)
            need(all(np.isfinite(de[k]).all() and (de[k]>0).all() for k in r.CP_KEYS),'invalid CP')
            need((de['n']>=1).all(),'invalid n')
            need((de['Vt0']>1e-9).all() and (de['Vt0']<2.).all(),'invalid Vt0')
            curves=r.forward(cp,te.W.to_numpy(),sh);arms[arm]=(cp,curves)
        except ValueError as exc:errors[arm]=str(exc)
    if len(arms)==len(MODELS):
        need(all(np.array_equal(arms['B'][0][:,1:],arms[k][0][:,1:]) for k in MODELS[1:]),'B other6 mismatch')
        diag['other_six_bitwise_equal_B']=True
    return arms,diag,errors

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def masks(d):
    old={v:r.split(d,v) for v in ('lowW','joint','random')}
    old.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
    low=lambda x:(x<=x.quantile(.3)).to_numpy()
    high=lambda x:(x>=x.quantile(.7)).to_numpy()
    corner={'lowLg_lowTis':low(d.Lg)&low(d.Tis),'lowLg_highTis':low(d.Lg)&high(d.Tis),
            'highLg_lowTis':high(d.Lg)&low(d.Tis),'highLg_highTis':high(d.Lg)&high(d.Tis)}
    need(np.all(np.sum(np.stack(list(corner.values())),axis=0)<=1),'corner masks overlap')
    obs=[]
    for label,h in corner.items():
        keys=set(map(tuple,d.loc[h,r.GEO].to_numpy()))
        corner[label]=np.array([tuple(x) in keys for x in d[r.GEO].to_numpy()])
    return old,corner

def main():
    ref10=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text())
    ref8=json.loads((HERE.parent/'latent_kernel_two_axis'/'two_axis_aggregate.json').read_text())
    cells={};qq={};groups={'old10':[],'corner8':[]}
    for pol in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{pol}.csv')
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','input schema')
        old,corner=masks(d)
        for k,maskset,ref in [('old10',old,ref10),('corner8',corner,ref8)]:
            for v,h in maskset.items():
                label=f'{pol}_{v}';groups[k].append(label)
                tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
                need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'held leak')
                need(len(te)>=30,'insufficient held')
                arms,diag,err=fit_support(tr,te,cols)
                rec={'train':len(tr),'held':len(te),'diagnostic':diag,'errors':err,'models':{}}
                for arm,(_,f) in arms.items():
                    try:rec['models'][arm],qq[(label,arm)]=summarize(tr,te,cols,f)
                    except ValueError as exc:rec['errors'][arm]=str(exc)
                fp={}
                for arm in MODELS[:2]:
                    if arm in rec['models']:
                        fp[arm]=max(abs(rec['models'][arm][x]-ref['cells'][label]['models'][arm][x]) for x in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism'))
                        need(fp[arm]<=1e-10,'archived comparator mismatch '+label+' '+arm)
                rec['archived_fingerprint_max_abs']=fp
                rec['gates']={}
                for arm in MODELS[1:]:
                    if 'B' in rec['models'] and arm in rec['models']:
                        rec['gates'][arm]=gates(rec['models'][arm],rec['models']['B'])
                        rec['gates'][arm]['other_six_exact']=bool(np.array_equal(arms['B'][0][:,1:],arms[arm][0][:,1:]))
                    else:rec['gates'][arm]={'complete':False}
                cells[label]=rec
                print(label,json.dumps({'errors':rec['errors'],'metrics':{a:{j:z[j] for j in ('IV','CV','p95_Ioff','p95_Ioff_optimism')} for a,z in rec['models'].items()},'support':diag['support'],'gates':rec['gates']},allow_nan=False),flush=True)
    groups['all18']=groups['old10']+groups['corner8']
    agg={};count={}
    for label,ks in groups.items():
        count[label]={arm:{'cell_passes':sum(all(cells[k]['gates'][arm].values()) for k in ks),
                           'test_passes':sum(sum(cells[k]['gates'][arm].values()) for k in ks),
                           'test_total':sum(len(cells[k]['gates'][arm]) for k in ks),
                           'failure_codes':{k:[g for g,b in cells[k]['gates'][arm].items() if not b] for k in ks if not all(cells[k]['gates'][arm].values())}}
                      for arm in MODELS[1:]}
        if all(len(cells[k]['models'])==len(MODELS) for k in ks):
            a={arm:pooled(cells,ks,qq,arm) for arm in MODELS}
            eq={};comparisons={}
            for arm in MODELS[1:]:
                m=a[arm];base=a['B'];g={}
                for mode in ('grid','continuum'):
                    g[mode+'_safe_optimal_non_decrease']=m[mode]['safe_optimal']+1e-12>=base[mode]['safe_optimal']
                    g[mode+'_conditional_regret_nonincrease']=m[mode]['conditional_regret'] is not None and base[mode]['conditional_regret'] is not None and m[mode]['conditional_regret']<=base[mode]['conditional_regret']+1e-12
                eq[arm]={x:bool(v) for x,v in g.items()}
            a['decision_equal_gates_vs_B']=eq
            agg[label]=a
    result={'scope':'exploratory support-taper hypothesis on 18 reused TRAIN views; no new labels, no MC, no adoption',
            'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'frozen_source_sha256':sha(HERE.parent/'latent_kernel'/'latent_kernel.py'),
            'cells':cells,'aggregate':agg,'gate_counts':count}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(agg,allow_nan=False),flush=True)
if __name__=='__main__':main()
