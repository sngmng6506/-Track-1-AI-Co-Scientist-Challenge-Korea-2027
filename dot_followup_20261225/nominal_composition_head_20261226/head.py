"""Prelocked explanation-only OOF composition heads, never carrier/circuit input."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
KIT=next((HERE.parent.parent/'track1_in'/'extracted').iterdir())
G=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
KNOBS=['Lg','Tsh','Tis','Tsp','ksp','logN','W']
BUDGET={'Rs':['Rc','Rv','Rx'],'Cside':['Cgc','Cfr','Cis']}
METHODS=('fixed_mean','linear_ALR','quadratic_ALR')
TIE=1e-12
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def feature(x):
    y=np.array(x,float,copy=True)
    ii=[0,1,2,3,4,7]
    assert np.isfinite(y).all() and (y[:,ii]>0).all()
    y[:,ii]=np.log(y[:,ii])
    return y
def fold_assignment(ids,p):
    o=np.argsort([hashlib.sha256(('ASK2027-Task1-OOF-v1:'+p+':'+str(i)).encode()).hexdigest() for i in ids],kind='stable')
    f=np.empty(len(ids),int);f[o]=np.arange(len(ids))%5
    assert np.bincount(f).tolist()==[240]*5
    return f
def fit_then_predict(xtr,xte,ftr,deg):
    sx=StandardScaler().fit(xtr)
    poly=PolynomialFeatures(deg,include_bias=False).fit(sx.transform(xtr))
    qtr=poly.transform(sx.transform(xtr)); qte=poly.transform(sx.transform(xte))
    s2=StandardScaler().fit(qtr)
    Y=np.log(ftr[:,:2]/ftr[:,2,None])
    ridge=Ridge(alpha=1.0,fit_intercept=True).fit(s2.transform(qtr),Y)
    t=ridge.predict(s2.transform(qte)); logits=np.column_stack((t,np.zeros(len(t))))
    e=np.exp(logits-logits.max(1,keepdims=True)); p=e/e.sum(1,keepdims=True)
    assert p.shape==(len(xte),3)
    assert np.isfinite(p).all() and (p>0).all() and np.allclose(p.sum(1),1,rtol=0,atol=1e-14)
    return p
def scores(z,a,fields):
    assert z.shape==a.shape and z.ndim==2 and z.shape[1]==3
    assert np.isfinite(z).all() and np.all(z>0) and np.all(a>0)
    assert np.allclose(z.sum(1),1,rtol=0,atol=1e-14)
    d=100*abs(z-a)
    clr=lambda x:np.log(x)-np.log(x).mean(1,keepdims=True)
    aa=np.linalg.norm(clr(z)-clr(a),axis=1)
    return {'MAF_pp':float(d.mean()),'per_component_MAE_pp':{c:float(d[:,i].mean())for i,c in enumerate(fields)},
      'p95_row_mean_abs_pp':float(np.quantile(d.mean(1),.95)),
      'mean_Aitchison':float(aa.mean()),'invalid_count':0}
def sgn(z):
    return np.where(abs(z)<=TIE,0,np.sign(z)).astype(int)
def new_diag():
    return {'contrast_memberships':0,'abs_error_sum_pp':0.,'material_true_sign_count':0,'sign_correct_count':0,
            'top_material_unique_true_count':0,'top_component_correct_count':0,'predicted_top_abstain_count':0,
            'strict_true_pair_order_count':0,'strict_rank_correct_count':0,'predicted_pair_tie_count':0}
def add_diag(ans,true,pred):
    assert true.shape==pred.shape==(3,)
    ans['contrast_memberships']+=3
    ans['abs_error_sum_pp']+=float(abs(pred-true).sum())
    mat=abs(true)>=1.
    ans['material_true_sign_count']+=int(mat.sum());ans['sign_correct_count']+=int((mat&(sgn(true)==sgn(pred))).sum())
    at=np.abs(true);ap=np.abs(pred)
    it=np.argsort(-at,kind='stable');ip=np.argsort(-ap,kind='stable')
    if at[it[0]]>=1. and at[it[0]]-at[it[1]]>TIE:
        ans['top_material_unique_true_count']+=1
        unique=ap[ip[0]]>TIE and ap[ip[0]]-ap[ip[1]]>TIE
        ans['predicted_top_abstain_count']+=int(not unique)
        ans['top_component_correct_count']+=int(unique and it[0]==ip[0])
    i,j=np.triu_indices(3,1)
    ta=sgn(at[i]-at[j]);pa=sgn(ap[i]-ap[j]);valid=ta!=0
    ans['strict_true_pair_order_count']+=int(valid.sum());ans['strict_rank_correct_count']+=int((valid&(ta==pa)).sum());ans['predicted_pair_tie_count']+=int((valid&(pa==0)).sum())
def finalize_diag(o):
    x=dict(o)
    x['mean_abs_contrast_error_pp']=x['abs_error_sum_pp']/x['contrast_memberships']
    for a,b,n in [('sign_correct_count','material_true_sign_count','material_sign_agreement'),('top_component_correct_count','top_material_unique_true_count','top_component_agreement'),('strict_rank_correct_count','strict_true_pair_order_count','strict_rank_agreement')]:
        x[n]=x[a]/x[b] if x[b] else None
    return x
def oracle_components(f,total):
    a=f[:,:2]*total[:,None]
    last=total-(a[:,0]+a[:,1])
    z=np.column_stack((a,last))
    assert np.isfinite(z).all() and (z>0).all()
    s=(z[:,0]+z[:,1])+z[:,2];err=abs(s/total-1)
    assert err.max()<=1e-15
    return z,{'rows':len(s),'exact_float_sum_count':int(np.sum(s==total)),'max_abs_relative_sum_error':float(err.max())}
def one(p):
    columns=[c for cc in BUDGET.values() for c in cc]
    d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id','type']+G+columns)
    assert len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all()
    raw=d[G].to_numpy(float);assert len(np.unique(raw,axis=0))==1200
    x=feature(raw)
    fold=fold_assignment(d.design_id,p)
    result={}
    for t,cc in BUDGET.items():
        cp=d[cc].to_numpy(float);assert np.isfinite(cp).all() and np.all(cp>0)
        total=cp.sum(1);a=cp/total[:,None]
        pool={m:np.full(a.shape,np.nan) for m in METHODS}
        rec={m:[]for m in METHODS}
        foldmetrics={}
        diag={m:{'fraction_share_contrast':new_diag(),'oracle_component_contrast':new_diag()} for m in METHODS}
        for k in range(5):
            h=fold==k;tr=~h;assert h.sum()==240 and tr.sum()==960
            assert set(map(tuple,raw[h])).isdisjoint(map(tuple,raw[tr]))
            train_f=a[tr];xtr=x[tr];xte=x[h]
            pred={'fixed_mean':np.broadcast_to(train_f.mean(0),(len(xte),3)).copy(),
                  'linear_ALR':fit_then_predict(xtr,xte,train_f,1),
                  'quadratic_ALR':fit_then_predict(xtr,xte,train_f,2)}
            m0={}
            for m,v in pred.items():
                # Held labels and totals first enter scoring here, never fit/predict.
                pool[m][h]=v;m0[m]=scores(v,a[h],cc)
                oracle,chk=oracle_components(v,total[h]);rec[m].append(chk)
                xx=raw[h]
                q=np.quantile(xx,[.25,.75],axis=0,method='linear')
                for knob in KNOBS:
                    j=G.index(knob);lo=xx[:,j]<=q[0,j];hi=xx[:,j]>=q[1,j]
                    assert not (lo&hi).any() and lo.sum()>0 and hi.sum()>0
                    fact=100.
                    true=fact*(a[h][hi].mean(0)-a[h][lo].mean(0))
                    pp=fact*(v[hi].mean(0)-v[lo].mean(0))
                    add_diag(diag[m]['fraction_share_contrast'],true,pp)
                    scale=100/total[h].mean()
                    truec=scale*(cp[h][hi].mean(0)-cp[h][lo].mean(0))
                    pc=scale*(oracle[hi].mean(0)-oracle[lo].mean(0))
                    add_diag(diag[m]['oracle_component_contrast'],truec,pc)
            m0['quad_noninferior_fold']=bool(m0['quadratic_ALR']['MAF_pp']<=1.01*m0['fixed_mean']['MAF_pp'])
            foldmetrics[str(k)]=m0
        pooled={m:scores(v,a,cc) for m,v in pool.items()}
        rel={m:float(1-pooled[m]['MAF_pp']/pooled['fixed_mean']['MAF_pp']) for m in METHODS[1:]}
        compat={m:{'rows':sum(v['rows']for v in q),'exact_float_sum_count':sum(v['exact_float_sum_count'] for v in q),
          'max_abs_relative_sum_error':max(v['max_abs_relative_sum_error'] for v in q)}for m,q in rec.items()}
        result[t]={'fold_metrics':foldmetrics,'pooled':pooled,'fraction_MAF_reduction_vs_fixed':rel,
          'quad_cell_gate_20pct':bool(rel['quadratic_ALR']>=.20),
          'quad_fold_gate_count':sum(v['quad_noninferior_fold']for v in foldmetrics.values()),
          'held_fraction_and_oracle_component_contrasts':{m:{k:finalize_diag(v)for k,v in q.items()}for m,q in diag.items()},
          'oracle_total_compatibility':compat}
    return result
def main():
    r={p:one(p) for p in 'np'}
    out={'scope':'explanation-only OOF fractions against reported noisy nominal CP labels; no nominal carrier fit/use/change, no simulation, oracle total contrasts eval-only and not deployable',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'by_pol':r,
      'quad_primary_cells_passing':sum(v['quad_cell_gate_20pct']for a in r.values() for v in a.values()),
      'quad_primary_folds_noninferior':sum(v['quad_fold_gate_count']for a in r.values() for v in a.values()),
      'adoption':False}
    q=HERE/'aggregate.json';assert not q.exists()
    q.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for p,a in r.items():
      for t,v in a.items():
        print(p,t,'MAF/Aitchison',{m:(z['MAF_pp'],z['mean_Aitchison'])for m,z in v['pooled'].items()},'reductions',v['fraction_MAF_reduction_vs_fixed'],'cells/folds',v['quad_cell_gate_20pct'],v['quad_fold_gate_count'])
        print('explanation',v['held_fraction_and_oracle_component_contrasts'])
        print('sum compatibility',v['oracle_total_compatibility'])
    print('primary',out['quad_primary_cells_passing'],out['quad_primary_folds_noninferior'])
if __name__=='__main__':main()
