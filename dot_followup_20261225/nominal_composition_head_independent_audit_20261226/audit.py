"""Independent closed-form Ridge reproduction of locked held composition."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.linalg import solve
from pathlib import Path
from itertools import combinations_with_replacement,combinations
import hashlib,json
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
DATA=next((BASE.parent/'track1_in/extracted').iterdir())/'data'
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
BUDGET={'R':['Rc','Rv','Rx'],'C':['Cgc','Cfr','Cis']}
ARMS=('fixed_mean','linear_alr','quadratic_alr')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fold_ids(ids,p):
    n=len(ids)
    z=np.empty(n,dtype=np.int64)
    order=sorted(range(n),key=lambda j:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{ids[j]}'.encode()).digest())
    z[order]=np.arange(n)%5
    assert np.array_equal(np.bincount(z,minlength=5),np.full(5,240))
    return z
def scale_train(tr,te):
    mu=np.mean(tr,axis=0);s=np.std(tr,axis=0,ddof=0)
    assert np.isfinite(mu).all()and np.isfinite(s).all()and (s>0).all()
    return (tr-mu)/s,(te-mu)/s
def polynomial(x,degree):
    if degree==1:return x
    assert degree==2
    cross=np.column_stack([x[:,j]*x[:,k]for j,k in combinations_with_replacement(range(8),2)])
    return np.column_stack((x,cross))
def train_predict(xtr,xte,ytr,degree):
    x,y=scale_train(xtr,xte)
    f,g=scale_train(polynomial(x,degree),polynomial(y,degree))
    # Ridge with intercept: center and solve alpha=1 SPD normal equations.
    mu=f.mean(0);v=ytr.mean(0)
    fc=f-mu;yc=ytr-v
    M=fc.T@fc+np.eye(fc.shape[1])
    b=solve(M,fc.T@yc,assume_a='pos')
    logits=np.column_stack(((g-mu)@b+v,np.zeros(len(g))))
    prob=np.exp(logits-logits.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    return prob
def clr(q):
    w=np.log(q)
    return w-w.mean(axis=1,keepdims=True)
def ranks(truth,pred):
    # Explicit tie abstention for all ranking diagnostics.
    top_t=(truth==truth.max(1,keepdims=True)).sum(1)==1
    top_p=(pred==pred.max(1,keepdims=True)).sum(1)==1
    top_ok=top_t&top_p
    top_correct=int(np.sum(top_ok&(truth.argmax(1)==pred.argmax(1))))
    sort_t=np.sort(truth,axis=1);sort_p=np.sort(pred,axis=1)
    all_ok=np.all(np.diff(sort_t,axis=1)!=0,axis=1)&np.all(np.diff(sort_p,axis=1)!=0,axis=1)
    order_correct=int(np.sum(all_ok&np.all(np.argsort(truth,axis=1)==np.argsort(pred,axis=1),axis=1)))
    pair_ok=pair_agree=0
    for a,b in combinations(range(3),2):
        ts=np.sign(truth[:,a]-truth[:,b]);ps=np.sign(pred[:,a]-pred[:,b]);eligible=(ts!=0)&(ps!=0)
        pair_ok+=int(eligible.sum());pair_agree+=int(np.sum(eligible&(ts==ps)))
    def report(correct,eligible,total):return dict(correct=correct,applicable=eligible,abstained=total-eligible,agreement=correct/eligible if eligible else None)
    return dict(unique_top1=report(top_correct,int(top_ok.sum()),len(truth)),strict_full_order=report(order_correct,int(all_ok.sum()),len(truth)),strict_pairs=report(pair_agree,pair_ok,len(truth)*3))
def metrics(y,h):
    assert y.shape==h.shape and y.shape[1]==3
    valid=np.isfinite(h).all(1)&np.all(h>0,axis=1)
    residual=float(np.max(np.abs(h.sum(1)-1)))
    assert residual<=1e-12,'invalid normalization beyond arithmetic tolerance'
    assert valid.all(),'invalid held fraction'
    ae=np.abs(h-y)
    return dict(MAF_pp=float(100*ae.mean()),component_MAE_pp=(100*ae.mean(0)).tolist(),rowMAF_p95_pp=float(100*np.quantile(ae.mean(1),.95)),
                Aitchison_mean=float(np.linalg.norm(clr(h)-clr(y),axis=1).mean()),invalid=int((~valid).sum()),normalization_residual_max=residual,held_ranks=ranks(y,h))
def main():
    reports={};hashes={};fold_gates=[];pooled_gates=[]
    for p in 'np':
        path=DATA/f'device_train_{p}.csv';hashes[p]=sha(path)
        d=pd.read_csv(path,usecols=['design_id','type',*GEO,*BUDGET['R'],*BUDGET['C']],dtype={'design_id':str})
        assert len(d)==1200 and d.design_id.is_unique and not d[GEO].duplicated().any()
        assert d.type.nunique()==1
        x=d[GEO].to_numpy(float)
        l=[0,1,2,3,4,7]
        assert np.isfinite(x).all()and (x[:,l]>0).all()
        x[:,l]=np.log(x[:,l])
        z=fold_ids(d.design_id.to_numpy(),p);reports[p]={}
        for b,cols in BUDGET.items():
            raw=d[cols].to_numpy(float);assert np.isfinite(raw).all()and (raw>0).all()
            y=raw/raw.sum(1,keepdims=True)
            target=np.log(raw[:,:2]/raw[:,2,None])
            predictions={k:np.empty_like(y)for k in ARMS}
            seen=np.zeros(len(y),int);folds=[]
            for j in range(5):
                test=z==j;train=~test;assert test.sum()==240 and train.sum()==960
                assert set(d.design_id[test]).isdisjoint(set(d.design_id[train]))
                assert set(map(tuple,x[test])).isdisjoint(set(map(tuple,x[train])))
                seen[test]+=1
                predictions['fixed_mean'][test]=np.broadcast_to(y[train].mean(0),(240,3))
                predictions['linear_alr'][test]=train_predict(x[train],x[test],target[train],1)
                predictions['quadratic_alr'][test]=train_predict(x[train],x[test],target[train],2)
                ms={k:metrics(y[test],q[test])for k,q in predictions.items()}
                gate=bool(ms['quadratic_alr']['MAF_pp']<=1.01*ms['fixed_mean']['MAF_pp'])
                fold_gates.append(gate)
                folds.append({'fold':j,'metrics':ms,'quadratic_vs_fixed_fold_gate':gate})
            assert np.all(seen==1)
            pool={k:metrics(y,q)for k,q in predictions.items()}
            reduction=1-pool['quadratic_alr']['MAF_pp']/pool['fixed_mean']['MAF_pp']
            gate=bool(reduction>=.20)
            pooled_gates.append(gate)
            reports[p][b]={'pool':pool,'folds':folds,'quadratic_relative_reduction':reduction,'quadratic_pooled_gate':gate}
    result={'scope':'Independent same-fold held reported noisy CP fraction only; no model adaptation, no curve/circuit/scorer claims or physical truth. Secondary held component ranks exact-tie abstention descriptive.', 'lock_sha256':sha(HERE/'LOCK.md'),'primary_lock_sha256':sha(BASE/'nominal_composition_head_20261226'/'LOCK.md'),'source_sha256':sha(Path(__file__)),'provided_nominal_train_sha256_by_pol':hashes,'pooled_gate_pass':sum(pooled_gates),'pooled_gate_total':len(pooled_gates),'fold_gate_pass':sum(fold_gates),'fold_gate_total':len(fold_gates),'reports':reports}
    with (HERE/'aggregate.json').open('x')as z:json.dump(result,z,indent=2,allow_nan=False);z.write('\n')
    print(json.dumps({'pooled_gates':[sum(pooled_gates),len(pooled_gates)],'fold_gates':[sum(fold_gates),len(fold_gates)],'pooled':{p:{b:{k:(v['MAF_pp'],v['held_ranks']['unique_top1']['agreement'],v['held_ranks']['strict_full_order']['agreement'],v['held_ranks']['strict_pairs']['agreement'])for k,v in q['pool'].items()}for b,q in r.items()}for p,r in reports.items()}},allow_nan=False))
if __name__=='__main__':main()
