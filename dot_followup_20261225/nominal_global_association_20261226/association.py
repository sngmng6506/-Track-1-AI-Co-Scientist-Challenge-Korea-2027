"""Prelocked nominal-input association audit; no predictor or target scoring."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json, hashlib
import numpy as np,pandas as pd
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
KIT=next((ROOT/'track1_in'/'extracted').iterdir())
F=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
Y=['logId_vd0.65_vg0.00','Id_vg0.65_vd0.650','Cgg_vd0_vg0.65','Vtsat']
OUT=['off_log10_A','Ion_A','Cgg_on_F','Vtsat_V']
BOOT=1024
SEED={'n':271390,'p':271391}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rho(x,y):
    a=rankdata(x,axis=0,method='average'); b=rankdata(y,axis=0,method='average')
    a-=a.mean(0); b-=b.mean(0)
    na=np.sqrt(np.sum(a**2,axis=0)); nb=np.sqrt(np.sum(b**2,axis=0))
    assert (na>0).all() and (nb>0).all()
    return (a/na).T@(b/nb)

def ranks(x):
    # axis0 features descending, stable original ordering
    o=np.argsort(-x,axis=0,kind='stable'); return np.argsort(o,axis=0,kind='stable')+1

def ordered(v,descending=True):
    o=np.argsort(-v if descending else v,kind='stable')
    return [F[i] for i in o]

def eta_corrected(x,y):
    n=len(x);rank=rankdata(x,axis=0,method='average')
    b=np.floor((rank-.5)/n*10).astype(int)
    assert (b>=0).all() and (b<10).all()
    z=y-y.mean(0); total=(z**2).sum(0)
    assert (total>0).all()
    out=np.empty((x.shape[1],y.shape[1]))
    for j in range(x.shape[1]):
        assert set(b[:,j])==set(range(10))
        counts=np.bincount(b[:,j],minlength=10)
        sums=np.stack([np.bincount(b[:,j],weights=z[:,q],minlength=10) for q in range(y.shape[1])],axis=1)
        eta=((sums**2)/counts[:,None]).sum(0)/total
        assert (eta<=1+1e-12).all() and (eta>=0).all()
        out[j]=1-(1-eta)*(n-1)/(n-10)
    return out

def input_diag(x):
    r=rho(x,x); i,j=np.unravel_index(np.argmax(np.abs(r)*np.triu(np.ones_like(r),1)),r.shape)
    return {'max_abs_pairwise_Spearman':float(abs(r[i,j])),'largest_pair':[F[i],F[j]],
            'signed_rho':float(r[i,j]),'input_corr_matrix':r.tolist(),
            'unique_levels':{k:int(len(np.unique(x[:,i]))) for i,k in enumerate(F)},
            'unique_designs':int(len(np.unique(x,axis=0)))}

def one(p):
    path=KIT/'data'/f'device_train_{p}.csv'
    d=pd.read_csv(path,usecols=['design_id','type']+F+Y)
    assert len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all()
    x=d[F].to_numpy(float);y=d[Y].to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(y).all() and (y[:,1:3]>0).all()
    diag=input_diag(x); assert diag['unique_designs']==1200
    raw=rho(x,y); order=np.argsort(-abs(raw),axis=0,kind='stable')
    eta=eta_corrected(x,y)
    lmask=43-x[:,F.index('Lg')]-2*x[:,F.index('Tsp')]>=10
    assert lmask.sum()=={'n':1184,'p':1179}[p]
    legal=rho(x[lmask],y[lmask])
    rng=np.random.default_rng(SEED[p]); draws=np.empty((BOOT,8,4)); brank=np.empty((BOOT,8,4),int)
    for i in range(BOOT):
        q=rng.integers(0,len(x),size=len(x))
        r=rho(x[q],y[q]);draws[i]=r;brank[i]=ranks(abs(r))
    # rankdata ties checked; rank exact ties extremely unlikely but explicitly record counts.
    outcome={}
    for j,n in enumerate(OUT):
        a,b=order[:2,j]
        r=raw[:,j]
        tie_full=int(len(r)-len(np.unique(abs(r))))
        ptop=float((brank[:,a,j]==1).mean())
        lo,hi=np.quantile(draws[:,a,j],[.025,.975])
        rank7=[f for f in ordered(abs(r)) if f!='W']
        idx7=[i for i in range(8) if F[i]!='W']
        r7=brank[:,:,j]
        b7=np.argsort(-abs(draws[:,idx7,j]),axis=1,kind='stable')[:,0]
        w7=int(idx7.index(F.index(rank7[0])))
        outcome[n]={'full_order_abs_rho':ordered(abs(r)),'knob7_order_abs_rho':rank7,
          'rank7_top1_resample_frequency':float((b7==w7).mean()),
          'full_winner':F[a],'runner_up':F[b],'winner_top1_frequency':ptop,
          'winner_outranks_runner_frequency':float((abs(draws[:,a,j])>abs(draws[:,b,j])).mean()),
          'full_top1_descriptive_gate':bool(abs(r[a])>=.15 and ptop>=.9 and lo*hi>0),
          'full_exact_abs_ties_count':tie_full,
          'legal_subset_order_abs_rho':ordered(abs(legal[:,j])),
          'binned_adjusted_eta2_order':ordered(eta[:,j]),
          'by_feature':{name:{'signed_rho':float(r[i]),'row_bootstrap_rho_quantiles':np.quantile(draws[:,i,j],[.025,.5,.975]).tolist(),
              'rank_quantiles':np.quantile(brank[:,i,j],[.025,.5,.975],method='nearest').astype(int).tolist(),
              'top1_frequency':float((brank[:,i,j]==1).mean()),'top3_frequency':float((brank[:,i,j]<=3).mean()),
              'legal_subset_rho':float(legal[i,j]),'binned_adjusted_eta2':float(eta[i,j])} for i,name in enumerate(F)}}
    return {'rows':len(d),'contact_legal_rows':int(lmask.sum()),'input_diag':diag,'outcomes':outcome}
def main():
    result={'scope':'observed simulator-generated training rows only; rank associations, not causal/Sobol/official knob ranking; no data generator or model used',
      'seed':SEED,'bootstrap_memberships':BOOT,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
      'features':F,'outcomes':dict(zip(OUT,Y)),
      'by_polarity':{p:one(p) for p in 'np'}}
    out=HERE/'aggregate.json';assert not out.exists()
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for p,r in result['by_polarity'].items():
        for o,m in r['outcomes'].items():
            x=m['full_winner'];y1=m['runner_up']
            print(p,o,'top',x,'rho',m['by_feature'][x]['signed_rho'],'runner',y1,m['by_feature'][y1]['signed_rho'],
                'top-frequency',m['winner_top1_frequency'],'gate',m['full_top1_descriptive_gate'],'legal',m['legal_subset_order_abs_rho'][:3],
                'eta',m['binned_adjusted_eta2_order'][:3],'7-top',m['knob7_order_abs_rho'][0],m['rank7_top1_resample_frequency'])
if __name__=='__main__':main()
