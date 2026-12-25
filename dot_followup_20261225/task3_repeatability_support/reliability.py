"""Fixed-design Task3 sample SD rank reliability and nominal input support only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import norm,spearmanr,kendalltau
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_supported_pool'))
from pool import KIT,KEYS,transform
from mbcfet_kit.compact import BOUNDS,NSH,process_ok
from mbcfet_kit.variation import L
N_SPLITS=256
SEED=271266
ZERO_ERROR=.30
AXES=('Lg','Tsh','W','Tis')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(z):
    z=np.asarray(z,float)
    return {k:float(v) for k,v in [('min',z.min()),('median',np.median(z)),('mean',z.mean()),('max',z.max())]}
def score(e):return 100*max(0,1-e/ZERO_ERROR)
def load_data(p):
    d=pd.read_csv(KIT/'data'/f'mc_samples_train_{p}.csv',usecols=['design_id','sample','Vtsat'])
    assert len(d)==3200 and d.design_id.nunique()==80 and not d.duplicated(['design_id','sample']).any()
    s=d.pivot(index='design_id',columns='sample',values='Vtsat').sort_index()
    assert list(s.columns)==list(range(40)) and s.shape==(80,40) and np.isfinite(s.to_numpy()).all()
    g=pd.read_csv(KIT/'data'/f'mc_train_{p}_inputs.csv'); t=pd.read_csv(KIT/'data'/f'mc_test_{p}_inputs.csv')
    assert len(g)==80 and len(t)==20 and set(g.design_id)==set(s.index)
    assert g.design_id.is_unique and t.design_id.is_unique
    tr=g.set_index('design_id').loc[s.index,KEYS].to_numpy(float)
    te=t[KEYS].to_numpy(float)
    dev=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=KEYS)[KEYS].to_numpy(float)
    y=s.to_numpy()
    assert tr.shape==(80,8) and te.shape==(20,8) and dev.shape==(1200,8)
    assert all(np.isfinite(z).all() for z in (tr,te,dev)) and (y.std(1,ddof=1)>0).all()
    return y,tr,te,dev

def rank_metrics(a,b,f):
    a=np.asarray(a,float);b=np.asarray(b,float);f=np.asarray(f,float);n=len(a)
    assert a.shape==b.shape==f.shape and (np.c_[a,b,f]>0).all()
    rAB=float(np.mean(np.abs(a/b-1)))
    rBA=float(np.mean(np.abs(b/a-1)))
    fA=float(np.mean(np.abs(f/a-1)))
    fB=float(np.mean(np.abs(f/b-1)))
    aorder=np.argsort(a,kind='stable');border=np.argsort(b,kind='stable')
    k=n//5
    top=len(set(aorder[-k:])&set(border[-k:]))/k
    bottom=len(set(aorder[:k])&set(border[:k]))/k
    i,j=np.triu_indices(n,1)
    sa=np.sign(a[i]-a[j]);sb=np.sign(b[i]-b[j])
    valid=(sa!=0)&(sb!=0);agree=sa==sb
    rel=np.maximum(f[i],f[j])/np.minimum(f[i],f[j])-1
    out={'sym_relative_disagreement_pct':100*(rAB+rBA)/2,'A_vs_B_MARE_pct':100*rAB,'B_vs_A_MARE_pct':100*rBA,
         'full_vs_half_dependent_MARE_pct':100*(fA+fB)/2,
         'A_vs_B_illustrative_score_pct':score(rAB),'B_vs_A_illustrative_score_pct':score(rBA),'full_vs_half_dependent_illustrative_score_pct':(score(fA)+score(fB))/2,
         'spearman':float(spearmanr(a,b).statistic),'kendall_tau_b':float(kendalltau(a,b).statistic),
         'strict_pair_agree_pct':100*float(agree[valid].mean()),'strict_pair_denominator':int(valid.sum()),'pairs_excluded_ties':int((~valid).sum()),
         'top_quintile_overlap_pct':100*top,'bottom_quintile_overlap_pct':100*bottom,
         'mean_signed_log_ratio':float(np.mean(np.log(a/b))),'mean_sample_variance_ratio':float(np.mean((a/b)**2))}
    for name,m in [('lt10',rel<.1),('10to20',(rel>=.1)&(rel<.2)),('ge20',rel>=.2)]:
        mask=m&valid
        assert mask.sum()>0
        out['full40_gap_'+name+'_pair_count']=int(mask.sum())
        out['full40_gap_'+name+'_strict_agree_pct']=100*float(agree[mask].mean())
    return out

def sd(Y):return Y.std(1,ddof=1)
def partitions(y,rng):
    n=len(y);aa=[];bb=[]
    for i in range(N_SPLITS):
        idx=np.stack([rng.permutation(40) for _ in range(n)])
        v=np.take_along_axis(y,idx,axis=1)
        aa.append(sd(v[:,:20]));bb.append(sd(v[:,20:]))
    return np.stack(aa),np.stack(bb)

def support(ref,test):
    assert ref.shape[1]==test.shape[1]==len(KEYS)
    a=transform(ref);b=transform(test)
    mu=a.mean(0);std=a.std(0);assert (std>0).all()
    x=(a-mu)/std;y=(b-mu)/std
    D=cdist(x,x);np.fill_diagonal(D,np.inf)
    loo=D.min(1);q=float(np.quantile(loo,.9))
    testD=cdist(y,x).min(1)/q
    inside=(test>=ref.min(0))&(test<=ref.max(0))
    exact=(test[:,None,:]==ref[None,:,:]).all(2).any(1)
    return {'reference_rows':len(ref),'target_rows':len(test),'reference_LOO_q90':q,
            'ratio_stats':stats(testD),'count_ratio_le1':int((testD<=1+1e-12).sum()),
            'count_exact_match':int(exact.sum()),'count_all_axes_within_reference_range':int(inside.all(1).sum()),
            'per_axis_outside_reference_range_count':{k:int((~inside[:,j]).sum()) for j,k in enumerate(KEYS)}}

def geometry_stats(g):
    box=np.array([BOUNDS[k] for k in KEYS]);ok=((g>=box[:,0])&(g<=box[:,1])).all(1)
    proc=process_ok(dict(zip(KEYS,g.T)))
    mass=np.ones(len(g))
    for axis in AXES:
        z=g[:,KEYS.index(axis)];lo,hi=BOUNDS[axis];s=L[axis+'_nm']
        mass*=norm.cdf((hi-z)/s)-norm.cdf((lo-z)/s)
    area=2*NSH*(g[:,KEYS.index('W')]+g[:,KEYS.index('Tsh')])*g[:,KEYS.index('Lg')]*1e-6
    return dict(input_rows=len(g),nominal_box_legal=int(ok.sum()),nominal_contact_rule_pass=int(proc.sum()),
                nominal_box_exit_probability_pct_stats=stats(100*(1-mass)),area=area)

def main():
    for line in (HERE/'PRIOR_LOCK.sha256').read_text().splitlines():
        dg,p=line.split(maxsplit=1);assert sha(HERE/p)==dg
    prior=json.loads((HERE.parent/'decision_followup/task3_sd_resolution_aggregate.json').read_text())
    rng=np.random.default_rng(SEED)
    allY={};randomparts={};fixedparts={};supports={}
    for p in 'np':
        y,tr,te,dev=load_data(p)
        full=sd(y);even=sd(y[:,0::2]);odd=sd(y[:,1::2])
        old=float(np.mean(.5*(np.abs(even/odd-1)+np.abs(odd/even-1))))
        assert np.isclose(old,prior['empirical_pol'][p]['mean']['bidirectional'],rtol=0,atol=1e-12)
        allY[p]=full;randomparts[p]=partitions(y,rng);fixedparts[p]=(sd(y[:,:20]),sd(y[:,20:]))
        t=geometry_stats(te);r=geometry_stats(tr)
        ar=t.pop('area');br=r.pop('area')
        supports[p]={'MC_train_ref':support(tr,te),'nominal_device_train_ref':support(dev,te),
                     'MC_train_inputs':r,'MC_test_inputs':t,'area_test_to_train_median_ratio':float(np.median(ar)/np.median(br))}
    reports={}
    for k in ['n','p','all']:
        ps='np' if k=='all' else k
        full=np.concatenate([allY[p] for p in ps])
        fA=np.concatenate([fixedparts[p][0] for p in ps]);fB=np.concatenate([fixedparts[p][1] for p in ps])
        rA=np.concatenate([randomparts[p][0] for p in ps],axis=1);rB=np.concatenate([randomparts[p][1] for p in ps],axis=1)
        f=rank_metrics(fA,fB,full)
        rr=[rank_metrics(a,b,full) for a,b in zip(rA,rB)]
        q={key:{'mean':float(np.mean(z)),**dict(zip(['p05','median','p95'],map(float,np.quantile(z,[.05,.5,.95]))))} for key in rr[0] for z in [[v[key] for v in rr]]}
        reports[k]={'group_count':len(full),'contiguous_20_20':f,'random_balanced_20_20':q}
        print(k,'contiguous',f['sym_relative_disagreement_pct'],f['spearman'],f['strict_pair_agree_pct'],
              'random means',q['sym_relative_disagreement_pct']['mean'],q['spearman']['mean'],q['strict_pair_agree_pct']['mean'],flush=True)
    pub={'scope':'No new data or model fit. Supplied finite 40 observations per fixed training group partitioned, not duplicate simulation. Random partitions dependent; no population CI/upper score ceiling. Official MC holdout geometry only. Exact previous odd/even relative disagreement reproduced for each polarity. Illustrative score linear with .30 zero-point, not scorer verification.',
         'seed':SEED,'random_partitions':N_SPLITS,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
         'rank_reliability':reports,'test_input_support':supports,
         'illustrative_score_lost_pp_for_extra_10_relative_error_pp_on_one_of40':100*(.1/40)/ZERO_ERROR}
    (HERE/'aggregate.json').write_text(json.dumps(pub,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
