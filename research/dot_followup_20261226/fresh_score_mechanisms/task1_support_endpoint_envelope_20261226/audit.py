"""Static retrospective support-bin endpoint error envelope audit. No model/MC."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json,math
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
P=HERE.parent
ROOT=P.parent
KIT=ROOT/'track1_in'/'extracted'/'2_참가자_스타터키트'
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
SUF=('logIoff','logIon','Ion_A','Id_lowgate_A','Cgg_F','Vtsat_V')
COL=('logId_vd0.65_vg0.00','logId_vd0.65_vg0.65','Id_vg0.65_vd0.650','Id_vg0.325_vd0.650','Cgg_vd0_vg0.65','Vtsat')
MODELS=('B_RBF','offset_RBF')
BINS=('low','medium','high')
EP=('Ioff_upper','Id_lowgate_lower','Id_full_lower','Cgg_upper')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def features(d):
    x=d[list(GEO)].to_numpy(float).copy()
    assert x.ndim==2 and x.shape[1]==8
    x[:,[0,1,2,3,4,7]]=np.log(x[:,[0,1,2,3,4,7]])
    assert np.isfinite(x).all()
    return x
def support(tr,te):
    s=StandardScaler().fit(features(tr))
    x=s.transform(features(tr)); h=s.transform(features(te))
    md=cdist(x,x);np.fill_diagonal(md,np.inf)
    nd=md.min(axis=1);d=cdist(h,x).min(axis=1)
    q=np.quantile(nd,[.5,.9])
    kd=cKDTree(x);nd2=kd.query(x,k=2)[0][:,1];d2=kd.query(h,k=1)[0];q2=np.quantile(nd2,[.5,.9])
    bins=np.searchsorted(q,d,side='left')
    bins2=np.searchsorted(q2,d2,side='left')
    assert np.allclose(nd,nd2,rtol=1e-13,atol=1e-13) and np.allclose(d,d2,rtol=1e-13,atol=1e-13) and np.array_equal(bins,bins2)
    assert np.isfinite(nd).all() and np.isfinite(d).all() and 0<q[0]<q[1]
    return bins,d/q[1]
def margin(e):
    assert len(e)>=1 and np.isfinite(e).all() and np.all(e>=0)
    rank=min(len(e),math.ceil((len(e)+1)*.95))
    z=float(np.partition(e,rank-1)[rank-1]);z2=float(sorted(map(float,e))[rank-1])
    assert z==z2
    return z
def state(j,ep,m):
    return {'n':int(m.sum()),'joint_median':float(np.median(j[m])),'joint_p95':float(np.quantile(j[m],.95)),'endpoint_adverse_p95':dict(zip(EP,map(float,np.quantile(np.maximum(0,ep[m]),.95,axis=0))))}
def score(j,w,b):
    out={'n':len(j),'miss_count':int((j>w).sum()),'miss_fraction':float((j>w).mean()),'mean_margin_log10':float(w.mean()),'mean_multiplier':float(np.mean(10**w))}
    # Independent scalar comparison and arithmetic on the same frozen rows.
    assert out['miss_count']==sum(1 for e,t in zip(j,w) if e>t)
    assert math.isclose(out['mean_margin_log10'],sum(map(float,w))/len(w),rel_tol=1e-13,abs_tol=1e-15)
    out['by_bin']={BINS[i]:{'n':int((b==i).sum()),'miss_count':int(((j>w)&(b==i)).sum()),'mean_margin_log10':float(w[b==i].mean())}for i in range(3)}
    return out
def paired(z):
    h=HERE.parent/'task1_oof_endpoint_handoff_20261227'
    m=json.loads((h/'PRIVATE_HANDOFF_MANIFEST.json').read_text())
    c=h/'PRIVATE_HELD_ENDPOINTS_NOT_SUBMISSION.csv'
    assert sha(c)==m['file_sha256'] and c.stat().st_size==m['file_bytes']
    assert m['fit_archive_parity'] and m['row_count']==2400
    assert all(sha(Path(q))==v for q,v in m['source_inputs_sha256'].items())
    if z is None:
        z=pd.read_csv(c,dtype={'design_id':str,'type':str},float_precision='round_trip')
    assert list(z)==m['columns'] and len(z)==2400 and not z[['type','design_id']].duplicated().any()
    keyhash=hashlib.sha256('\n'.join(f'{a}:{b}:{c}'for a,b,c in zip(z.type,z.design_id,z.fold)).encode()).hexdigest()
    assert keyhash==m['key_fold_order_sha256']
    return z,len(m['source_inputs_sha256'])
def main():
    z,verified=paired(None)
    result={'scope':'retrospective cross-verification of fixed TRAIN OOF, not prospective independent; no fit or new labels/simulation, no candidate change','source_input_digests_verified_count':verified,'endpoint_names':list(EP),'polarities':{}}
    orig={}
    for p in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv')
        assert len(d)==1200 and d.type.eq(p).all() and d.design_id.is_unique and not d[list(GEO)].duplicated().any()
        d['design_id']=d['design_id'].astype(str)
        keys=sorted(range(len(d)),key=lambda i:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}'.encode()).digest())
        folds=np.empty(len(d),int);folds[keys]=np.arange(len(d))%5
        assert np.array_equal(np.bincount(folds),np.full(5,240))
        q=z[z.type.eq(p)].set_index('design_id').loc[d.design_id]
        assert np.array_equal(q.fold.to_numpy(),folds) and np.array_equal(q[['true_'+s for s in SUF]].to_numpy(),d[list(COL)].to_numpy())
        b=np.full(len(d),-1,int);nr=np.zeros(len(d))
        for k in range(5):
            tr=d.loc[folds!=k];te=d.loc[folds==k];assert not tr.design_id.isin(te.design_id).any()
            sub,dr=support(tr,te);b[folds==k]=sub;nr[folds==k]=dr
        assert np.all(b>=0) and np.all(nr>0)
        true=q[['true_'+s for s in SUF]].to_numpy()
        assert np.isfinite(true).all() and np.all(true[:,2:5]>0)
        res={'bin_counts':dict(zip(BINS,map(int,np.bincount(b,minlength=3)))),'models':{}}
        for mod in MODELS:
            yp=q[[mod+'_'+s for s in SUF]].to_numpy()
            assert np.isfinite(yp).all() and np.all(yp[:,2:5]>0)
            ep=np.column_stack((true[:,0]-yp[:,0],np.log10(yp[:,3]/true[:,3]),np.log10(yp[:,2]/true[:,2]),np.log10(true[:,4]/yp[:,4])))
            j=np.maximum(0,ep.max(axis=1))
            out={'bin_error':{BINS[i]:state(j,ep,b==i)for i in range(3)},'spearman_joint_distance_ratio':float(spearmanr(j,nr).statistic),'folds':{},'calibration_fallback_count':0}
            glob=np.empty(len(j));local=np.empty(len(j))
            for k in range(5):
                tr=folds!=k;te=folds==k
                mg=margin(j[tr]);glob[te]=mg
                ms=[];ncal=[];fallback=0
                for i in range(3):
                    e=j[tr&(b==i)];ncal.append(len(e));mx=margin(e) if len(e)>=30 else mg
                    local[te&(b==i)]=mx;ms.append(mx);fallback+=int(len(e)<30)
                out['calibration_fallback_count']+=fallback
                out['folds'][str(k)]={'global_margin':mg,'support_margins':dict(zip(BINS,ms)),'calibration_bin_counts':dict(zip(BINS,ncal)),
                  'global':score(j[te],glob[te],b[te]),'support':score(j[te],local[te],b[te]),
                  'high_vs_low_p95_joint_ratio':float(np.quantile(j[te&(b==2)],.95)/np.quantile(j[te&(b==0)],.95))}
            out['global']=score(j,glob,b);out['support']=score(j,local,b)
            res['models'][mod]=out
        orig[p]=d
        result['polarities'][p]=res
    primary=[result['polarities'][p]['models']['offset_RBF']for p in 'np']
    checks={'overall_misses_nonincrease_each_polarity':all(m['support']['miss_count']<=m['global']['miss_count'] for m in primary),
        'overall_mean_margin_nonincrease_each_polarity':all(m['support']['mean_margin_log10']<=m['global']['mean_margin_log10'] for m in primary),
        'high_bin_miss_nonincrease_each_polarity':all(m['support']['by_bin']['high']['miss_count']<=m['global']['by_bin']['high']['miss_count'] for m in primary),
        'high_bin_pooled_miss_reduction_at_least_two':sum(m['global']['by_bin']['high']['miss_count']-m['support']['by_bin']['high']['miss_count'] for m in primary)>=2,
        'no_sparse_bin_fallback':all(m['calibration_fallback_count']==0 for m in primary)}
    result.update(primary_checks=checks,all_primary_pass=all(checks.values()))
    # Frozen full-trained-model input support mapping ONLY, never emit coordinates.
    logic=P/'logic_cross_family_handoff_20261226'
    manifest={Path(line.split(maxsplit=1)[1]).name:line.split(maxsplit=1)[0] for line in (logic/'PRIVATE_MANIFEST.sha256').read_text().splitlines()}
    names={'H4j_ladder':'PRIVATE_TASK4_H4J_PRIORITY_LADDER_OFFSET_ONLY_NOT_SUBMISSION.csv','H4k_frozen':'PRIVATE_TASK4_H4K_FROZEN_OFFSET_ONLY_NOT_SUBMISSION.csv','H4mixed':'PRIVATE_TASK4_MIXED_OFFSET_ONLY_NOT_SUBMISSION.csv'}
    mapout={}
    for tag,name in names.items():
        f=logic/name
        assert sha(f)==manifest[name]
        d=pd.read_csv(f,float_precision='round_trip')
        assert d.shape==(5,12)
        rec={}
        for p in 'np':
            inp=d.rename(columns={'W'+p:'W'})[list(GEO)]
            bn,_=support(orig[p],inp)
            rec[p]=dict(zip(BINS,map(int,np.bincount(bn,minlength=3))))
        mapout[tag]=rec
    sram=P/'sram_reserve_export_20261226'
    f=sram/'PRIVATE_H5H_RESERVE_task5_sram_NOT_SUBMISSION.csv'
    sr=json.loads((sram/'PRIVATE_BINDING_NOT_SUBMISSION.json').read_text())
    assert sha(f)==sr['csv_sha256']
    d=pd.read_csv(f,float_precision='round_trip');assert d.shape==(5,14)
    rec={}
    for pol,role in (('n','PD'),('n','PG'),('p','PU')):
        inp=d.rename(columns={'W_'+role:'W'})[list(GEO)]
        bn,_=support(orig[pol],inp);rec[role]=dict(zip(BINS,map(int,np.bincount(bn,minlength=3))))
    mapout['H5h_reserve']=rec
    result['input_only_full_training_role_bins']=mapout
    result['candidate_outputs_read_for_metrics']=False
    result['simulations']=0;result['model_fits']=0;result['guard_change']=False;result['adopted']=False;result['official_score_verified']=False
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
