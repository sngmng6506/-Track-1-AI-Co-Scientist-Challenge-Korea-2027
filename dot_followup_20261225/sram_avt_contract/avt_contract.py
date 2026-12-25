"""Fixed group-held Vtsat AVT convention comparison. No new simulations."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vt_offset_task3'))
import vt_offset_task3 as q
R19={'n':.001015985,'p':.001125255}
METHODS=('residual_plus_geometry','naive_plus_geometry','naive_no_geometry','R19_full_plus_geometry','R19_full_no_geometry')

def pin(y,quantile,p):
    e=y-quantile
    return np.maximum(p*e,(p-1)*e)

def summarize(sd,y,mu,truth):
    er=sd-truth
    row={'SD_MARE':float(np.mean(abs(er/truth))),'SD_RMSE_mV':float(np.sqrt(np.mean(er*er))*1000),'SD_bias_mV':float(np.mean(er)*1000),'SD_relative_bias':float(np.mean(er/truth)),'SD_mean_mV':float(sd.mean()*1000),'observed_SD_mean_mV':float(truth.mean()*1000)}
    for cover in (.90,.99):
        z=norm.ppf((1+cover)/2);a=(1-cover)/2
        lo,hi=mu[:,None]-z*sd[:,None],mu[:,None]+z*sd[:,None]
        key=str(int(cover*100));row['coverage_nominal_'+key]=float(((y>=lo)&(y<=hi)).mean());row['coverage_sample_centered_'+key]=float((abs(y-y.mean(axis=1,keepdims=True))<=z*sd[:,None]).mean());row['pinball_mV_'+key]=float(((pin(y,lo,a)+pin(y,hi,1-a))*.5).mean()*1000)
    return row

def main():
    folds=[];allrows={p:{k:[] for k in METHODS} for p in 'np'};diag=[]
    prior=json.loads((HERE.parent/'vt_offset_task3'/'aggregate.json').read_text());prior_fold=prior['fold_diag']
    for typ in 'np':
        d=pd.read_csv(q.KIT/'data'/f'device_train_{typ}.csv');g=pd.read_csv(q.KIT/'data'/f'mc_train_{typ}_inputs.csv');sm=pd.read_csv(q.KIT/'data'/f'mc_samples_train_{typ}.csv').sort_values(['design_id','sample'])
        assert len(g)==80 and len(sm)==3200 and not sm.duplicated(['design_id','sample']).any() and set(sm.design_id)==set(g.design_id)
        assert sm.groupby('design_id').size().eq(40).all()
        y=np.stack([sm.loc[sm.design_id.eq(m),'Vtsat'].to_numpy() for m in g.design_id]);assert y.shape==(80,40) and np.isfinite(y).all()
        Y=y.var(axis=1,ddof=1);truth=np.sqrt(Y)
        h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest());fold=np.empty(80,int);fold[np.argsort(h.to_numpy())]=np.arange(80)%4
        inv=1/(2*q.NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        for k in range(4):
            held=fold==k;train=~held;sid=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,q.GEO].to_numpy()))
            tr=d.loc[~d.design_id.isin(sid)&~pd.Series([tuple(x) in hk for x in d[q.GEO].to_numpy()],index=d.index)].copy();assert len(tr)==1180 and not set(map(tuple,tr[q.GEO].to_numpy())).intersection(hk)
            pred,_=q.fit(tr,cols);cp=pred(g)[2];mu=q.values(cp)[:,0];jac=[]
            for key in q.KEYS:
                plus=g.copy();minus=g.copy();s=q.local[key+'_nm'];plus[key]+=.1*s;minus[key]-=.1*s
                jac.append((q.values(pred(plus)[2])[:,0]-q.values(pred(minus)[2])[:,0])/.2)
            geom=np.sum(np.column_stack(jac)**2,axis=1);assert np.isfinite(geom).all() and (geom>=0).all()
            denom=np.dot(inv[train],inv[train]);aN=max(0.,float(np.dot(inv[train],Y[train])/denom));aR=max(0.,float(np.dot(inv[train],(Y-geom)[train])/denom));a19=R19[typ]**2
            assert aN>=aR and aR>0
            avR=np.sqrt(aR)*1000;avN=np.sqrt(aN)*1000
            pre=next(x for x in prior_fold if x['pol']==typ and x['fold']==k);assert abs(avR-pre['avt_mV_um']['offset_RBF'])<=1e-10
            sd2=dict(zip(METHODS,[geom+aR*inv,geom+aN*inv,aN*inv,geom+a19*inv,a19*inv]))
            rec={'polarity':typ,'fold':k,'held_groups':int(held.sum()),'train_groups':int(train.sum()),'AVT_mV_um_naive':float(avN),'AVT_mV_um_residual':float(avR),'AVT_mV_um_R19_full':R19[typ]*1000,'held_geometry_variance_ratio_to_observed_mean':float((geom[held]/Y[held]).mean()),'held_geometry_SD_mean_mV':float(np.sqrt(geom[held]).mean()*1000),'held_negative_residual_count':int(((Y-geom)[held]<0).sum()),'metrics':{}}
            for n,z in sd2.items():
                sd=np.sqrt(z[held]);assert np.isfinite(sd).all() and (sd>0).all();rec['metrics'][n]=summarize(sd,y[held],mu[held],truth[held]);allrows[typ][n].append((sd,y[held],mu[held],truth[held]))
            folds.append(rec);print('fold',typ,k,flush=True)
    def pool(ps,name):
        r=[v for p in ps for v in allrows[p][name]];return summarize(*[np.concatenate([v[j] for v in r],axis=0) for j in range(4)])
    pooled={n:pool('np',n) for n in METHODS};polarity={p:{n:pool(p,n) for n in METHODS} for p in 'np'}
    ref=prior['variance_SD_pooled']['offset_RBF'];fp=max(abs(pooled['residual_plus_geometry']['SD_MARE']-ref['MARE']),abs(pooled['residual_plus_geometry']['SD_RMSE_mV']-ref['RMSE_mV']),abs(pooled['residual_plus_geometry']['coverage_nominal_90']-prior['pooled']['offset_RBF']['Vtsat_coverage']));assert fp<1e-9,fp
    av={p:{kind:[float(min(f[kind] for f in folds if f['polarity']==p)),float(max(f[kind] for f in folds if f['polarity']==p))] for kind in ('AVT_mV_um_naive','AVT_mV_um_residual')} for p in 'np'}
    out={'scope':'fixed historical 160 groups×40 supplied Vtsat, geometry FD and Gaussian diagnostic; R19 full constants descriptive only; no actual SRAM safety/MC/candidate','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'prior_offset_fingerprint_max_abs':fp,'pooled':pooled,'polarity':polarity,'AVT_mV_um_fold_ranges':av,'folds':folds}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(pooled,indent=2,allow_nan=False))
if __name__=='__main__':main()
