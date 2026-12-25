"""Existing Task3 group-held tail and uncertainty diagnostics, no new MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'latent_kernel'),str(HERE.parent/'pilot')]
import latent_kernel as lk
from mbcfet_kit.compact import NSH,VDD,SPEC,ids as kit_ids
R=lk.r
AXES=('Lg','Tsh','W','Tis')
ALPHA=.1
CENTRAL=float(norm.ppf(.995));ONESIDE=float(norm.ppf(.99))
def need(cond,msg):
    if not bool(cond):raise ValueError(msg)
def close(a,b,key):need(np.allclose(a,b,rtol=1e-9,atol=1e-11),key+' archived B mismatch')
def compute_groups(tr,g,cols):
    frames=[g]
    for axis in AXES:
        sd=SPEC['variation']['local_within_die_sigma'][axis+'_nm']
        a=g.copy();b=g.copy();a[axis]+=.1*sd;b[axis]-=.1*sd;frames.extend([a,b])
    te=pd.concat(frames,ignore_index=True)
    arms,diag,errors=lk.fit(tr,te,cols)
    need(not errors and len(arms)==2 and diag['other_six_bitwise_equal_B'],'invalid nominal geometry/inverse')
    n=len(g);sh=R.shares(tr)
    result={}
    for arm,(z,f) in arms.items():
        need(np.array_equal(z[:,1:],arms['B'][0][:,1:]),'other six changed')
        need(len(f)==len(te) and np.isfinite(f).all(),'invalid curve output')
        m=np.column_stack([np.exp(z[:,0])-VDD*np.exp(z[:,1]),f[:,27]]).reshape(9,n,2)
        nom=m[0];G=np.sum(((m[1::2]-m[2::2])/.2)**2,axis=0)
        need(np.isfinite(G).all() and (G>=0).all() and np.isfinite(nom).all(),'invalid derivative')
        cp=R.decode(z[:n],g.W.to_numpy(),sh)
        result[arm]={'nom':nom,'G':G,'cp':cp}
    return result

def logion_variance(cp,inv,a):
    vshift=.1*np.sqrt(a*inv)
    curves=[]
    for sign in (1.,-1.):
        z={**cp,'Vt0':cp['Vt0']+sign*vshift};cur=kit_ids(z,VDD,VDD)
        need(np.isfinite(cur).all() and (cur>0).all(),'invalid threshold derivative current')
        curves.append(np.log10(cur))
    return ((curves[0]-curves[1])/.2)**2

def record(y,mean,sd):
    z=(y-mean[:,None])/sd[:,None]
    oracle=(y-y.mean(axis=1)[:,None])/sd[:,None]
    need(z.shape==oracle.shape and z.shape[1]==40,'sample shape')
    return dict(z=z,oracle=oracle,sd=sd,sample_sd=y.std(1,ddof=1),bias=mean-y.mean(1))
def misses(z):
    return np.sum((np.abs(z)>CENTRAL),axis=1)
def summarize(records):
    z=np.concatenate([x['z'] for x in records]);o=np.concatenate([x['oracle'] for x in records])
    sd=np.concatenate([x['sd'] for x in records]);s=np.concatenate([x['sample_sd'] for x in records]);bias=np.concatenate([x['bias'] for x in records])
    def summary(z):
        n=z.size;count=misses(z);u=np.sum(z>ONESIDE,axis=1);l=np.sum(z<-ONESIDE,axis=1)
        hist=lambda x:{str(int(k)):int((x==k).sum()) for k in np.unique(x)}
        return dict(central_99_coverage=float(1-count.sum()/n),central_99_miss_count=int(count.sum()),
                    upper_99_coverage=float(1-u.sum()/n),upper_99_miss_count=int(u.sum()),
                    lower_99_coverage=float(1-l.sum()/n),lower_99_miss_count=int(l.sum()),
                    central_group_miss_hist=hist(count),upper_group_miss_hist=hist(u),lower_group_miss_hist=hist(l),
                    worst_group_central_coverage=float(1-count.max()/40),group_central_coverage_sd=float(np.std(1-count/40,ddof=1)),
                    standardized_quantiles=np.quantile(z,[.005,.01,.5,.99,.995]).tolist(),z2_mean=float(np.mean(z*z)))
    return dict(groups=len(z),draws=z.size,nominal=summary(z),oracle_centered=summary(o),
                sigma_MARE=float(np.mean(np.abs(sd/s-1))),sigma_RMSE=float(np.sqrt(np.mean((sd-s)**2))),
                nominal_location_bias_mean=float(bias.mean()),nominal_location_RMSE=float(np.sqrt(np.mean(bias*bias))),
                group_sd_ratio_quantiles=np.quantile(sd/s,[.05,.5,.95]).tolist())
def main():
    previous=json.loads(next(l[15:] for l in (HERE.parent/'practical/task3_smooth_replay.log').read_text().splitlines() if l.startswith('AGGREGATE_JSON ')))
    folds=[];pool={(p,a,field):[]for p in 'np' for a in ('B','B_RBF') for field in ('Vtsat','logIon')}
    for p in 'np':
        d=pd.read_csv(R.KIT/'data'/f'device_train_{p}.csv')
        g=pd.read_csv(R.KIT/'data'/f'mc_train_{p}_inputs.csv')
        s=pd.read_csv(R.KIT/'data'/f'mc_samples_train_{p}.csv',usecols=['design_id','sample','Vtsat','log10_Ion'])
        need(len(s)==3200 and g.design_id.is_unique and len(g)==80 and not s.duplicated(['design_id','sample']).any(),'group schema')
        groups=s.groupby('design_id')
        need(set(g.design_id)==set(groups.groups) and all(np.array_equal(np.sort(x['sample']),np.arange(40))for _,x in groups),'40 sample keys')
        a=s.pivot(index='design_id',columns='sample',values='Vtsat').loc[g.design_id].to_numpy()
        b=s.pivot(index='design_id',columns='sample',values='log10_Ion').loc[g.design_id].to_numpy()
        Y=a.var(axis=1,ddof=1);need(np.all(Y>0) and np.isfinite(a).all() and np.isfinite(b).all(),'finite observations')
        cols=[x for x in d if x.startswith(('logId_','Id_','Cgg_'))]
        h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest())
        order=np.argsort(h.to_numpy());fold=np.empty(80,int);fold[order]=np.arange(80)%4
        inv=1/(2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        for f in range(4):
            held=fold==f;train=~held;ids=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,R.GEO].to_numpy()))
            tr=d.loc[~d.design_id.isin(ids)&~pd.Series([tuple(x) in hk for x in d[R.GEO].to_numpy()],index=d.index)].copy()
            need(len(tr)==1180 and held.sum()==20 and not set(map(tuple,tr[R.GEO].to_numpy())).intersection(hk),'fold leak')
            pred=compute_groups(tr,g,cols);fd={'polarity':p,'fold':f,'held':20,'train_groups':60,'models':{}}
            for arm,rec in pred.items():
                G=rec['G'];mu=rec['nom'];coef=max(0.,float(np.dot(inv[train],(Y-G[:,0])[train])/np.dot(inv[train],inv[train])))
                vs=G[:,0]+coef*inv;iv=G[:,1]+logion_variance(rec['cp'],inv,coef)
                need(np.all(vs>0) and np.all(iv>0) and np.isfinite(vs).all() and np.isfinite(iv).all(),'variance positive')
                a0=next(x for x in previous['fold_diag']if x['pol']==p and x['fold']==f)
                if arm=='B':
                    close(np.sqrt(coef)*1000,a0['avt_mV_um']['smooth_ls'],'B coefficient')
                    close(G[held,0].mean(),a0['G_mean_V2'][2],'B geom variance')
                pool[(p,arm,'Vtsat')].append(record(a[held],mu[held,0],np.sqrt(vs[held])))
                pool[(p,arm,'logIon')].append(record(b[held],mu[held,1],np.sqrt(iv[held])))
                fd['models'][arm]={'Avt_mV_um':float(np.sqrt(coef)*1000),'G_mean_Vtsat_V2':float(G[held,0].mean())}
            folds.append(fd);print(p,f,json.dumps(fd,allow_nan=False),flush=True)
    results={}
    for p in ('n','p','all'):
        pols='np' if p=='all' else p;z={}
        for field in ('Vtsat','logIon'):
            z[field]={};a={arm:[x for t in pols for x in pool[(t,arm,field)]]for arm in ('B','B_RBF')}
            for arm,rr in a.items():z[field][arm]=summarize(rr)
            if field=='Vtsat':
                ref=previous['pooled']['smooth_ls'] if p=='all' else next(x for x in previous['metrics']if x['pol']==p and x['method']=='smooth_ls')
                close(z[field]['B']['sigma_MARE'],ref['MARE'],'B held MARE')
                close(1000*z[field]['B']['sigma_RMSE'],ref['RMSE'],'B held RMSE')
            for kind in ('z','oracle'):
                m0=misses(np.concatenate([x[kind] for x in a['B']]))
                m1=misses(np.concatenate([x[kind] for x in a['B_RBF']]))
                z[field]['paired_central_'+kind]={'hybrid_fewer_miss_groups':int(np.sum(m1<m0)),'hybrid_more_miss_groups':int(np.sum(m1>m0)),'tie_groups':int(np.sum(m1==m0))}
        results[p]=z
    resolution={'samples_per_group':40,'zero_exceed_upper95_if_iid':1-.05**(1/40),
                'P0_at_p1pct_if_iid':.99**40,'P0_at_p0_5pct_if_iid':.995**40,
                'n_for_95pct_seen_at_p1pct_if_iid':int(np.ceil(np.log(.05)/np.log(.99))),
                'n_for_95pct_seen_at_p0_5pct_if_iid':int(np.ceil(np.log(.05)/np.log(.995)))}
    out={'status':'COMPLETE','draws_per_metric':6400,'nominal_gaussian_z_central':CENTRAL,'nominal_gaussian_z_oneside':ONESIDE,
         'B_archived_parity':'all 8 fold geometry/Avt fingerprints and per-pol/pooled held SD metrics','folds':folds,'results':results,
         'iid_resolution_illustration':resolution,'no_future_coverage_claim':True}
    (HERE/'task3_tail_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
