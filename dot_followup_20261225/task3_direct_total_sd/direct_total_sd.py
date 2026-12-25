"""Held Task3 direct total variance baselines from MC only; no nominal CP or new MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np,pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO
from mbcfet_kit.compact import NSH,SPEC
METHODS=('area_LS','area_moment','free_log_area','shape_offset_ridge')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(v,y):
    truth=np.sqrt(y.var(axis=1,ddof=1));s=np.sqrt(v);e=s-truth
    assert np.isfinite(v).all() and (v>0).all()
    out={'groups':len(v),'SD_MARE':float(np.mean(abs(e/truth))),'SD_RMSE_mV':float(1e3*np.sqrt(np.mean(e**2))),
         'SD_bias_mV':float(1e3*e.mean()),'proper_variance_score':float(.5*np.mean(np.log(v)+truth**2/v))}
    for q in (.90,.99):
        out[f'sample_centered_coverage_{int(q*100)}']=float((abs(y-y.mean(1,keepdims=True))<=norm.ppf((1+q)/2)*s[:,None]).mean())
    return out
def fit(d,A,va,h):
    tr=~h;inv=1/A
    old=max(0.,float(np.dot(inv[tr],va[tr])/np.dot(inv[tr],inv[tr])))*inv
    moment=np.mean(va[tr]*A[tr])*inv
    def calibrated(raw):
        assert np.isfinite(raw).all() and (raw>0).all()
        return raw*np.mean(va[tr]/raw[tr])
    x=np.log(A)[:,None];f=StandardScaler().fit(x[tr]).transform(x)
    logpower=calibrated(np.exp(LinearRegression().fit(f[tr],np.log(va[tr])).predict(f)))
    local=SPEC['variation']['local_within_die_sigma'];keys=('Lg','Tsh','W','Tis')
    x=np.log(np.array([local[k+'_nm'] for k in keys])[None,:]/d[list(keys)].to_numpy(float))
    f=StandardScaler().fit(x[tr]).transform(x)
    shape=calibrated(np.exp(Ridge(alpha=10).fit(f[tr],np.log(va[tr]*A[tr])).predict(f))*inv)
    return dict(zip(METHODS,(old,moment,logpower,shape)))
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    old=json.loads((HERE.parent/'practical/task3_likelihood_aggregate.json').read_text())
    av=json.loads((HERE.parent/'sram_avt_contract/aggregate.json').read_text())
    br=json.loads((HERE.parent/'vt_offset_task3/aggregate.json').read_text())
    rec={};values={p:{a:[]for a in METHODS}for p in 'np'}
    for p in 'np':
        d=pd.read_csv(KIT/'data'/f'mc_train_{p}_inputs.csv')
        y=pd.read_csv(KIT/'data'/f'mc_samples_train_{p}.csv',usecols=['design_id','sample','Vtsat']).sort_values(['design_id','sample'])
        assert len(d)==80 and d.design_id.is_unique and not d[GEO].duplicated().any() and len(y)==3200 and not y.duplicated(['design_id','sample']).any() and set(y.design_id)==set(d.design_id) and y.groupby('design_id').size().eq(40).all()
        yy=np.stack([y.loc[y.design_id.eq(k),'Vtsat'].to_numpy()for k in d.design_id]);assert yy.shape==(80,40) and np.isfinite(yy).all()
        Y=yy.var(1,ddof=1);assert(Y>0).all()
        h=d.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest());fold=np.empty(80,int);fold[np.argsort(h.to_numpy())]=np.arange(80)%4;assert (np.bincount(fold)==20).all()
        A=2*NSH*(d.W.to_numpy()+d.Tsh.to_numpy())*d.Lg.to_numpy()*1e-6
        for k in range(4):
            held=fold==k;tr=~held
            assert set(d.loc[tr].design_id).isdisjoint(d.loc[held].design_id) and set(map(tuple,d.loc[tr,GEO].to_numpy())).isdisjoint(set(map(tuple,d.loc[held,GEO].to_numpy())))
            # Explicitly hide held labels before fitting.
            masked=np.where(tr,Y,np.nan)
            pred=fit(d,A,masked,held)
            row={}
            for m,v in pred.items():
                assert np.isfinite(v).all() and (v>0).all()
                row[m]=stat(v[held],yy[held]);values[p][m].append((v[held],yy[held]))
            ref=next(r for r in av['folds']if r['polarity']==p and r['fold']==k)['metrics']['naive_no_geometry']
            assert abs(ref['SD_MARE']-row['area_LS']['SD_MARE'])<1e-12 and abs(ref['SD_RMSE_mV']-row['area_LS']['SD_RMSE_mV'])<1e-10
            rec[p+'_'+str(k)]=row
    def pool(ps,m):
        rows=[r for p in ps for r in values[p][m]];v,y=map(np.concatenate,zip(*rows));return stat(v,y)
    pooled={m:pool('np',m)for m in METHODS};pol={p:{m:pool(p,m)for m in METHODS}for p in 'np'}
    fp=0.
    for p,o in [('n',pol['n']),('p',pol['p']),('pooled',pooled)]:
        ref=old[p]['area'];ref2=(av['pooled'] if p=='pooled' else av['polarity'][p])['naive_no_geometry']
        for x,k in [('MARE','SD_MARE'),('RMSE','SD_RMSE_mV'),('Score','proper_variance_score')]:
            err=abs(ref[x]-o['area_LS'][k]);assert err<=.00000051,(p,x,err)
        fp=max(fp,abs(ref2['SD_MARE']-o['area_LS']['SD_MARE']),abs(ref2['SD_RMSE_mV']-o['area_LS']['SD_RMSE_mV']))
    assert fp<1e-10
    ref=br['variance_SD_pooled']['B_RBF'];prior_pol={r['pol']:r for r in br['variance_SD_per_polarity']if r['method']=='B_RBF'}
    gates={}
    for m,s in pooled.items():
        g={'pooled_5pct_MARE_gain_vs_B_RBF':s['SD_MARE']<=.95*ref['MARE'],'pooled_RMSE_nonincrease_vs_B_RBF':s['SD_RMSE_mV']<=ref['RMSE_mV']}
        for p in 'np':
            q=pol[p][m];b=prior_pol[p]
            g[p+'_MARE_noninferior_vs_B_RBF']=q['SD_MARE']<=1.01*b['MARE']
            g[p+'_RMSE_noninferior_vs_B_RBF']=q['SD_RMSE_mV']<=1.01*b['RMSE_mV']
            g[p+'_proper_score_gain_vs_areaLS_ge_0p02']=pol[p]['area_LS']['proper_variance_score']-q['proper_variance_score']>=.02
        gates[m]={'checks':g,'all':all(g.values()),'proper_score_gain_vs_cubic_physical_LS_archive':{p:old[p]['ls']['Score']-pol[p][m]['proper_variance_score']for p in 'np'}}
    out={'scope':'Historical fixed TRAIN group sample SD target, direct total variance only (no nominal CP); no latent population, true circuit safety or official score','source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'prior_area_exact_fingerprint_max_abs':fp,'groups':160,'supplied_draws':6400,'pooled':pooled,'polarity':pol,'folds':rec,'prior_B_RBF':{'pooled':ref,'polarity':{p:{k:r[k]for k in ('MARE','RMSE_mV')}for p,r in prior_pol.items()}},'gates':gates}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'pooled':pooled,'gates':gates},indent=2))
if __name__=='__main__':main()
