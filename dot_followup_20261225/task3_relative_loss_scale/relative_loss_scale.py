"""Same eight held group folds, pre-fixed normal finite-sample score factors."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import gammaln
from scipy.stats import chi2,norm
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'vt_offset_task3'),str(HERE.parent/'decision_followup')]
import vt_offset_task3 as q
from task3_sd_resolution import moments
N=40
SCALE_NAMES=('unscaled','sample_c4','sample_relative_loss_opt')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def normal_point(n,ddof):
    nu=n-1;den=n-ddof
    c4=np.sqrt(2/den)*np.exp(gammaln((nu+1)/2)-gammaln(nu/2))
    opt=np.sqrt(chi2.ppf(.5,nu-1)/den)
    inv=np.sqrt(den/2)*np.exp(gammaln((nu-1)/2)-gammaln(nu/2))
    fac=dict(zip(SCALE_NAMES,(1.,float(c4),float(opt))))
    loss=lambda a:1-a*inv+2*(a*inv*chi2.cdf(den*a*a,nu-1)-chi2.cdf(den*a*a,nu))
    return {'n':n,'ddof':ddof,'scales':fac,
            'expected_relative_abs_loss_sample_denominator_known_sigma':{k:float(loss(v)) for k,v in fac.items()},
            'population_truth_relative_abs_loss_at_known_sigma':{k:abs(v-1.) for k,v in fac.items()},
            'sample_SD_CV':float(np.sqrt(nu/den-c4*c4)/c4),
            'sample_SD_equal_tail95_ratio':(np.sqrt(chi2.ppf([.025,.975],nu)/den)).tolist()}

def summarize(s,truth,yy,mu,a):
    pred=a*s
    err=pred-truth
    v=pred*pred
    r={'MARE':float(np.mean(abs(err/truth))),'RMSE_mV':float(np.sqrt(np.mean(err**2))*1e3),'relative_signed_bias':float(np.mean(err/truth)),
       'variance_score_mean':float(np.mean(.5*(np.log(v)+truth**2/v)))}
    for p in (.9,.99):
        z=norm.ppf((1+p)*.5)
        r['hypothetical_physical_coverage_'+str(int(100*p))]=float(np.mean(abs(yy-mu[:,None])<=z*pred[:,None]))
    return r

def main():
    normal={f'n{n}_ddof{d}':normal_point(n,d) for n,d in ((40,1),(40,0),(1000,1),(1000,0))}
    selected=normal['n40_ddof1']; fac=selected['scales']; prior_analytical=moments(40)
    assert abs(fac['sample_relative_loss_opt']-prior_analytical['restricted_normal_optimal_factor'])<1e-15
    assert abs(selected['expected_relative_abs_loss_sample_denominator_known_sigma']['unscaled']-prior_analytical['sample_denominator_oracle_mare'])<1e-12
    assert abs(selected['expected_relative_abs_loss_sample_denominator_known_sigma']['sample_relative_loss_opt']-prior_analytical['restricted_normal_optimal_mare'])<1e-12
    allrows={n:{p:[] for p in 'np'} for n in q.NAMES};folds=[]
    prior_path=HERE.parent/'vt_offset_task3'/'aggregate.json'
    prior=json.loads(prior_path.read_text())
    for typ in 'np':
        d=pd.read_csv(q.KIT/'data'/f'device_train_{typ}.csv');g=pd.read_csv(q.KIT/'data'/f'mc_train_{typ}_inputs.csv')
        sm=pd.read_csv(q.KIT/'data'/f'mc_samples_train_{typ}.csv').sort_values(['design_id','sample'])
        assert len(g)==80 and len(sm)==3200 and not sm.duplicated(['design_id','sample']).any() and set(sm.design_id)==set(g.design_id)
        assert sm.groupby('design_id').size().eq(N).all()
        y=np.stack([sm.loc[sm.design_id.eq(m),'Vtsat'].to_numpy() for m in g.design_id]);assert y.shape==(80,N) and np.isfinite(y).all()
        Y=y.var(axis=1,ddof=1);truth=np.sqrt(Y);assert (truth>0).all()
        h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest());fold=np.empty(80,int);fold[np.argsort(h.to_numpy())]=np.arange(80)%4
        inv=1/(2*q.NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        for k in range(4):
            held=fold==k;train=~held;sid=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,q.GEO].to_numpy()))
            tr=d.loc[~d.design_id.isin(sid)&~pd.Series([tuple(x) in hk for x in d[q.GEO].to_numpy()],index=d.index)].copy()
            assert len(tr)==1180 and not set(map(tuple,tr[q.GEO].to_numpy())).intersection(hk)
            f,_=q.fit(tr,cols)
            cp=f(g);mu=np.stack([q.values(v)[:,0] for v in cp])
            jac=[]
            for key in q.KEYS:
                plus=g.copy();minus=g.copy();ss=q.local[key+'_nm'];plus[key]+=.1*ss;minus[key]-=.1*ss
                jac.append((np.stack([q.values(v)[:,0] for v in f(plus)])-np.stack([q.values(v)[:,0] for v in f(minus)]))/.2)
            geom=np.sum(np.stack(jac,axis=-1)**2,axis=-1)
            assert geom.shape==(len(q.NAMES),80) and np.isfinite(geom).all()
            denom=np.dot(inv[train],inv[train]);o={}
            pre=next(x for x in prior['fold_diag'] if x['pol']==typ and x['fold']==k)
            for j,name in enumerate(q.NAMES):
                a=max(0.,float(np.dot(inv[train],(Y-geom[j])[train])/denom))
                assert abs(np.sqrt(a)*1e3-pre['avt_mV_um'][name])<1e-10
                s=np.sqrt(geom[j,held]+a*inv[held]);assert np.isfinite(s).all() and (s>0).all()
                rows=(s,truth[held],y[held],mu[j,held]);allrows[name][typ].append(rows)
                o[name]={arm:summarize(*rows,factor) for arm,factor in fac.items()}
            folds.append(o);print('fold complete',typ,k,flush=True)
    def get(name,ps):
        tup=[row for p in ps for row in allrows[name][p]]
        return [np.concatenate([r[i] for r in tup],axis=0) for i in range(4)]
    results={};fps={}
    for name in q.NAMES:
        o={p:{arm:summarize(*get(name,p),a) for arm,a in fac.items()} for p in ('n','p','np')}
        fp=[]
        fp.extend(abs(o['np']['unscaled'][j]-prior['variance_SD_pooled'][name][j]) for j in ('MARE','RMSE_mV'))
        for p in 'np':
            r=next(v for v in prior['variance_SD_per_polarity'] if v['method']==name and v['pol']==p)
            fp.extend(abs(o[p]['unscaled'][j]-r[j]) for j in ('MARE','RMSE_mV'))
        fps[name]=max(fp);assert fps[name]<1e-9
        comp={}
        for arm in SCALE_NAMES[1:]:
            improve=1-o['np'][arm]['MARE']/o['np']['unscaled']['MARE']
            t={'pooled_MARE_relative_gain_pct':100*improve,
               'fold_MARE_better_count':sum(f[name][arm]['MARE']<f[name]['unscaled']['MARE'] for f in folds),
               'fold_RMSE_better_count':sum(f[name][arm]['RMSE_mV']<f[name]['unscaled']['RMSE_mV'] for f in folds),
               'paired_group_MARE_better_count':int((abs(fac[arm]*get(name,'np')[0]/get(name,'np')[1]-1)<abs(get(name,'np')[0]/get(name,'np')[1]-1)).sum()),
               'pooled_MARE_at_least_5pct_relative_gain':improve>=.05,
               'per_polarity_MARE_noninferiority_1pct':all(o[p][arm]['MARE']<=1.01*o[p]['unscaled']['MARE'] for p in 'np'),
               'pooled_RMSE_noninferiority':o['np'][arm]['RMSE_mV']<=o['np']['unscaled']['RMSE_mV']}
            t['joint_material_gate']=t['pooled_MARE_at_least_5pct_relative_gain'] and t['per_polarity_MARE_noninferiority_1pct'] and t['pooled_RMSE_noninferiority']
            t['physical_proper_score_delta']=o['np'][arm]['variance_score_mean']-o['np']['unscaled']['variance_score_mean']
            t['illustrative_linear_endpoint_30pct_MARE_score_delta_points_NOT_official']=100/.3*(o['np']['unscaled']['MARE']-o['np'][arm]['MARE'])
            comp[arm]=t
        results[name]={'scores':o,'comparisons':comp}
    report={'scope':'same reused 160 MC groups×40 draws, eight held folds, fixed theory-only scaling for sample-SD scoring diagnostic; no hidden n/ddof or population assumption established; no model/law/circuit/selection changes','groups':160,'samples_per_group':40,'folds':8,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'previous_aggregate_sha256':sha(prior_path),'prior_unscaled_SD_MARE_RMSE_parity_max_abs':fps,'ideal_normal':normal,'held_results':results}
    (HERE/'public_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,allow_nan=False))
if __name__=='__main__':main()
