"""Fixed offset-model geometry-residual AVT bootstrap; observed local labels only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/'task1_vt_offset'),str(P/'practical')]
import offset_circuit_model as om
from smooth_leakage_circuit_model import KIT,GEO,R19_REPORTED
from mbcfet_kit.compact import SPEC,VDD,NSH
B=2000;GROUPS=80;DRAWS=40;CHUNK=100
SEEDS={'n':271250,'p':271251}
AXES=('Lg','Tsh','W','Tis')

def vt(m,d,p):
    cp=m(d,p)
    return cp['Vt0']-VDD*cp['dibl']

def fit_a(inv,vari,geom):
    return np.sqrt(np.maximum(0.,np.sum(inv*(vari-geom),axis=-1)/np.sum(inv*inv,axis=-1)))

def summary(a,point,r19,kit):
    scaled=a*1000
    return {'replicates':len(a),'p05_p50_p95_mV_um':np.quantile(scaled,[.05,.5,.95]).tolist(),
            'bootstrap_mean_mV_um':float(scaled.mean()),'bootstrap_sd_mV_um':float(scaled.std(ddof=1)),
            'fraction_zero':float(np.mean(a==0)), 'fraction_ge_r19':float(np.mean(a>=r19)), 
            'fraction_ge_kit':float(np.mean(a>=kit)), 'fraction_ge_full_point':float(np.mean(a>=point))}

def main():
    m=om.fit_model('kit_area');out={}
    sig=SPEC['variation']['local_within_die_sigma']
    for p in 'np':
        g=pd.read_csv(KIT/'data'/f'mc_train_{p}_inputs.csv',usecols=['design_id']+list(GEO)).sort_values('design_id').reset_index(drop=True)
        s=pd.read_csv(KIT/'data'/f'mc_samples_train_{p}.csv',usecols=['design_id','sample','Vtsat'])
        assert len(g)==GROUPS and g.design_id.is_unique and len(s)==GROUPS*DRAWS and not s[['design_id','sample']].duplicated().any()
        assert set(g.design_id)==set(s.design_id)
        ys=s.pivot(index='design_id',columns='sample',values='Vtsat').reindex(g.design_id).to_numpy()
        assert ys.shape==(GROUPS,DRAWS) and np.isfinite(ys).all()
        d={k:g[k].to_numpy(float) for k in GEO};terms=[]
        for k in AXES:
            h=.1*sig[k+'_nm'];dp=dict(d);dm=dict(d);dp[k]=d[k]+h;dm[k]=d[k]-h
            terms.append(((vt(m,dp,p)-vt(m,dm,p))/.2)**2)
        geo=np.sum(terms,axis=0);inv=1/(2*NSH*(d['W']+d['Tsh'])*d['Lg']*1e-6);y=ys.var(1,ddof=1)
        assert np.isfinite(geo).all() and np.all(geo>=0) and np.all(y>0)
        ar=float(fit_a(inv,y,geo));an=float(fit_a(inv,y,0));r19=float(R19_REPORTED[p]);kit=float(m.kit_area[p])
        assert abs(an-kit)<1e-14,(an,kit)
        rng=np.random.default_rng(SEEDS[p]);reps={k:[] for k in ('groups_residual','groups_naive','nested_residual','nested_naive','nested_bc_residual','nested_bc_naive')}
        for i in range(0,B,CHUNK):
            n=min(B-i,CHUNK)
            groups=rng.integers(GROUPS,size=(n,GROUPS)); draws=rng.integers(DRAWS,size=(n,GROUPS,DRAWS))
            iv=inv[groups];gv=geo[groups];vy=y[groups]
            obs=ys[groups[:,:,None],draws];vb=obs.var(-1,ddof=1);vc=vb*DRAWS/(DRAWS-1)
            for k,z in [('groups',vy),('nested',vb),('nested_bc',vc)]:
                reps[k+'_residual'].append(fit_a(iv,z,gv))
                reps[k+'_naive'].append(fit_a(iv,z,0))
        out[p]={'groups':GROUPS,'draws_per_group':DRAWS,'seed':SEEDS[p],'full_fit_geometry_residual_mV_um':1000*ar,
                'full_fit_naive_total_mV_um':1000*an,'r19_reported_mV_um':1000*r19,'full_fit_kit_area_parity_abs_V_um':abs(an-kit),
                'mean_geometry_fraction_of_observed_sample_variance':float(np.mean(geo/y)),
                'groups_observed_variance_below_geometry_count':int((y<geo).sum()),
                'bootstrap':{k:summary(np.concatenate(v), ar if k.endswith('residual') else an,r19,kit) for k,v in reps.items()}}
    result={'scope':'heuristic sampling sensitivity conditional on frozen model and observed Vtsat group samples; not actual circuit safety, candidate validation or calibrated joint CI',
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'polarity':out}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
