"""Fixed SRAM model-only sensitivity to geometry-residual AVT, not safety."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,copy
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/'sram_area_tsp_combined'),str(P/'task1_vt_offset')]
from combined import setup,pair_stats,calc,fit_model,POL,METRICS,support_probability,sram_metrics,NSH
from mbcfet_kit.compact import SPEC,VDD
from mbcfet_kit.variation import G
import offset_circuit_model as om
from smooth_leakage_circuit_model import KIT,GEO
def vt(cp):return cp['Vt0']-VDD*cp['dibl']
def full_avt(model):
    av={};details={}
    sig=SPEC['variation']['local_within_die_sigma']
    for p in 'np':
        g=pd.read_csv(KIT/'data'/f'mc_train_{p}_inputs.csv').sort_values('design_id').reset_index(drop=True)
        s=pd.read_csv(KIT/'data'/f'mc_samples_train_{p}.csv').groupby('design_id').Vtsat.std().reindex(g.design_id).to_numpy()
        assert len(g)==80 and np.isfinite(s).all();d={k:g[k].to_numpy()for k in GEO}
        geom=[]
        for k in ('Lg','Tsh','W','Tis'):
            delta=.1*sig[k+'_nm'];plus=dict(d);minus=dict(d);plus[k]=d[k]+delta;minus[k]=d[k]-delta
            geom.append(((vt(model(plus,p))-vt(model(minus,p)))/.2)**2)
        gv=np.sum(geom,axis=0);inv=1/(2*NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        a=max(0.,float(np.dot(inv,s*s-gv)/np.dot(inv,inv)));av[p]=float(np.sqrt(a))
        details[p]={'groups':len(g),'mean_geometry_variance_fraction_of_observed':float(np.mean(gv/(s*s)))}
    return av,details
def main():
    model=om.fit_model('kit_area');av,info=full_avt(model);bs=json.loads((P/'sram_avt_uncertainty'/'aggregate.json').read_text());av={k:bs['polarity'][k]['bootstrap']['nested_bc_residual']['p05_p50_p95_mV_um'][2]/1000 for k in ('n','p')};groups,GG,W,red=setup();N=len(W)
    ds=[dict(GG,W=W[:,i])for i in range(5)];base=[model(d,p)for d,p in zip(ds,POL)]
    nom=sram_metrics(*base);mu={m:nom[m]for m in METRICS};iread=nom['iread'];support=support_probability(GG,W)
    geom=calc(model,ds,base,list(range(4)));a=copy.copy(model);a.avt_mode='offset_geometry_residual_bootstrap_adverse';a.avt=av
    b=[a(d,p)for d,p in zip(ds,POL)];assert all(np.array_equal(base[i][k],b[i][k])for i in range(5)for k in base[i])
    zvt=calc(a,ds,b,[4]);grads={m:np.concatenate((geom[m],zvt[m]),axis=2)for m in METRICS}
    sd={m:np.linalg.norm(grads[m].reshape(N,25),axis=1)for m in METRICS}
    var={m:np.sum(grads[m]**2,axis=(1,2))for m in METRICS};vtv={m:np.sum(grads[m][:,:,4]**2,axis=1)for m in METRICS};gv={m:np.sum(grads[m][:,:,:4]**2,axis=(1,2))for m in METRICS}
    sigma=np.stack([a.avt[p]/np.sqrt(2*NSH*(W[:,i]+GG['Tsh'])*GG['Lg']*1e-6)for i,p in enumerate(POL)],axis=1)
    res={}
    for j in (1,2):
        cb='combined'+str(j)
        for ca in ('original','area'+str(j),'tsp'+str(j)):
            res[ca+'->'+cb]=pair_stats(groups,ca,cb,mu,sd,var,vtv,gv,iread,sigma,support)
    # Coefficients and private diagnostics kept local; public summary only contains aggregate comparisons.
    o={'scope':'fixed hypothetical upper marginal AVT scenario; no joint CI or true SRAM labels','adverse_avt_mV_um':{k:v*1e3 for k,v in av.items()},'fit_summary':info,'fixed_comparisons':res}
    (HERE/'aggregate.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    pub={'scope':o['scope'],'fit_summary':info,'fixed_comparisons':res}
    (HERE/'public_summary.json').write_text(json.dumps(pub,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'adverse_avt_mV_um':o['adverse_avt_mV_um'],'comparisons':{k:{j:v[j]for j in ('matched','strict_arm','gain3_balanced_rm6_iread_nonloss','raw_arm')}for k,v in res.items()}},indent=2,allow_nan=False))
if __name__=='__main__':main()
