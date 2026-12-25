import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import least_squares
P=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(P/'practical'),str(P/'wac_restricted')]
import smooth_leakage_circuit_model as b,wac_restricted as rr
from mbcfet_kit import compact as c
def main():
    nom=b.fit_model('kit_area');ref=json.loads((P/'wac_restricted'/'aggregate.json').read_text())['cells'];out={}
    for p in 'np':
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv');w=d.wac.to_numpy();z=2*(c.NSH*d.Tsh.to_numpy()+(c.NSH-1)*c.SPEC['fixed']['sheet_gap_nm'])/d.W.to_numpy()*w;base=nom({k:d[k].to_numpy() for k in b.GEO},p)
        assert len(d)==800 and d.design_id.is_unique
        for lab,h in [('low',w<=np.quantile(w,.2)),('high',w>=np.quantile(w,.8))]:
            t=~h;te=d.loc[h];assert h.sum()==160 and t.sum()==640;factors={'Rc':(-1,z),'Rv':(-1,w),'Cgc':(1,z),'Cfr':(1,z*z)};co={}
            for k,(sg,v) in factors.items():
                y=np.log(d[k].to_numpy()[t]/base[k][t]);sol=least_squares(lambda q:sg*np.log1p(q[0]*v[t])-y,x0=np.array([.1]),bounds=(0.,np.inf),jac='2-point',xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=10000)
                assert sol.success and np.isfinite(sol.x).all() and sol.x[0]>=0;co[k]=float(sol.x[0])
            pred={k:base[k][h].copy() for k in c.CP_KEYS}
            for k,(sg,v) in factors.items():pred[k]*=np.power(1+co[k]*v[h],sg)
            assert all(np.isfinite(pred[k]).all() and np.all(pred[k]>0) for k in pred) and np.all(pred['n']>1);assert all(np.array_equal(pred[k],base[k][h]) for k in set(c.CP_KEYS)-set(factors))
            pred=c.finalize(pred,te.W.to_numpy());truth=c.finalize({k:te[k].to_numpy() for k in c.CP_KEYS},te.W.to_numpy());B=rr.metrics({k:np.asarray(v)[h] for k,v in base.items()},te,truth);met=rr.metrics(pred,te,truth);ar=ref[p+'_'+lab]['metrics'];diff=max(abs(B[k]-ar['depth_blind_B'][k]) for k in met);assert diff<=1e-10
            restr=ar['restricted_B'];rat={k:met[k]/restr[k] for k in met};ni=all(v<=1.05 for v in rat.values());imp=any(rat[k]<=.95 for k in ('Rs_mare','Cside_mare','self_polarity_delay_cp_proxy_mare'))
            out[p+'_'+lab]={'coef':co,'B_fingerprint':diff,'metrics':met,'full':ar['anchored_B'],'restricted':restr,'ratios':rat,'gate_noninferior_all':ni,'gate_improvement_one_primary':imp,'gate_all':ni and imp,'component_mare':{k:float(np.mean(np.abs(pred[k]/truth[k]-1))) for k in ['Rc','Rv','Rx','Cint','Cgc','Cfr','Cis']}}
    means={a:{k:float(np.mean([v[a][k] for v in out.values()])) for k in out['n_low']['metrics']} for a in ('metrics','full','restricted')}
    report={'cells':out,'equal_view':means,'all_pass':all(v['gate_all'] for v in out.values())}
    (Path(__file__).resolve().parent/'aggregate.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
