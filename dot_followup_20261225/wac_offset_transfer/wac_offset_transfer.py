"""Frozen offset nominal-anchor transfer to mechanism-restricted WAC residual."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'wac_restricted'),str(HERE.parent/'task1_vt_offset')]
from wac_restricted import b,c,KEYS,GEO,encode,decode,metrics,mask,anchor_features
from offset_circuit_model import OffsetCircuitModel
PANELS=('low','high','random','random_new')
AXES=('Vt0','dibl','n','K')
FROZEN=[KEYS.index(k)for k in AXES]
NO_VT=[i for i,k in enumerate(KEYS)if k!='Vt0']
def need(ok,msg='check failure'):
    if not bool(ok):raise ValueError(msg)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def compare(a,z):
    need(a.keys()==z.keys())
    return float(max(abs(a[k]-z[k]) for k in a))
def predict_nominal(nom,geom,p):
    # explicitly only eight design inputs
    need(list(geom.columns)==GEO and 'Vt0' not in geom,'nominal input schema')
    raw=nom({k:geom[k].to_numpy()for k in GEO},p)
    u=encode(raw)
    need(u.shape==(len(geom),len(KEYS)))
    need(np.all((raw['Vt0']>1e-9)&(raw['Vt0']<2.)),'threshold support')
    return u
def apply_wac(zbt,zbh,zt,Xt,Xh,wt,wh):
    """No held compact parameter or observed current in interface."""
    sx=StandardScaler().fit(Xt);x=sx.transform(Xt);xh=sx.transform(Xh)
    fa=anchor_features(x,wt);fah=anchor_features(xh,wh)
    res=zt-zbt;scale=np.std(res,axis=0);need(np.all(scale>0))
    ma=Ridge(alpha=.1,fit_intercept=False).fit(fa,res/scale)
    correction=ma.predict(fah)*scale
    anchored=zbh+correction
    restricted=anchored.copy();restricted[:,FROZEN]=zbh[:,FROZEN]
    z=ma.predict(anchor_features(xh,np.zeros(len(xh))));need(np.array_equal(z,np.zeros_like(z)),'zero depth closure')
    need(np.array_equal(restricted[:,FROZEN],zbh[:,FROZEN]),'frozen core identity')
    return restricted
def main():
    oldref=json.loads((HERE.parent/'wac_restricted'/'aggregate.json').read_text())
    old=b.fit_model('kit_area');new=OffsetCircuitModel('kit_area');cells={};nominal_checks={}
    for p in 'np':
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv');nt=pd.read_csv(b.KIT/'data'/f'device_train_{p}.csv',usecols=['design_id',*GEO])
        need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any())
        need(len(nt)==1200 and nt.design_id.is_unique)
        geom=d[GEO].copy();nomkeys=set(map(tuple,nt[GEO].to_numpy()));wkeys=set(map(tuple,geom.to_numpy()))
        # nominal adapter receives no WAC supplied output
        zold=predict_nominal(old,geom,p);znew=predict_nominal(new,geom,p)
        need(np.array_equal(zold[:,NO_VT],znew[:,NO_VT]),'other nominal CP differs')
        X=b.feature_raw(geom);w=d.wac.to_numpy()
        nominal_checks[p]={'nominal_rows':len(nt),'wac_rows':len(d),'nominal_wac_exact_geometry_overlap':len(nomkeys&wkeys),'nominal_wac_design_id_overlap':len(set(nt.design_id)&set(d.design_id)),
                           'nominal_except_Vt0_exact':True,'nominal_Vt0_changed_rows':int(np.sum(zold[:,0]!=znew[:,0]))}
        for lab in PANELS:
            h=mask(d,lab,p);t=~h;te=d.loc[h];tr=d.loc[t];name=p+'_'+lab
            need(len(te)==160 and len(tr)==640 and set(tr.design_id).isdisjoint(te.design_id))
            need(set(map(tuple,tr[GEO+['wac']].to_numpy())).isdisjoint(map(tuple,te[GEO+['wac']].to_numpy())),'held exact WAC geometry leak')
            # training labels exclusively
            zt=encode({k:tr[k].to_numpy()for k in KEYS})
            arms={}
            for arm,base in [('restricted_B',zold),('restricted_offset',znew)]:
                arms[arm]=apply_wac(base[t],base[h],zt,X[t],X[h],w[t],w[h])
            other_cp_exact=np.array_equal(arms['restricted_B'][:,NO_VT],arms['restricted_offset'][:,NO_VT])
            other_max=float(np.max(abs(arms['restricted_B'][:,NO_VT]-arms['restricted_offset'][:,NO_VT])))
            need(other_max<1e-10,'other CP difference beyond rounding')
            truth=c.finalize({k:te[k].to_numpy()for k in KEYS},te.W.to_numpy())
            m={}
            for a,z in arms.items():
                cp=decode(z,te.W.to_numpy());need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2.)))
                pr=c.extract(cp);need(all(np.isfinite(pr[k]).all() and (pr[k]>0).all()for k in ('Ion','Ioff','Ieff')))
                m[a]=metrics(cp,te,truth)
            fp=compare(m['restricted_B'],oldref['cells'][name]['metrics']['restricted_B']);need(fp<=1e-13,'legacy restricted parity fail')
            v=m['restricted_B'];u=m['restricted_offset']
            gates={k:bool(u[k]<=(.95 if k=='ioff_log_mae' else 1.05)*v[k])for k in u}
            cells[name]={'train':len(tr),'held':len(te),'legacy_metric_max_abs':fp,
              'other_nonVt0_encoded_CP_exact':other_cp_exact,'other_nonVt0_encoded_CP_max_abs':other_max,'metrics':m,'gates_vs_restricted_B':gates}
            print(name,json.dumps(cells[name],allow_nan=False),flush=True)
    groups={'depth4':[k for k in cells if k.endswith(('_low','_high'))],'hash4':[k for k in cells if k.endswith(('_random','_random_new'))],'all8':list(cells)}
    agg={}
    for name,keys in groups.items():
        result={a:{k:float(np.mean([cells[x]['metrics'][a][k]for x in keys]))for k in next(iter(cells.values()))['metrics'][a]}for a in ('restricted_B','restricted_offset')}
        result['delta_relative']={k:float(result['restricted_offset'][k]/result['restricted_B'][k]-1)for k in result['restricted_B']}
        gs=[cells[x]['gates_vs_restricted_B']for x in keys];result.update(gates_passed=sum(sum(g.values())for g in gs),gates_total=sum(len(g)for g in gs),full_cells=sum(all(g.values())for g in gs),cells=len(gs))
        agg[name]=result
    final={'scope':'Frozen nominal offset transfer to WAC mechanism restriction; reused simulator TRAIN tables, observed endpoints and noisy CP proxy only; no true FO3, depth selection or model adoption',
      'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'offset_circuit_model_sha256':sha(HERE.parent/'task1_vt_offset'/'offset_circuit_model.py'),
      'prior_wac_restricted_source_sha256':sha(HERE.parent/'wac_restricted'/'wac_restricted.py'),'nominal_checks':nominal_checks,'cells':cells,'aggregate':agg}
    (HERE/'aggregate.json').write_text(json.dumps(final,indent=2,allow_nan=False)+'\n');print('AGG',json.dumps(agg,allow_nan=False),flush=True)
if __name__=='__main__':main()
