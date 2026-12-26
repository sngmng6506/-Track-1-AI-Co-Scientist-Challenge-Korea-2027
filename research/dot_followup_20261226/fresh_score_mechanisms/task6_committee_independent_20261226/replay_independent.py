"""Recompute prior fixed-design Task6 model-only regret using independent
normal-equation residual construction + scalar objective loops.
No candidate export, new nominal fit, new labels, MC, or optimizer search.
Usage: python -B replay_independent.py /path/to/authorized/track1_private
Emits aggregate only; never print fitted arrays, design inputs or depths.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys,json,itertools,numpy as np,pandas as pd
P=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery')]
import wac_offset_transfer as w
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,encode,decode,mask
from mbcfet_kit import SPEC,with_w

def main():
    orig=pd.read_csv
    allowed={(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    reads=[]
    def guarded(path,*args,**kw):
        assert Path(path).resolve() in allowed
        reads.append(Path(path).name)
        return orig(path,*args,**kw)
    pd.read_csv=guarded
    try:
        grid=[with_w(dict(SPEC['reference_device'], ksp=case['ksp'], Tsp=case['Tsp'], wac=float(x)),W) for case in SPEC['wac_cases'] for W in SPEC['wac_widths_nm'] for x in np.linspace(0,1,21)]
        for d in grid:
            assert c.process_ok(d) and all(c.BOUNDS[k][0]<=d[k]<=c.BOUNDS[k][1] for k in c.DEV_KEYS+['W']) and d['Vth0']==SPEC['reference_device']['Vth0'] and 0<=d['wac']<=1
        g=pd.DataFrame(grid,columns=GEO)
        depth=np.array([d['wac'] for d in grid])
        Xg=b.feature_raw(g)
        nom,_,_=oc.load(P/'task1_vt_offset'/'checkpoint_private')
        labels=['all',*w.PANELS]
        pred={}
        for p in 'np':
            ds=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv')
            traingeom=ds[GEO].copy()
            assert len(ds)==800 and ds.design_id.is_unique and not ds[GEO+['wac']].duplicated().any()
            z=w.predict_nominal(nom,traingeom,p)
            zg=w.predict_nominal(nom,g,p)
            X=b.feature_raw(traingeom)
            Y=encode({k:ds[k].to_numpy() for k in KEYS})
            d=ds.wac.to_numpy()
            saved=[]
            for label in labels:
                t=np.full(len(ds),True) if label=='all' else ~mask(ds,label,p)
                assert t.sum()==(800 if label=='all' else 640)
                xt=X[t]
                u=xt.mean(axis=0)
                s=xt.std(axis=0)
                s[s==0]=1
                def features(xx,h):
                    x1=np.column_stack([np.ones(len(xx)),(xx-u)/s])
                    return np.hstack([h[:,None]**i*x1 for i in (1,2,3)])
                fa=features(xt,d[t])
                fg=features(Xg,depth)
                e=Y[t]-z[t]
                rs=e.std(axis=0)
                assert (rs>0).all()
                coef=np.linalg.solve(fa.T@fa+.1*np.eye(fa.shape[1]),fa.T@(e/rs))
                zr=zg+(fg@coef)*rs
                zr[:,w.FROZEN]=zg[:,w.FROZEN]
                assert np.array_equal(zr[depth==0],zg[depth==0])
                saved.append(decode(zr,g.W.to_numpy()))
            pred[p]=saved
        assert len(reads)==2
    finally:
        pd.read_csv=orig
    D=[]
    for n,p in itertools.product(range(5),repeat=2):
        t=np.asarray(c.logic_metrics(pred['n'][n],pred['p'][p])['tpd'])
        assert t.shape==(315,) and np.isfinite(t).all() and (t>0).all()
        D.append(t.reshape(15,21))
    D=np.array(D)
    R=np.zeros_like(D)
    j0=[];jr=[];upper0=[];upperr=[]
    for i in range(15):
        j0.append(min(range(21),key=lambda j:D[0,i,j]))
        for k in range(25):
            mn=min(D[k,i,:])
            for j in range(21):
                R[k,i,j]=100*((D[k,i,j]-mn)/mn)
        worst=[max(R[:,i,j]) for j in range(21)]
        jr.append(min(range(21),key=lambda j:worst[j]))
        upper0.append(worst[j0[-1]])
        upperr.append(worst[jr[-1]])
    def report(js):
        means=[float(sum(R[k,i,j] for i,j in enumerate(js))/15) for k in range(25)]
        mx=[float(max(R[k,i,j] for k in range(25))) for i,j in enumerate(js)]
        return dict(worst_scenario_mean=max(means),full_mean=means[0],mean_per_context_max=sum(mx)/15,maximum_context=max(mx),mean_scenario_mean=sum(means)/25,scenario_means_below_point3=sum(v<=.3 for v in means),contexts_max_below_point3=sum(v<=.3 for v in mx))
    o=dict(method='Independent same frozen recipe via normal equations, scalar argmin/minimax loops; no candidate output or nominal model update',array_shape=list(D.shape),positive_finite_count=int(D.size),wac_train_reads=len(reads),primary=report(j0),pointwise_minimax=report(jr),changed_rows=sum(j!=k for j,k in zip(j0,jr)),rows_worst_regret_improved=int(sum(a>b+1e-12 for a,b in zip(upper0,upperr))),pointwise_domination=all(a>=b-1e-12 for a,b in zip(upper0,upperr)),gate_worst_scenario_mean_improved=report(jr)['worst_scenario_mean']<report(j0)['worst_scenario_mean'],gate_full_mean_below_0p3=report(jr)['full_mean']<=.3)
    print(json.dumps(o,indent=2,allow_nan=False))
if __name__=='__main__':
    main()
