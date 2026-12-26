import json,numpy as np
from pathlib import Path
P=Path('track1_private')
def q(a): return np.quantile(a,[0,.25,.5,.75,1]).tolist() if len(a) else None
def desc(v,ok,bs,best,sup):
 v=np.asarray(v,float);ok=np.asarray(ok,bool);sup=np.asarray(sup,float);rows=[]
 for j in range(len(bs)+1):
  lo=-np.inf if j==0 else bs[j-1];hi=np.inf if j==len(bs) else bs[j];i=(v>=lo)&(v<hi)
  rows.append(dict(band=[None if not np.isfinite(lo) else lo,None if not np.isfinite(hi) else hi],n=int(i.sum()),raw=int((i&ok).sum()),rate=float(ok[i].mean()) if i.any() else None))
 return dict(n=len(v),raw=int(ok.sum()),rate=float(ok.mean()),performance_mean=float(v.mean()),performance_quantiles=q(v),feasible_quantiles=q(v[ok]),at_or_above_baseline_performance=int((v>=best-1e-12).sum()),feasible_at_or_above_baseline_performance=int((ok&(v>=best-1e-12)).sum()),support_mean=float(sup.mean()),support_quantiles=q(sup),feasible_support_quantiles=q(sup[ok]),bands=rows)
def standardize(a,b):
 both=[(x,y) for x,y in zip(a['bands'],b['bands']) if x['n'] and y['n']];n=sum(x['n']+y['n'] for x,y in both)
 return dict(common_bands=len(both),rows_sobol=sum(x['n'] for x,y in both),rows_pareto=sum(y['n'] for x,y in both),pooled_band_weighted_rate_sobol=sum((x['n']+y['n'])*x['rate'] for x,y in both)/n if n else None,pooled_band_weighted_rate_pareto=sum((x['n']+y['n'])*y['rate'] for x,y in both)/n if n else None)
t=json.loads((P/'logic_pareto_compare_20261226/PRIVATE_AUDIT.json').read_text());o=t['PRIVATE_OBJECTIVE_ROWS'];so=np.asarray(o['sobol']);pa=np.asarray(o['pareto']);assert so.shape==pa.shape==(128,7) and np.array_equal(so[:32],pa[:32]);si=np.arange(56);pi=np.r_[np.arange(32),np.arange(56,64),np.arange(88,96),np.arange(120,128)];assert t['crossarm_overlap_inputs']==56 and np.array_equal(so[si],pa[pi]);ref=o['reference_delay_proxy'];thr=t['raw_screen_target'];g=lambda a:100*(1-a[:,0]/ref);f=lambda a:(a[:,6]>0)&(a[:,1]<=thr);assert f(so).sum()==21 and f(pa).sum()==64;best=g(so)[f(so)].max();bs=[0,5,10,15,17.5];out={'Task4':{'all':{},'exclude_initial':{},'exclude_all_shared':{},'best_sobol':float(best),'support':'variation-box exit'}}
for name,a,shared in [('sobol',so,si),('pareto',pa,pi)]:
 for subset,r in [('all',a),('exclude_initial',a[32:]),('exclude_all_shared',np.delete(a,shared,axis=0))]:out['Task4'][subset][name]=desc(g(r),f(r),bs,best,r[:,5])
for k in ['exclude_initial','exclude_all_shared']:
 a=out['Task4'][k];a['standardized']=standardize(a['sobol'],a['pareto'])
s=json.loads((P/'sram_trust_pareto_20261226/PRIVATE_DISCOVERY.json').read_text())['rows'];so=s['sobol'];pa=s['pareto'];assert len(so)==len(pa)==32 and so[:8]==pa[:8];g=lambda r:np.array([x['area'] for x in r]);f=lambda r:np.array([x['raw'] for x in r]);su=lambda r:np.array([x['nn_max'] for x in r]);assert f(so).sum()==14 and f(pa).sum()==27;best=g(so)[f(so)].max();bs=[1.25,1.5,1.75,2,2.5];out['SRAM']={'all':{},'exclude_common8':{},'exclude_common8_rounded_sensitivity':{},'best_sobol':float(best),'support':'max role NN/q90'}
for name,r in [('sobol',so),('pareto',pa)]:
 out['SRAM']['all'][name]=desc(g(r),f(r),bs,best,su(r));r=r[8:];out['SRAM']['exclude_common8'][name]=desc(g(r),f(r),bs,best,su(r));out['SRAM']['exclude_common8_rounded_sensitivity'][name]=desc(np.round(g(r),12),f(r),bs,best,su(r))
for k in ['exclude_common8','exclude_common8_rounded_sensitivity']:
 a=out['SRAM'][k];a['standardized']=standardize(a['sobol'],a['pareto'])
print(json.dumps(out,indent=2,allow_nan=False))
