import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import ast,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
kit=Path('track1_in/extracted/2_참가자_스타터키트').resolve();sys.path.insert(0,str(kit))
from mbcfet_kit.compact import ids,cgg,idvg,idvd,cvg,VG_GRID,VD_GRID,VDD,PHIT,NSH,finalize,process_ok,CP_KEYS,id_int
KEYS=['Vt0','dibl','n','K','Rs','Cint','Cside'];IVD=np.r_[29:36,37:44]
def funcs(path,names):
 tree=ast.parse(Path(path).read_text());f=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert {n.name for n in f}==set(names);exec(compile(ast.Module(body=f,type_ignores=[]),'<public-source-functions>','exec'),globals())
funcs(sys.argv[1],['rawz','shares','decode','forward','per_errors']);funcs(sys.argv[2],['recover'])
F={'IdVg':list(range(28)),'IdVd':list(IVD),'Cgg':list(range(44,58))};T={'IdVg':.05*.00017570395987276068,'IdVd':.05*.00028757327928438203,'Cgg':.05*7.235359965920423e-05}
def forward64(z,W,sh):
 cp=decode(z,W,sh);q={k:np.asarray(v)[:,None]for k,v in cp.items()};return np.column_stack([np.log10(ids(q,VG_GRID,.05,iters=64)),np.log10(ids(q,VG_GRID,VDD,iters=64)),ids(q,VDD/2,VD_GRID,iters=64),ids(q,VDD,VD_GRID,iters=64),cgg(q,VG_GRID)])
def err(f,y):
 e=np.zeros_like(y);e[:,:28]=f[:,:28]-y[:,:28];e[:,IVD]=(f[:,IVD]-y[:,IVD])/y[:,IVD];e[:,44:]=(f[:,44:]-y[:,44:])/y[:,44:];return e
def metrics(e,cols):
 A={};B={}
 for fam,idx in F.items():
  a=e[:,idx];aa=np.abs(a);ma=aa.mean(0);q=np.quantile(aa,.95,axis=0);sg=a.mean(0);B[fam]={cols[i]:dict(MAE=float(x),p95=float(v),signed_mean=float(s))for i,x,v,s in zip(idx,ma,q,sg)};A[fam]={'mean_abs':float(aa.mean()),'p95_all':float(np.quantile(aa,.95)),'worst_bias_mean_abs':float(ma.max()),'worst_bias_p95':float(q.max()),'max_abs_signed_bias':float(abs(sg).max()),'max_individual_abs':float(aa.max())}
 return A,B
cells={}
for p in 'np':
 d=pd.read_csv(kit/'data'/f'device_train_{p}.csv');assert len(d)==1200 and d.design_id.is_unique and set(d.type)=={p};cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and len(set(cols))==58;y=d[cols].to_numpy(float);W=d.W.to_numpy();assert np.isfinite(y).all() and np.all(y[:,IVD]>0) and np.all(y[:,44:]>0) and np.all(y[:,[28,36]]==0);sh=shares(d);z0=rawz(d);z1,di=recover(d,cols);f0=forward(z0,W,sh);f1=forward(z1,W,sh);f2=forward64(z1,W,sh)
 for f in [f0,f1,f2]:assert f.shape==y.shape and np.isfinite(f).all() and np.all(f[:,[28,36]]==0) and np.all(f[:,IVD]>0) and np.all(f[:,44:]>0)
 E0,E1,E2=err(f0,y),err(f1,y),err(f2,y);A={};B={}
 for name,e in [('raw24',E0),('recovered24',E1),('recovered64',E2),('solver_difference64minus24',E2-E1)]:A[name],B[name]=metrics(e,cols)
 cells[p]={'rows':len(d),'metrics':A,'per_bias':B,'recovery_diagnostics':di}
gates={}
for fam,threshold in T.items():
 mean=all(cells[p]['metrics']['recovered24'][fam]['mean_abs']>threshold for p in 'np');shared=[]
 for k,a in cells['n']['per_bias']['recovered24'][fam].items():
  b=cells['p']['per_bias']['recovered24'][fam][k]
  if a['p95']>1e-4 and b['p95']>1e-4 and abs(a['signed_mean'])>5e-5 and abs(b['signed_mean'])>5e-5 and a['signed_mean']*b['signed_mean']>0:shared.append(k)
 num=all(cells[p]['metrics']['solver_difference64minus24'][fam]['mean_abs']<=.5*cells[p]['metrics']['recovered24'][fam]['mean_abs'] for p in 'np');gates[fam]={'mean_threshold':threshold,'both_mean_exceeds':mean,'same_bias_sign_pattern_count':len(shared),'not_dominated_solver_difference':num,'pass':bool(mean and shared and num)}
print(json.dumps({'scope':'Supplied nominal TRAIN CP extraction/representation oracle; no learned predictor, no extra labels, no actual circuit or hidden score','cells':cells,'materiality_gates':gates,'warp_warranted':any(v['pass']for v in gates.values())},allow_nan=False))
