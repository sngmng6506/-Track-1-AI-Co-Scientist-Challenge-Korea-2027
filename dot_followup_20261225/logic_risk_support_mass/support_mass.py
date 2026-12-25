"""Risk-mass support diagnostic on frozen prior 5/16. No new candidate or MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import ast,contextlib,hashlib,io,json,sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import qmc,norm
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/k) for k in ('latent_proposal_q4096','task1_vt_offset','sram_supported_pool')]
from pool import DEV_KEYS,BOUNDS,setup_nn,nn_ratio
import replay_q4096 as replay
from offset_circuit_model import fit_model
from mbcfet_kit import compact as c
from mbcfet_kit.variation import G
KEYS=[k for k in DEV_KEYS if k!='Vth0']+['Wn','Wp']
SIG=np.array([G['Lg_nm'],G['Tsh_nm'],G['W_nm'],G['Tis_nm'],G['Vth_V']])
SEEDS=(271208,271220)
CAPS={'stress':3e-9/1.35,'raw':3e-9,'sensitivity':2.645e-9}
TARGETS={'stress':.001090908,'raw':.01,'sensitivity':.01}
CLASSES={'A':(.75,6.6),'B':(.35,6.85)}
SRC=ROOT/'practical'/'conditional_logic.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(x,y):assert np.allclose(x,y,rtol=1e-10,atol=1e-12),(np.shape(x),np.shape(y))
def stats(z):
 z=np.asarray(z,float)
 if not len(z):return None
 assert np.isfinite(z).all()
 return {k:float(v) for k,v in [('min',z.min()),('mean',z.mean()),('median',np.median(z)),('max',z.max())]}
def geometry(X,V,W):
 g=np.stack([V if k=='Vth0' else X[:,KEYS.index(k)] for k in DEV_KEYS],1)
 return g,X[:,KEYS.index(W)]
def make_ns(m):
 tree=ast.parse(SRC.read_text());wanted={'shape_dict','cond_batch','support','delay'}
 tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
 assert {n.name for n in tree.body}==wanted
 cond=next(n for n in tree.body if n.name=='cond_batch')
 returns=[n for n in cond.body if isinstance(n,ast.Return)]
 assert len(returns)==1 and ast.unparse(returns[0].value)=='result.mean(1)'
 returns[0].value=ast.Name(id='result',ctx=ast.Load())
 ns={'np':np,'c':c,'G':G,'ndtr':ndtr,'model':m,'keys':KEYS,'sig':SIG,'z99':norm.ppf(.99),'leakcap':CAPS['stress']}
 exec(compile(ast.fix_missing_locations(tree),str(SRC),'exec'),ns)
 return ns
def mask(X,Z):
 parts={}
 for k,s in [('Lg',0),('Tsh',1),('Tis',3)]:
  z=X[:,KEYS.index(k),None]+Z[None,:,s];lo,hi=BOUNDS[k];parts[k]=(z<lo)|(z>hi)
 lo,hi=BOUNDS['W'];Wn=X[:,KEYS.index('Wn'),None]+Z[None,:,2];Wp=X[:,KEYS.index('Wp'),None]+Z[None,:,2]
 parts['W']=(Wn<lo)|(Wn>hi)|(Wp<lo)|(Wp>hi)
 return np.logical_or.reduce(list(parts.values())),parts
def evaluate(ns,X,V,old_classes=None):
 n=len(X);bounds=np.array([BOUNDS.get(k,BOUNDS['W']) for k in KEYS])
 assert np.all((X>=bounds[:,0])&(X<=bounds[:,1])) and np.all((V>=BOUNDS['Vth0'][0])&(V<=BOUNDS['Vth0'][1]))
 assert c.process_ok({k:X[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')}).all()
 support=ns['support'](X);D=ns['delay'](X,V)
 raw,params=setup_nn()
 geom_n,wn=geometry(X,V,'Wn');geom_p,wp=geometry(X,V,'Wp')
 near=np.column_stack([nn_ratio(geom_n,wn,'n',params),nn_ratio(geom_p,wp,'p',params)])
 out={'points':n,'delay_ps_stats':stats(D),'analytic_any_geom_width_box_exit_pct_stats':stats(100*support),'nominal_full8D_NN_both':int((near<=1+1e-12).all(1).sum()),'by_seed':{},'classes':{}}
 keep=[]
 for seed in SEEDS:
  Z=norm.ppf(qmc.Sobol(5,scramble=True,seed=seed).random_base2(12))*SIG
  m,parts=mask(X,Z);q=m.mean(1)
  assert np.all(q>0) and np.all(q<1)
  # Direct probability using bounded support events on frozen quadrature nodes.
  r={};rec={'geom_node_exit_pct_stats':stats(100*q),'analytic_minus_q4096_exit_abs_max_pct':float(100*np.max(abs(support-q))),
       'axis_exit_node_mean_pct':{k:float(100*v.mean()) for k,v in parts.items()},'caps':{}}
  for name,cap in CAPS.items():
   ns['leakcap']=cap
   values=np.concatenate([ns['cond_batch'](X[i:i+8],V[i:i+8],Z) for i in range(0,n,8)])
   assert values.shape==m.shape and np.isfinite(values).all() and np.all((values>=0)&(values<=1))
   total=values.mean(1);outside=(values*m).mean(1);inside=(values*~m).mean(1);close(total,outside+inside)
   share=outside/total;assert np.all(total>0)
   target=TARGETS[name];passing=total<=target
   # Unconditional mean of integrand on both sets. Sensitivity only
   # conditional on interior being exactly known; not actual guarantee.
   rec['caps'][name]={'risk_pct_stats':stats(100*total),
      'inside_contribution_pct_stats':stats(100*inside),
      'outside_contribution_pct_stats':stats(100*outside),
      'out_risk_share_pct_stats':stats(100*share),
      'out_share_to_out_measure_ratio_stats':stats(share/q),
      'outside_conditional_mean_risk_pct_stats':stats(100*outside/q),
      'inside_conditional_mean_risk_pct_stats':stats(100*inside/(1-q)),
      'inside_alone_exceeds_target':int((inside>target).sum()),
      'passing_total':int(passing.sum()),
      'passing_exterior_additive_avg_error_headroom_pp_stats':stats(100*(target-total[passing])/q[passing]),
      'arbitrary_exterior_worstcase_risk_pct_stats':stats(100*(inside+q))}
   r[name]=total
  out['by_seed'][str(seed)]=rec;keep.append(r)
  print('tape',n,seed,'box',rec['geom_node_exit_pct_stats'],'risk', [(k,rec['caps'][k]['risk_pct_stats']['mean'],rec['caps'][k]['out_risk_share_pct_stats']['mean']) for k in CAPS],flush=True)
 cube={k:np.stack([r[k] for r in keep],1) for k in CAPS}
 for label,(sl,dl) in CLASSES.items():
  a=np.ones(n,bool) if old_classes is None else old_classes==label
  elig=a&(support<=sl);sp=D<=dl
  out['classes'][label]={'eligible_support':int(elig.sum()),'speed_guard':int((a&sp).sum()),'eligible_speed_guard':int((elig&sp).sum()),
       'joint_by_both_seeds':{k:int((elig&sp&(v<=TARGETS[k]).all(1)).sum()) for k,v in cube.items()},
       'best_delay_ps_on_stress_both_seed_support':float(np.min(D[elig&(cube['stress']<=TARGETS['stress']).all(1)])) if (elig&(cube['stress']<=TARGETS['stress']).all(1)).any() else None}
 return out,cube,D,support

def main():
 for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
  dg,p=line.split(maxsplit=1);assert sha(HERE/p)==dg
 prior_old=json.loads((ROOT/'offset_proposal_q4096/aggregate.json').read_text())['offset']
 prior_new=json.loads((ROOT/'logic_supported_search/aggregate.json').read_text())
 prior_delay=json.loads((ROOT/'logic_risk_engine/shortlist_aggregate.json').read_text())
 assert sha(SRC)==prior_new['original_conditional_sha256']
 # Archived reconstruction logs are private; preserve original source and output.
 with contextlib.redirect_stdout(io.StringIO()):
  old,_=replay.reconstruct()
 X=np.asarray(old['x']);V=np.asarray(old['v']);classes=np.asarray(old['classes']);assert X.shape==(5,len(KEYS))
 new=np.load(ROOT/'logic_supported_search/private_shortlist.npz',allow_pickle=False)
 Y=new['x'];U=new['Vth0'];assert tuple(new['keys'])==tuple(KEYS) and Y.shape==(16,len(KEYS))
 m=fit_model('kit_area');ns=make_ns(m)
 A,cube,delay,support=evaluate(ns,X,V,classes)
 # Fingerprints for old seed common to previously verified proposals.
 close(support,old['sup']);close([delay.min(),delay.max()],prior_old['speed_range_ps'])
 for name in ('stress','raw'):
  q=cube[name][:,0];p=prior_old['q4096'];t=TARGETS[name]
  close(q.mean(),p[name+'_mean']);close(q.min()/t,p['min_'+name+'_over_'+('target' if name=='stress' else '1pct')])
  close(q.max()/t,p['max_'+name+'_over_'+('target' if name=='stress' else '1pct')])
  assert int((q<=t).sum())==p['stress_leq_target' if name=='stress' else 'raw_leq_1pct']
 B,cube,D,S=evaluate(ns,Y,U)
 for name in CAPS:
  n=prior_new['verification']['offset_RBF'];q=cube[name]
  close(q.mean(),n[name+'_mean_of_seed_means']);close(q.max(1).min(),n[name+'_minimax_risk'])
  assert int((q<=TARGETS[name]).all(1).sum())==n[name+'_both_seed_pass']
 for label,(s,d) in CLASSES.items():
  keep=S<=s;assert int(keep.sum())==prior_delay['classes'][label]['support_stress_both_seed_pass']
  close(D[keep].min(),prior_delay['classes'][label]['min_delay_ps_stress_supported'])
 out={'scope':'Immutable prior speed-first 5 and risk-first 16, same offset model, exact per-node conditional leakage solver and two already used q4096 seeds. Different frozen populations (not matched design change). No new design/rule/official risk/circuit evidence. OOD means nominal geometry bound only, not a training hull, physical failure or unknown oracle estimate.',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'old_common_seed_fingerprints_pass':True,'new_both_seed_fingerprints_pass':True,
      'old_speed_first':A,'new_risk_first':B}
 (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
