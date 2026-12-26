"""Independent static recount of the conditional-tail implicit-gradient experiment.
Reads protected inputs/receipts; writes aggregate verification only, no model calls.
"""
import collections,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import linprog
from scipy.stats import qmc
B=Path('track1_private')
D=B/'logic_implicit_boundary_20261226'
S=json.loads((D/'public_summary.json').read_text())
P=json.loads((D/'PRIVATE_DECISION.json').read_text())
data=Path('track1_in/extracted/2_참가자_스타터키트/data/spec.json')
spec=json.loads(data.read_text())
with np.load(B/'logic_raw_portfolio_20261226/PRIVATE_FROZEN_PORTFOLIO.npz',allow_pickle=False) as w:
    keys=list(w['keys']); idx=list(w['slots']).index('fast_24_all')
    x0=w['x'][idx].copy(); v0old=w['Vth0'][idx]
    supcap=float(w['support_caps'][idx]); dcap=float(w['speed_caps'][idx]);assert w['classes'][idx]=='A'
bounds=np.array([spec['bounds']['W' if k in ('Wn','Wp') else k] for k in keys])
span=bounds[:,1]-bounds[:,0];vlo,vhi=spec['bounds']['Vth0']
sig=spec['variation']['global_die_to_die_sigma']
cc=0
def check(x):
    global cc
    assert bool(x); cc+=1
def close(a,b,t=1e-10):
    check(np.allclose(a,b,rtol=t,atol=t,equal_nan=False))
def support(x):
    prob=1.
    for k in ('Lg','Tsh','Tis'):
        l,h=spec['bounds'][k];v=x[keys.index(k)];sd=sig[k+'_nm']
        prob*=ndtr((h-v)/sd)-ndtr((l-v)/sd)
    l,h=spec['bounds']['W'];a,b=x[keys.index('Wn')],x[keys.index('Wp')];sd=sig['W_nm']
    prob*=ndtr((h-max(a,b))/sd)-ndtr((l-min(a,b))/sd)
    return 1-prob
def legal(x):
    return (np.isfinite(x).all() and ((x>=bounds[:,0]) & (x<=bounds[:,1])).all()
         and 45-x[keys.index('Lg')]-2*x[keys.index('Tsp')]-2>=spec['process_rules']['min_contact_length_nm']
         and support(x)<=supcap+1e-12)
def same_shape(r,x):return np.array_equal(r['z'][:-1],x)
A=P['selected']['anchor'];v=A['v'];r0=np.array(A['r'])
target=.008;old=.001090908;tol=.00005
c=P['common'];ar=P['adaptive'];sr=P['sobol']
check(len(c)==8 and len(ar)==len(sr)==32 and ar[:8]==sr[:8]==c)
check(same_shape(A,x0))
check(len({r['key'] for r in ar})==len(ar));check(len({r['key'] for r in sr})==len(sr))
for bank,rows in (('common',c),('adaptive',ar[len(c):]),('sobol',sr[len(c):])):
    for r in rows:
        z=np.asarray(r['z'],dtype='<f8');k=hashlib.sha256(z.tobytes()).hexdigest()
        check(k==r['key']);check(json.loads((D/'PRIVATE_RECEIPTS'/f'{bank}_{k}.json').read_text())==r)
        check(legal(z[:-1]));check(vlo<=z[-1]<=vhi and z[-1]==r['v'])
        if r['valid']:
            close(support(z[:-1]),r['support']);check(0<=r['r'][2]<=1 and 0<=r['r'][0]<=r['r'][1]<=r['r'][2] and r['delay']>0)
check(len(list((D/'PRIVATE_RECEIPTS').glob('*.json')))==57)
def bracket(rows):
    rows=sorted(rows,key=lambda a:a['v'])
    rr=np.array([r['r'][1] for r in rows]);dd=np.array([r['delay'] for r in rows])
    check((np.diff(rr)<=1e-6*np.maximum(abs(rr[:-1]),abs(rr[1:]))).all())
    check((np.diff(dd)>=-1e-6*np.maximum(abs(dd[:-1]),abs(dd[1:]))).all())
    good=[r for r in rows if r['r'][1]<=target];bad=[r for r in rows if r['r'][1]>target]
    check(bool(good and bad));r=min(good,key=lambda r:r['v']);b=max(bad,key=lambda r:r['v'])
    w=r['v']-b['v'];g=target-r['r'][1];check(0<w<=tol and 0<=g<=tol)
    return r,w,g
a,w,g=bracket(c);check(a==A);close(S['anchor_root_bracket_width_V'],w);close(S['anchor_residual_probability'],g)
def eligible(r):return r['r'][1]<=target and r['r'][0]<=target and r['r'][0]<=r0[0]+tol and r['r'][2]<=r0[2]+tol and r['support']<=supcap+1e-12
def strict(r):return r['r'][2]<=old and r['delay']<=dcap and r['support']<=supcap
# Independently reconstruct 8 shape differences and V derivative from ordered receipts.
f=np.r_[A['r'],A['delay'],A['support']]
def val(r):return np.r_[r['r'],r['delay'],r['support']]
gr=np.zeros((5,8));lims=[];ii=8
for j in range(8):
    for sign in [1,-1]:
        x=x0.copy();x[j]+=sign*.005*span[j]
        if legal(x):
            z=ar[ii];ii+=1
            check(same_shape(z,x) and z['v']==v);gr[:,j]=(val(z)-f)/(sign*.005)
            lims.append((max(-.04,(bounds[j,0]-x0[j])/span[j]),min(.04,(bounds[j,1]-x0[j])/span[j])))
            break
    else:lims.append((0,0))
vgrow=ar[ii];dv=.001 if v+.001<=vhi else -.001
check(same_shape(vgrow,x0) and vgrow['v']==v+dv);vg=(val(vgrow)-f)/dv;ii+=1;check(vg[1]<-.001)
iv=-gr[1]/vg[1];gg=gr+vg[:,None]*iv
contact=np.zeros(8);contact[keys.index('Lg')]=span[keys.index('Lg')];contact[keys.index('Tsp')]=2*span[keys.index('Tsp')]
rhs=45-x0[keys.index('Lg')]-2*x0[keys.index('Tsp')]-2-spec['process_rules']['min_contact_length_nm']
mat=np.stack([contact,iv,-iv,gg[4],gg[0]/.001,gg[2]/.001]);bb=np.array([rhs,vhi-v,v-vlo,supcap-A['support'],0.,0.])
fit=linprog(gg[3],A_ub=mat,b_ub=bb,bounds=lims,method='highs')
check(fit.success and gg[3]@fit.x< -1e-9 and (mat@fit.x<=bb+1e-9).all())
# Consecutive root shape groups identified from exact geometry-only values.
def groups(rows):
    out=[]
    for r in rows:
        if not out or not same_shape(out[-1][0],r['z'][:-1]):out.append([])
        out[-1].append(r)
    return out
ag=groups(ar[ii:]);sg=groups(sr[len(c):]);check(len(ag)==len(P['ad_roots'])==2);check(len(sg)==len(P['sob_roots'])==3)
frac=[f for f in (1,.5,.25) if legal(x0+f*span*fit.x) and vlo<=v+f*(iv@fit.x)<=vhi]
for ggx,frac_ in zip(ag,frac):
    close(ggx[0]['z'][:-1],x0+frac_*span*fit.x,1e-13)
# Sobol legal first shapes in fixed order.
seq=qmc.Sobol(8,scramble=True,seed=20261226092402).random_base2(8)
legal_shapes=[];proposed=0
for u in seq:
    proposed+=1;x=x0+(2*u-1)*.04*span
    if legal(x):legal_shapes.append(x.copy())
    if len(legal_shapes)==len(sg):break
for ggx,x in zip(sg,legal_shapes):close(ggx[0]['z'][:-1],x,1e-13)
check(proposed==S['sobol_proposed'])
ref=A['delay']/(1-S['anchor_gain_pct']/100) # reference consistency only, no model calls
gain=lambda r:100*(1-r['delay']/ref)
close(-100*(gg[3]@fit.x)/ref,S['lp_predicted_gain_pp'])
best={}
for name,recs,grps,rows in (('adaptive',P['ad_roots'],ag,ar),('sobol',P['sob_roots'],sg,sr)):
    for rt,gp in zip(recs,grps):
        check(rt['root_samples']==len(gp))
        if rt['status']=='verified':
            row,w,delta=bracket(gp);check(row==rt['row']);close(w,rt['width']);close(delta,rt['gap']);check(rt['eligible']==eligible(row))
        else:check(rt['status']=='budget' and 'row' not in rt)
    b=min([A]+[p['row'] for p in recs if p.get('eligible')],key=lambda x:x['delay'])
    check(b==P['selected'][name]);best[name]=b
    ss=S[name]
    for k,z in {'charged_risk_calls':len(rows),'root_attempts':len(recs),'root_verified':sum(r['status']=='verified' for r in recs),'eligible_nonanchor':sum(r.get('eligible',False) for r in recs),'strict_count_incl_anchor':int(strict(A))+sum(strict(r['row']) for r in recs if r.get('eligible')),'best_old_strict':strict(b),'last_partial_root':recs[-1]['status']=='budget'}.items():check(ss[k]==z)
    close(gain(b),ss['best_gain_pct']);close(b['delay'],ss['best_delay_proxy_ps'])
a,b=best['adaptive'],best['sobol']
gates={'material_vs_anchor':gain(a)>=gain(A)+.30,'material_vs_baseline':gain(a)>=gain(b)+.30,
       'raw_nonregress':a['r'][0]<=b['r'][0]+tol,'stress_nonregress':a['r'][2]<=b['r'][2]+tol,
       'old_strict_nonloss':(not(strict(A) or strict(b))) or strict(a),'eligible':eligible(a)}
check(gates==S['development_gates']);check(all(gates.values())==P['gate']==S['development_gate'])
check(S['actual_risk_calls']==56 and S['root_qmc_nodes']==1024)
out={'scope':'static independent receipt/shape/gradient/LP/root/selection recount; no model calls; reference scale internally cross-checked, not independently recomputed','checks':cc,'logical_calls_each':32,'common_calls':8,'actual_risk_calls':56,'legal_receipts_verified':56,'shape_stencils':ii-9,'adaptive_verified_roots':S['adaptive']['root_verified'],'sobol_verified_roots':S['sobol']['root_verified'],'root_brackets_and_eligibility_verified':True,'exact_sobol_and_lp_shape_reconstructed':True,'development_gains_pct':[S['anchor_gain_pct'],S['sobol']['best_gain_pct'],S['adaptive']['best_gain_pct']],'development_gate':S['development_gate'],'adopted':False,'old_guard_changed':False}
print(json.dumps(out,indent=2))
