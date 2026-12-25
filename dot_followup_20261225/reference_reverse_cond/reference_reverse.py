"""Model-only official reference conditional overdrive inversion, both polarities."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import ast,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import qmc,norm
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ('practical','latent_kernel','task1_vt_offset')]
import hybrid_circuit_model as H
import offset_circuit_model as O
from mbcfet_kit import compact as c
from mbcfet_kit.variation import G
SIG=np.array([G['Lg_nm'],G['Tsh_nm'],G['W_nm'],G['Tis_nm'],G['Vth_V']])
KEYS=[k for k in c.DEV_KEYS if k!='Vth0']+['Wn','Wp']
SRC=ROOT/'practical'/'conditional_logic.py'

def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def nodes(seed):
    u=qmc.Sobol(5,scramble=True,seed=seed).random_base2(12)
    need(np.all((u>0)&(u<1)),'Sobol endpoint')
    return norm.ppf(u)*SIG[None,:]

def fixed_inputs():
    ref=dict(c.SPEC['reference_device']);logic=c.SPEC['reference_logic'];ref['Vth0']=logic['Vth0']
    need(set(ref)==set(c.DEV_KEYS) and c.process_ok(ref),'reference input schema')
    geom={p:dict(ref,W=logic['W'+p]) for p in 'np'}
    return geom,np.asarray([[ref[k] if k in ref else logic[k] for k in KEYS]]),np.asarray([ref['Vth0']])

def cache(model,geom,Z,parity):
    var={k:Z[:,j][None,:] for j,k in enumerate(('dLg','dTsh','dW','dTis'))}
    pp={p:model(geom[p],p,var) for p in 'np'}
    observed={}
    for p in 'np':
        base=pp[p]
        need(all(np.shape(base[k])==(1,len(Z)) and np.isfinite(base[k]).all() and (base[k]>0).all() for k in c.CP_KEYS),'invalid cached CP')
        shifted={**base,'Vt0':base['Vt0']+Z[:,4][None,:]}
        if parity:
            direct=model(geom[p],p,{**var,'dVt':Z[:,4][None,:]})
            for k in base:
                need(np.array_equal(direct[k],shifted[k]),'dVt additive parity '+p+' '+k)
        observed[p]=c.ids(shifted,0.,c.VDD).ravel()
        need(np.isfinite(observed[p]).all() and (observed[p]>=0).all(),'sample polarity Ioff')
    return {p:{k:v.ravel() for k,v in pp[p].items()} for p in 'np'},observed

def ctail(cap,observed,base):
    """For sampled-polarity current i, integrate other current>2cap-i.
    Need y>0 and w=VDD-2*y*Rs>0. For intrinsic overdrive t>0,
    I=K*t*w / ((.06+.25*t)^1.8+w^1.8)^(1/1.8), strictly increasing,
    max 4*K*w. Invert t between y/K and y*(.06+w)/(K*w-.25*y).
    The upper bracket uses L_p norm <= L_1 norm; lower uses norm>=w.
    Shift threshold then follows by stable inverse of softplus.
    """
    y=2.*cap-observed; w=c.VDD-2.*y*base['Rs']
    result=np.zeros_like(y);result[y<=0]=1.
    ok=(y>0)&(w>0)&(y<4*base['K']*w)
    if not ok.any():return float(result.mean())
    yy=y[ok]; ww=w[ok]; K=base['K'][ok]
    lo=yy/K;hi=yy*(.06+ww)/(K*ww-.25*yy)
    def value(t):return K*t*ww/((.06+.25*t)**1.8+ww**1.8)**(1/1.8)
    need(np.isfinite(lo).all() and np.isfinite(hi).all() and (0<lo).all() and (lo<=hi).all(),'invalid vgt bracket')
    need(np.all(value(lo)<=yy*(1+1e-12)) and np.all(value(hi)>=yy*(1-1e-12)),'monotone vgt bracket failure')
    for _ in range(48):
        mid=(lo+hi)*.5;below=value(mid)<yy
        lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
    t=(lo+hi)*.5
    nphi=base['n'][ok]*c.PHIT;a=t/nphi
    # log(expm1(a)) stable even for large a or a near 0.
    logex=a+np.log(-np.expm1(-a))
    shift=-yy*base['Rs'][ok]+base['dibl'][ok]*ww-base['Vt0'][ok]-nphi*logex
    need(np.isfinite(shift).all(),'invalid shift inversion')
    need(np.all(np.abs(value(t)/yy-1)<1e-10),'intrinsic current inversion closure')
    result[ok]=ndtr(shift/G['Vth_V'])
    need(np.isfinite(result).all() and np.all((result>=0)&(result<=1)), 'invalid probability')
    return float(result.mean())

def p99(observed,base):
    lo,hi=.1e-9,100e-9
    if not (ctail(lo,observed,base)>.01 and ctail(hi,observed,base)<=.01):
        raise ValueError('HOLD reference p99 not bracketed')
    for _ in range(30):
        mid=(lo+hi)*.5
        if ctail(mid,observed,base)>.01:lo=mid
        else:hi=mid
    return (lo+hi)*.5

def locked_cond(model,x,v,Z):
    # Extract exact immutable original functions without import-time fit.
    tree=ast.parse(SRC.read_text());names={'shape_dict','cond_batch'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    need({n.name for n in tree.body}==names,'locked source functions')
    ns={'np':np,'c':c,'keys':KEYS,'ndtr':ndtr,'G':G,'model':model,'leakcap':3e-9}
    exec(compile(tree,str(SRC),'exec'),ns)
    return float(ns['cond_batch'](x,v,Z)[0])

def summarize(values):
    a=np.asarray(values)
    return {'mean':float(a.mean()),'min':float(a.min()),'max':float(a.max()),'std':float(a.std(ddof=1)),'range':float(np.ptp(a))}

def main():
    start=time.perf_counter();geom,x,v=fixed_inputs();res={}
    for name,fitter in [('B_RBF',H.fit_model),('offset_RBF',O.fit_model)]:
        model=fitter('kit_area');rows=[]
        for seed in range(271220,271228):
            Z=nodes(seed);bases,observed=cache(model,geom,Z,parity=seed==271220)
            rr={};
            for q in (1024,4096):
                for sampled,integrated in [('n','p'),('p','n')]:
                    fixed={k:y[:q] for k,y in bases[integrated].items()};o=observed[sampled][:q]
                    rr[f'q{q}_integrate_{integrated}']={'risk_3nA':ctail(3e-9,o,fixed),'p99_nA':p99(o,fixed)*1e9}
            if seed==271220:
                locked=locked_cond(model,x,v,Z);exact=rr['q4096_integrate_p']['risk_3nA']
                parity={'legacy_risk_3nA':locked,'independent_risk_3nA':exact,'absolute_difference':abs(locked-exact)}
                need(abs(locked-exact)<1e-6,'original conditional parity error')
            rows.append({'seed':seed,**rr});print(name,seed,json.dumps(rr),flush=True)
        sm={k:{m:summarize([r[k][m] for r in rows]) for m in ('risk_3nA','p99_nA')} for k in rows[0] if k!='seed'}
        comparison={f'q{q}':{m:summarize([abs(r[f'q{q}_integrate_p'][m]-r[f'q{q}_integrate_n'][m]) for r in rows]) for m in ('risk_3nA','p99_nA')}for q in (1024,4096)}
        res[name]={'original_locked_parity_first_seed':parity,'summary':sm,'direction_absolute_difference':comparison,'per_seed_aggregates':rows}
    out={'scope':'fixed official reference, supplied-model Gaussian conditional tail/p99 only, no true MC or score','status':'COMPLETE','sources_sha256':{'original_locked':sha(SRC),'code':sha(Path(__file__)),'lock':sha(HERE/'LOCK.md')},'results':res,'elapsed_seconds':time.perf_counter()-start}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
