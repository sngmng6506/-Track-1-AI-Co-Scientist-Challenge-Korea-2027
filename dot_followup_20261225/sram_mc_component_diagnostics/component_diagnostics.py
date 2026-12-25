"""Post-gate same-tape decomposition of SRAM root component dispersion (model-only)."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,copy
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sram_nonlinear_mc'),str(HERE.parent/'delivery')]
from nonlinear_mc import (
    locked_inputs,fit_model,Audit,SEEDS,NMC,ARMS,POL,DEV_KEYS,THRESHOLDS,sha
)
from sram_locked_reconstruction import AXES,SIGMA,STEP
from mbcfet_kit.variation import sram_mc
from mbcfet_kit.compact import sram_metrics,ids,VDD
K=('vm','vw','v0','wm','rm')
ROOTS=K[:3]
PAIR={'wm':'vw','rm':'v0'}

def summary(z):
    z=np.asarray(z,float)
    assert len(z) and np.isfinite(z).all()
    return {k:float(a) for k,a in zip(('min','mean','median','max'),(z.min(),z.mean(),np.median(z),z.max()))}

def cov(x,y):
    return np.mean((x-x.mean())*(y-y.mean()))

def dists(z):
    z=1e3*np.asarray(z)
    u=z-z.mean();s=z.std()
    assert s>0
    return dict(mean_mV=z.mean(),sd_mV=s,skew=np.mean(u**3)/s**3,
                q01_from_mean_sd=np.quantile(u,.01)/s,q99_from_mean_sd=np.quantile(u,.99)/s)

class CapturedAudit(Audit):
    def __init__(self,m):
        super().__init__(m)
        self.draws=[];self.cp=[]
    def __call__(self,d,typ,var):
        self.draws.append(np.column_stack([np.asarray(var[a])/s for a,s in zip(AXES,SIGMA)]))
        cp=super().__call__(d,typ,var)
        self.cp.append(cp)
        return cp

def fd(model,x):
    ds=[dict(zip(DEV_KEYS,x['geometry'].T),W=x['widths'][:,i]) for i in range(5)]
    base=[model(d,p) for d,p in zip(ds,POL)]
    nom=sram_metrics(*base)
    grads={k:np.empty((5,5,5)) for k in K}
    for r in range(5):
        for j,(a,s) in enumerate(zip(AXES,SIGMA)):
            vals=[]
            for sign in (-1,1):
                pp=base.copy();pp[r]=model(ds[r],POL[r],{a:sign*STEP*s})
                vals.append(sram_metrics(*pp))
            for k in K:
                grads[k][:,r,j]=(vals[1][k]-vals[0][k])/(2*STEP)
    for k,comp in PAIR.items():
        assert np.max(abs(grads[k]-(grads['vm']-grads[comp])))<1e-13
    assert (grads['vm'][:,:3,:]==0).all()
    assert (grads['vw'][:,[1,3,4],:]==0).all()
    assert (grads['v0'][:,[2,3,4],:]==0).all()
    return nom,grads

def root_diag(M,cp):
    pg,pd,pu,pd2,pu2=cp
    F={'vm':lambda v:ids(pd2,v,v)-ids(pu2,VDD-v,VDD-v),
       'vw':lambda v:ids(pg,VDD,v)-ids(pu,VDD,VDD-v),
       'v0':lambda v:ids(pd,VDD,v)-ids(pg,VDD-v,VDD-v)}
    o={}
    for k,f in F.items():
        hi=VDD*.5 if k=='v0' else VDD
        v=M[k];lo_sign=f(0.);hi_sign=f(hi)
        tol=hi*2**-22
        bracket=(lo_sign<=0)&(hi_sign>=0)
        neg=f(np.maximum(v-tol,0.));pos=f(np.minimum(v+tol,hi))
        o[k]={'invalid_endpoint_bracket_count':int((~bracket).sum()),
              'boundary_near_count':int(((v<=tol)|(v>=hi-tol)).sum()),
              'local_refined_bracket_failure_count':int(np.sum(bracket&((neg>0)|(pos<0)))),
              'residual_abs_max_A':float(np.max(abs(f(v))))}
    return o

def aggregate(flat):
    out={}
    for k,v in flat.items():
        assert all(isinstance(a,(float,int,np.number)) for a in v),k
        out[k]=summary(v)
    return out

def main():
    x,A,chk=locked_inputs()
    previous=json.loads((HERE.parent/'sram_nonlinear_mc'/'PRIVATE_seed_cell_metrics.json').read_text())
    input_hashes=dict(chk)
    input_hashes['existing_seed_cell_metrics.json']=sha(HERE.parent/'sram_nonlinear_mc'/'PRIVATE_seed_cell_metrics.json')
    base=fit_model('kit_area')
    results={}
    for mode in ARMS:
        m=copy.copy(base);m.avt_mode=mode;m.avt=A[mode].copy()
        nom,g=fd(m,x)
        fdsd={k:np.linalg.norm(v.reshape(5,25),axis=1) for k,v in g.items()}
        if mode in ARMS[1:]:
            prior=x['full_fd_metrics' if mode==ARMS[1] else 'upper_fd_metrics']
            assert np.max(abs(np.column_stack([nom[k]-6*fdsd[k] for k in ('rm','wm')])-prior[:,:2]))<1e-10
        flat={}
        parity_max=0.0
        def add(key,val):flat.setdefault(key,[]).append(val)
        for si,seed in enumerate(SEEDS):
            for c in range(5):
                d=dict(zip(DEV_KEYS,x['geometry'][c].tolist()))
                w=x['widths'][c]
                a=CapturedAudit(m)
                M=sram_mc(a,d,float(w[2]),float(w[1]),float(w[0]),NMC,np.random.default_rng(seed))
                assert a.n==5 and len(a.cp)==5
                assert all(np.asarray(z).shape==(NMC,) and np.isfinite(z).all() for z in M.values())
                old=previous[mode][si][c];assert old['seed']==seed and old['cell']==c and old['valid']
                assert int(a.mask.sum())==old['support_box_exit_count']
                v=np.array([1e3*(M['rm'].mean()-6*M['rm'].std()),1e3*(M['wm'].mean()-6*M['wm'].std()),1e6*np.median(M['iread'])])
                oo=np.array(list(old['metrics'].values()))
                parity=float(np.max(abs(v-oo)));parity_max=max(parity_max,parity)
                assert parity<1e-9
                assert bool(np.all(v>=THRESHOLDS['strict']))==old['strict']
                assert bool(np.all(v>=THRESHOLDS['raw']))==old['raw']
                Z=np.stack(a.draws,axis=1);assert Z.shape==(NMC,5,5)
                Y={k:nom[k][c]+np.einsum('nij,ij->n',Z,g[k][c]) for k in K}
                for k in K:
                    D=dists(M[k]);F=dists(Y[k])
                    for stat in D:
                        add(f'{k}/MC/{stat}',D[stat]);add(f'{k}/linear_tape/{stat}',F[stat])
                    add(f'{k}/FD_pop_SD_mV',fdsd[k][c]*1e3)
                    e=M[k]-Y[k]
                    add(f'{k}/residual_mean_mV',1e3*e.mean())
                    add(f'{k}/residual_SD_mV',1e3*e.std())
                    add(f'{k}/paired_nonlinear_minus_linear_var_mV2',1e6*(M[k].var()-Y[k].var()))
                    add(f'{k}/paired_residual_variance_mV2',1e6*e.var())
                    add(f'{k}/paired_twice_cov_linear_residual_mV2',2e6*cov(Y[k],e))
                    add(f'{k}/MC_minus_FD_pop_var_mV2',1e6*(M[k].var()-fdsd[k][c]**2))
                    assert abs(M[k].var()-Y[k].var()-e.var()-2*cov(Y[k],e))<1e-14
                for k,comp in PAIR.items():
                    nvar=np.array([M['vm'].var(),M[comp].var(),-2*cov(M['vm'],M[comp])])
                    lvar=np.array([Y['vm'].var(),Y[comp].var(),-2*cov(Y['vm'],Y[comp])])
                    fvar=np.array([fdsd['vm'][c]**2,fdsd[comp][c]**2,0.])
                    assert abs(nvar.sum()-M[k].var())<1e-14 and abs(lvar.sum()-Y[k].var())<1e-14 and abs(fvar.sum()-fdsd[k][c]**2)<1e-14
                    for j,name in enumerate(('vm',comp,'minus_twice_cov')):
                        add(f'{k}/var_change_MC_minus_FD/{name}_mV2',1e6*(nvar[j]-fvar[j]))
                        add(f'{k}/var_change_MC_minus_linear_tape/{name}_mV2',1e6*(nvar[j]-lvar[j]))
                    add(f'{k}/MC_var_mV2',1e6*nvar.sum())
                    add(f'{k}/linear_tape_var_mV2',1e6*lvar.sum())
                    add(f'{k}/FD_population_var_mV2',1e6*fvar.sum())
                    add(f'{k}/component_dominance_{comp}_paired',int(nvar[1]-lvar[1]>max(nvar[0]-lvar[0],nvar[2]-lvar[2])))
                    add(f'{k}/paired_nonlinear_mean_from_vm_mV',1e3*(M['vm']-Y['vm']).mean())
                    add(f'{k}/paired_nonlinear_mean_from_minus_{comp}_mV',-1e3*(M[comp]-Y[comp]).mean())
                rd=root_diag(M,a.cp)
                for k in rd:
                    for stat,val in rd[k].items():add(f'{k}/root_check/{stat}',val)
            print(mode,seed,'replay-complete',flush=True)
        o=aggregate(flat)
        count={k:int(sum(v)) for k,v in flat.items() if k.endswith('_count') or 'component_dominance_' in k}
        results[mode]={'cells_times_seeds':20,'prior_seed_cell_parity_max_abs_mV_or_uA':parity_max,'summary':o,'counts':count}
    result={'scope':'Post-gate matched-tape mechanism (same frozen 5 cells, same 3 AVT modes and 4 seed tapes, model-only). No optimization, real yield or score. Finite-sample covariance can differ from zero though vm and vw or vm and v0 are independent under supplied variation law.','input_hashes':input_hashes,'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'same_tape_draws_replayed':len(ARMS)*len(SEEDS)*5*NMC,'results':results}
    (HERE/'public_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__': main()
