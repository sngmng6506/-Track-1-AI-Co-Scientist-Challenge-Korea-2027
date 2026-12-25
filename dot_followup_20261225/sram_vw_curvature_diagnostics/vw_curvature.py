"""Matched-tape diagnostic decompositions under the unchanged full-residual model."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,copy
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sram_mc_component_diagnostics'),str(HERE.parent/'sram_nonlinear_mc'),str(HERE.parent/'delivery')]
from component_diagnostics import CapturedAudit,fd,cov,summary
from nonlinear_mc import locked_inputs,fit_model,SEEDS,NMC,ARMS,DEV_KEYS,THRESHOLDS,sha
from mbcfet_kit.variation import sram_mc
from mbcfet_kit.compact import _bisect,ids,VDD,PHIT
POL=('n','n','p','n','p')
PAIR=(0,2)
MODE=ARMS[1]

class RawCapture(CapturedAudit):
    def __init__(self,m):
        super().__init__(m)
        self.raw=[]
    def __call__(self,d,typ,var):
        self.raw.append({k:np.asarray(v).copy() for k,v in var.items()})
        return super().__call__(d,typ,var)

def vw(pg,pu):
    sh=np.broadcast(pg['K'],pu['K']).shape
    f=lambda v:ids(pg,VDD,v)-ids(pu,VDD,VDD-v)
    out=_bisect(f,0.,VDD*np.ones(sh))
    tol=VDD*2**-22
    assert np.all(f(0.)<=0) and np.all(f(VDD)>=0)
    assert np.all(out>tol) and np.all(out<VDD-tol)
    assert np.all(f(out-tol)<=0) and np.all(f(out+tol)>=0)
    return out

def decompose(flat,tag,full,y0,l1,l2,y1,y2,names):
    # l1/l2 are *increments* around nominal (not complete root predictions)
    lin=y0+l1+l2
    e=full-lin
    e1=y1-y0-l1
    e2=y2-y0-l2
    ei=full-y1-y2+y0
    assert np.allclose(e,e1+e2+ei,rtol=0,atol=1e-14)
    dvar=full.var()-lin.var()
    deltas=[cov(v,full+lin) for v in (e1,e2,ei)]
    assert abs(dvar-sum(deltas))<1e-14
    def add(k,v):flat.setdefault(tag+'/'+k,[]).append(float(v))
    add('total_matched_extra_var_mV2',1e6*dvar);add('total_residual_mean_mV',1e3*e.mean())
    add('full_SD_mV',1e3*full.std());add('matched_linear_SD_mV',1e3*lin.std())
    for nam,v,val in zip((*names,'interaction'),(e1,e2,ei),deltas):
        add(nam+'/signed_extra_var_mV2',1e6*val)
        add(nam+'/signed_mean_mV',1e3*v.mean())
        add(nam+'/residual_SD_mV',1e3*v.std())
        add(nam+'/largest_signed_term',int(val==max(deltas)))
    for nam,y,l in zip(names,(y1,y2),(l1,l2)):
        add(nam+'/standalone_extra_var_mV2',1e6*(y.var()-l.var()))
        add(nam+'/standalone_SD_mV',1e3*y.std())

def oper(cp,vext):
    i=ids(cp,VDD,vext)
    vg=VDD-i*cp['Rs'];vds=vext-2*i*cp['Rs']
    vt=cp['Vt0']-cp['dibl']*vds;nphi=cp['n']*PHIT
    u=(vg-vt)/nphi
    vgt=nphi*np.logaddexp(0.,u);vdsat=.06+.25*vgt
    return {'r':np.maximum(vds,0.)/vdsat,'u':u,'vds_internal':vds}

def main():
    x,A,chk=locked_inputs()
    m=fit_model('kit_area');m=copy.copy(m);m.avt_mode=MODE;m.avt=A[MODE].copy()
    nom,g=fd(m,x)
    prior=x['full_fd_metrics']
    sd={k:np.linalg.norm(g[k].reshape(5,25),axis=1) for k in ('rm','wm')}
    assert np.max(abs(np.column_stack([nom[k]-6*sd[k] for k in ('rm','wm')])-prior[:,:2]))<1e-10
    old_path=HERE.parent/'sram_nonlinear_mc'/'PRIVATE_seed_cell_metrics.json'
    old=json.loads(old_path.read_text())[MODE]
    # Exact prior aggregate as independent reference.
    comp_path=HERE.parent/'sram_mc_component_diagnostics'/'public_summary.json'
    oldcomp=json.loads(comp_path.read_text())['results'][MODE]['summary']
    flat={};parity=0.;counts={}
    crossed_sse={'any_r':0.,'not_any_r':0.}
    for si,seed in enumerate(SEEDS):
        for c in range(5):
            d=dict(zip(DEV_KEYS,x['geometry'][c].tolist()))
            W=x['widths'][c]
            a=RawCapture(m);M=sram_mc(a,d,float(W[2]),float(W[1]),float(W[0]),NMC,np.random.default_rng(seed))
            assert a.n==5 and len(a.cp)==len(a.raw)==5
            assert all(np.asarray(v).shape==(NMC,) and np.isfinite(v).all() for v in M.values())
            prev=old[si][c]; assert prev['seed']==seed and prev['cell']==c and prev['valid']
            v=np.array([1e3*(M['rm'].mean()-6*M['rm'].std()),1e3*(M['wm'].mean()-6*M['wm'].std()),1e6*np.median(M['iread'])])
            delta=float(np.max(abs(v-np.array(list(prev['metrics'].values())))))
            parity=max(parity,delta);assert delta==0. and a.mask.sum()==prev['support_box_exit_count']
            Z=np.stack(a.draws,axis=1)
            assert Z.shape==(NMC,5,5)
            ds=[dict(d,W=float(W[r])) for r in PAIR]
            cps0=[m(ds[j],POL[r]) for j,r in enumerate(PAIR)]
            cpfull=[a.cp[r] for r in PAIR]
            cpgeom=[m(ds[j],POL[r],{k:v for k,v in a.raw[r].items() if k!='zvt'}) for j,r in enumerate(PAIR)]
            cpzvt=[m(ds[j],POL[r],{'zvt':a.raw[r]['zvt']}) for j,r in enumerate(PAIR)]
            y0=vw(*cps0);yf=vw(*cpfull);yg=vw(*cpgeom);yz=vw(*cpzvt)
            assert np.array_equal(yf,M['vw']) and abs(float(y0-nom['vw'][c]))<1e-13
            pgonly=vw(cpfull[0],cps0[1]);puonly=vw(cps0[0],cpfull[1])
            gg=g['vw'][c]
            lgeom=np.einsum('nij,ij->n',Z[:,:,:4],gg[:,:4]);lzvt=np.einsum('ni,i->n',Z[:,:,4],gg[:,4])
            lpg=np.einsum('ni,i->n',Z[:,0,:],gg[0]);lpu=np.einsum('ni,i->n',Z[:,2,:],gg[2])
            assert np.allclose(lgeom+lzvt,lpg+lpu,atol=1e-14,rtol=0)
            decompose(flat,'variation_group',yf,y0,lgeom,lzvt,yg,yz,('geometry','zvt'))
            decompose(flat,'role_group',yf,y0,lpg,lpu,pgonly,puonly,('PG','PU'))
            def add(k,v):flat.setdefault(k,[]).append(float(v))
            def inc(k,v):counts[k]=counts.get(k,0)+int(v)
            e=yf-y0-lgeom-lzvt
            anyr=np.zeros(NMC,bool)
            for j,role in enumerate(('PG','PU')):
                v0=float(y0) if j==0 else VDD-float(y0)
                vf=yf if j==0 else VDD-yf
                p0=oper(cps0[j],v0);pf=oper(cpfull[j],vf)
                for axis,th in (('r',1.),('u',0.),('vds_internal',0.)):
                    a0=np.asarray(p0[axis]);aF=np.asarray(pf[axis])
                    cross=(a0>=th)!=(aF>=th)
                    inc('oper/'+role+'/'+axis+'/crossings',cross.sum())
                    if axis=='r':
                        anyr|=cross
                        add('oper/'+role+'/nominal_r',a0)
                        add('oper/'+role+'/full_r_mean',aF.mean())
                    if axis=='u':
                        add('oper/'+role+'/nominal_normalized_overdrive',a0)
                        add('oper/'+role+'/full_normalized_overdrive_mean',aF.mean())
            inc('oper/any_r_crossings',anyr.sum())
            crossed_sse['any_r']+=float(np.sum(e[anyr]**2))
            crossed_sse['not_any_r']+=float(np.sum(e[~anyr]**2))
        print('seed',seed,'all five matched',flush=True)
    summaries={k:summary(v) for k,v in flat.items()}
    ref=oldcomp['vw/paired_nonlinear_minus_linear_var_mV2']['mean']
    assert abs(summaries['variation_group/total_matched_extra_var_mV2']['mean']-ref)<1e-10
    assert abs(summaries['role_group/total_matched_extra_var_mV2']['mean']-ref)<1e-10
    N=len(SEEDS)*5*NMC;cross=counts['oper/any_r_crossings']
    cross_diag={'r_crossed_any_role_pct':100*cross/N,'r_crossed_any_role_share_of_residual_square_pct':100*crossed_sse['any_r']/sum(crossed_sse.values()),'r_crossed_any_role_conditional_RMSE_mV':1e3*np.sqrt(crossed_sse['any_r']/cross) if cross else None,'r_not_crossed_conditional_RMSE_mV':1e3*np.sqrt(crossed_sse['not_any_r']/(N-cross)) if cross<N else None}
    count_summary={k:int(sum(v)) for k,v in flat.items() if k.endswith('largest_signed_term')}
    report={'scope':'full-residual AVT model-only same-tape bounded ablations; no actual-law substitution, geometry changes, new seeds or safety claim; shares signed descriptive attribution','matched_draws':N,'cell_tape_pairs':20,'prior_nominal_FD_and_MC_parity_max_abs_mV_or_uA':parity,'prior_component_var_delta_parity_abs_mV2':abs(summaries['variation_group/total_matched_extra_var_mV2']['mean']-ref),'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'input_hashes':chk,'previous_metrics_sha256':sha(old_path),'previous_component_summary_sha256':sha(comp_path),'summary':summaries,'largest_signed_term_counts':count_summary,'operating_regime_cross_counts':counts,'cross_diagnostic':cross_diag}
    (HERE/'public_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    # Public compact keeps only means and counts.
    report['summary']={k:v['mean'] for k,v in summaries.items() if not k.endswith('largest_signed_term')}
    (HERE/'public_compact.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':main()
