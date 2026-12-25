"""Exact nominal-box support feasible envelope; no circuit, MC or label calls."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_supported_pool'))
from pool import DEV_KEYS,BOUNDS,valid_geometry,setup_nn,nn_ratio,A0
from mbcfet_kit.compact import sram_area,contact_len
from mbcfet_kit.variation import L

IDX={k:DEV_KEYS.index(k) for k in DEV_KEYS}
DIM=('Lg','Tsh','Tis')
SIG=np.array([L[k+'_nm'] for k in DIM])
LO,HI=np.array([BOUNDS[k] for k in DIM]).T
MID=(LO+HI)/2

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(z):
    z=np.asarray(z,float)
    return None if not len(z) else {k:float(v) for k,v in [('min',z.min()),('mean',z.mean()),('max',z.max())]}
def inside(q,axis):
    j=DIM.index(axis)
    return norm.cdf((HI[j]-q)/SIG[j])-norm.cdf((LO[j]-q)/SIG[j])
def sf(g,w):
    return np.prod(np.column_stack([inside(g[:,IDX[k]],k) for k in DIM]),axis=1)**5, np.prod(norm.cdf((BOUNDS['W'][1]-w)/L['W_nm'])-norm.cdf((BOUNDS['W'][0]-w)/L['W_nm']),axis=1)
def exchange(g,w,h,center_tis=False):
    out=g.copy()
    ell=g[:,IDX['Lg']]; t=g[:,IDX['Tsh']]
    mx=w.max(1)
    out[:,IDX['Lg']]=ell-h
    out[:,IDX['Tsh']]=ell*(mx+t)/(ell-h)-mx
    if center_tis:out[:,IDX['Tis']]=MID[2]
    return out
def best_envelope(g,w):
    result=g.copy()
    for i in range(len(g)):
        ell,t=g[i,IDX['Lg']],g[i,IDX['Tsh']]
        mx=w[i].max()
        ellmin=max(LO[0],ell*(mx+t)/(mx+HI[1]))
        assert ellmin<=ell+1e-12
        def T(e):return max(MID[1],ell*(mx+t)/e-mx)
        def objective(e):
            return -float(inside(e,'Lg')*inside(T(e),'Tsh'))
        # Since each factor log-concave in location and the feasible
        # region e >= ell*(mx+t)/(mx+t'), t' within box is convex,
        # a bounded unimodal scalar profile is valid (max over t').
        opt=minimize_scalar(objective,bounds=(ellmin,ell),method='bounded', options={'xatol':1e-12})
        vals=[ellmin,ell,opt.x]
        q=min(vals,key=objective)
        grid=np.linspace(ellmin,ell,1001)
        assert objective(q)<=min(map(objective,grid))+1e-9
        result[i,IDX['Lg']]=q
        result[i,IDX['Tsh']]=T(q)
        result[i,IDX['Tis']]=MID[2]
    return result
def main():
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        dg,path=line.split(maxsplit=1);assert sha(HERE/path)==dg
    x=np.load(HERE.parent/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False)
    g=x['geometry'];w=x['widths'];a=x['area_savings']
    assert g.shape==(5,7) and w.shape==(5,5) and all(a.all() for a in valid_geometry(g))
    assert (w[:,[2,4]]==15).all()
    assert np.allclose(1-sram_area(w[:,2],w[:,1],w[:,0])/A0,a,rtol=0,atol=1e-12)
    arms={'unchanged':g.copy()}
    center=g.copy();center[:,IDX['Tis']]=MID[2]
    arms['Tis_midpoint']=center
    for h in (.25,.5):
        for c in (False,True):
            arms['Lg_minus_'+str(h)+'_Tsh_gate_area_equal'+('_Tis_midpoint' if c else '')]=exchange(g,w,h,c)
    arms['continuous_feasible_envelope_including_Tis_midpoint']=best_envelope(g,w)
    bs,bw=sf(g,w)
    old=json.loads((HERE.parent/'sram_support_diagnostic/aggregate.json').read_text())
    assert np.isclose(100*(1-(bs*bw).mean()),old['arms']['15']['analytic_pct_by_cell_stats']['any']['mean'])
    raw,params=setup_nn()
    out={}
    for mode,new in arms.items():
        b,p=valid_geometry(new)
        # float noise can land exactly upper bound from computed feasible envelope
        gate_area=new[:,[IDX['Lg']]]*(w+new[:,[IDX['Tsh']]])
        base_area=g[:,[IDX['Lg']]]*(w+g[:,[IDX['Tsh']]])
        geom_tol=(gate_area>=base_area-1e-10).all(1)
        legal=b&p&geom_tol
        nn=np.column_stack([nn_ratio(new[legal],w[legal,role],q,params) for q,role in [('n',0),('p',2)]]) if legal.any() else np.empty((0,2))
        if mode=='unchanged':
            assert legal.all() and np.array_equal((nn<=1+1e-12).all(1),x['both_nn_supported'])
        if legal.any():
            z,ww=sf(new[legal],w[legal])
            prev=bs[legal]
            area=gate_area[legal]
            ratio=np.sqrt(base_area[legal]/area)
            assert np.max(ratio)<=1+1e-12
            d=100*(prev-z)*(-1)
            out[mode]={'legal':int(legal.sum()),'geometry_bounds_pass':int(b.sum()),'contact_pass':int(p.sum()),
                 'allrole_Pelgrom_area_pass':int(geom_tol.sum()),'both_polarity_nn_supported':int((nn<=1+1e-12).all(1).sum()),
                 'geometry_exit_pct_paired_stats':stats(100*(1-z)),
                 'geometry_exit_original_matched_pct_stats':stats(100*(1-prev)),
                 'geometry_exit_reduction_pp_stats':stats(d),
                 'all_exit_pct_paired_stats':stats(100*(1-z*ww)),
                 'all_exit_original_matched_pct_stats':stats(100*(1-prev*bw[legal])),
                 'all_exit_reduction_pp_stats':stats(d*ww),
                 'any_role_Pelgrom_sigma_ratio_max':float(ratio.max()),
                 'mean_sigma_ratio':float(np.mean(ratio)),
                 'all_five_geometry_support_improved':bool(legal.all() and np.all(d>0))}
        else:
            out[mode]={'legal':0,'geometry_bounds_pass':int(b.sum()),'contact_pass':int(p.sum()),
                 'allrole_Pelgrom_area_pass':int(geom_tol.sum())}
        print(mode,out[mode],flush=True)
    pub=dict(scope='Fixed five previous model-only candidates, exact independent Gaussian nominal box probabilities; no new device/circuit data, no optimizer of performance; geometry envelope is conditional feasibility not actual achievable margin. Widths unchanged, area fixed, all role nominal Pelgrom denominators nondecreasing.',
             lock_sha256=sha(HERE/'LOCK.md'),source_sha256=sha(__file__),
             exact_width_exit_floor_pct_stats=stats(100*(1-bw)),
             arms=out)
    (HERE/'aggregate.json').write_text(json.dumps(pub,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
