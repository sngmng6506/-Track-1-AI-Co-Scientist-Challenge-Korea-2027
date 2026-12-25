"""Same-tape aggregate nominal-box diagnostic, no circuit/label evaluation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_supported_pool'))
from pool import BOUNDS,DEV_KEYS,A0,valid_geometry,setup_nn,nn_ratio
from mbcfet_kit.compact import sram_area,process_ok,contact_len,SPEC
from mbcfet_kit.variation import local_var,L,MC_MAX
SEEDS=(271260,271261,271262,271263)
NMC=2000
ROLES=('pg','pd','pu','pd2','pu2')
POL=('n','n','p','n','p')
AXES=('Lg','Tsh','W','Tis')
S=np.array([L[k+'_nm'] for k in AXES])
NROLES=[0,1,3]
PROLES=[2,4]
GEOAX=[0,1,3]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def stats(z):
    z=np.asarray(z,float)
    if not len(z):return None
    assert np.isfinite(z).all()
    return {k:float(v) for k,v in [('min',z.min()),('mean',z.mean()),('max',z.max())]}

def pct(x):
    return float(100*np.mean(x))

def rate(name, x):
    return {name:float(100*np.mean(x))}

def aggregate_event(exit):
    # [cells, seed tapes, draws, roles, axes]
    geo=exit[...,GEOAX].any(axis=(-2,-1))
    w=exit[...,2].any(axis=-1)
    wp=exit[...,PROLES,2].any(axis=-1)
    wn=exit[...,NROLES,2].any(axis=-1)
    # NumPy advanced indexing kept role axis last on this input (verify).
    assert geo.shape==w.shape==wp.shape==wn.shape
    assert np.array_equal(w,wp|wn)
    return dict(any=geo|w,geo=geo,width=w,PU_width=wp,n_width=wn,
                only_geo=geo&~w,only_width=w&~geo,both_geo_width=geo&w,
                only_PU_width=wp&~wn,only_n_width=wn&~wp)

def analytic(m, lo, hi):
    # [cells,roles,axes]; independent Gaussian components
    low=norm.cdf((lo-m)/S)
    high=norm.sf((hi-m)/S)
    pin=1-low-high
    assert ((pin>=0)&(pin<=1)).all()
    geo=1-np.prod(pin[...,GEOAX],axis=(-2,-1))
    w=1-np.prod(pin[...,2],axis=-1)
    wp=1-np.prod(pin[...,PROLES,2],axis=-1)
    wn=1-np.prod(pin[...,NROLES,2],axis=-1)
    return dict(any=geo+w-geo*w,geo=geo,width=w,PU_width=wp,n_width=wn,
                only_geo=geo*(1-w),only_width=w*(1-geo),both_geo_width=geo*w,
                only_PU_width=wp*(1-wn),only_n_width=wn*(1-wp))

def main():
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        digest,path=line.split(maxsplit=1)
        assert sha(HERE/path)==digest
    assert NMC==MC_MAX
    x=np.load(HERE.parent/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False)
    geometry=x['geometry']; widths=x['widths']; area=x['area_savings']
    assert geometry.shape==(5,7) and widths.shape==(5,5)
    assert tuple(x['geometry_keys'])==tuple(DEV_KEYS)
    assert tuple(x['roles'])==ROLES and tuple(x['polarity'])==POL
    assert all(a.all() for a in valid_geometry(geometry)) and x['full_fd_strict'].all()
    assert x['both_nn_supported'].all() and np.all(widths[:,PROLES]==15)
    assert np.all(widths[:,NROLES]==widths[:,[0]])
    assert np.allclose(1-sram_area(widths[:,2],widths[:,1],widths[:,0])/A0,area,rtol=0,atol=1e-12)
    old=json.loads((HERE.parent/'sram_nonlinear_mc/PRIVATE_seed_cell_metrics.json').read_text())
    # Keep exact kit draw sequence for each seed (includes zvt).
    offs=[]
    for seed in SEEDS:
        r=np.random.default_rng(seed)
        draws=[local_var(r,(NMC,)) for role in ROLES]
        assert all(d['zvt'].shape==(NMC,) for d in draws)
        offs.append(np.stack([np.column_stack([d['d'+a] for a in AXES]) for d in draws],axis=1))
    offsets=np.stack(offs) # seed,draw,role,axis
    assert offsets.shape==(4,2000,5,4) and np.isfinite(offsets).all()
    lo,hi=np.array([BOUNDS[k] for k in AXES]).T
    out={}; baseline_events=None
    raw,params=setup_nn()
    for delta in (0,1,2):
        w=widths.copy();w[:,NROLES]-=delta;w[:,PROLES]+=delta
        legal=((w>=lo[2])&(w<=hi[2])).all(axis=1)
        assert np.allclose(1-sram_area(w[:,2],w[:,1],w[:,0])/A0,area,rtol=0,atol=1e-12)
        # No rejection of perturbed samples. Invalid nominal variants not replaced.
        n=int(legal.sum())
        if not n:
            out[str(15+delta)]={'nominal_legal':0};continue
        g=geometry[legal]
        m=np.stack([np.column_stack([g[:,DEV_KEYS.index(k)] if k!='W' else w[legal,role] for k in AXES]) for role in range(5)],axis=1)
        assert m.shape==(n,5,4)
        shifted=m[:,None,None,:,:]+offsets[None,:,:,:,:]
        below=shifted<lo
        above=shifted>hi
        exit=below|above
        event=aggregate_event(exit)
        analytic_event=analytic(m,lo,hi)
        assert event['any'].shape==(n,len(SEEDS),NMC)
        if delta==0:
            assert legal.all()
            for mode,rows in old.items():
                assert len(rows)==len(SEEDS)
                for j,seed in enumerate(SEEDS):
                    assert len(rows[j])==n
                    for i,r in enumerate(rows[j]):
                        assert r['seed']==seed and r['cell']==i and r['valid']
                        assert r['support_box_exit_count']==int(event['any'][i,j].sum())
            baseline_events=event
            print('baseline same-tape box counts reproduced in all 3 AVT modes',flush=True)
        base=baseline_events['any'][legal]
        cur=event['any']
        assert np.array_equal(baseline_events['geo'][legal],event['geo'])
        by_axis={k:pct(exit[...,j].any(axis=-1)) for j,k in enumerate(AXES)}
        by_role_axis={role:{a:{'below':pct(below[...,i,j]),'above':pct(above[...,i,j]),'any':pct(exit[...,i,j])}
                           for j,a in enumerate(AXES)} for i,role in enumerate(ROLES)}
        empirical={k:pct(v) for k,v in event.items()}
        # Distinct process-rule diagnostic, not added to box mask
        t=g[:,DEV_KEYS.index('Tsp')][:,None,None,None]
        Lg=shifted[...,0]
        proc=~process_ok({'Lg':Lg,'Tsp':t})
        assert proc.shape==(n,4,2000,5)
        pproc=norm.sf((contact_len(g[:,DEV_KEYS.index('Lg')],g[:,DEV_KEYS.index('Tsp')])-SPEC['process_rules']['min_contact_length_nm'])/S[0])
        pproc=1-(1-pproc)**5
        # fixed nominal training distance, no label or circuit output
        nn=np.column_stack([nn_ratio(g,w[legal,0],'n',params),nn_ratio(g,w[legal,2],'p',params)])
        out[str(15+delta)]=dict(nominal_legal=n,nominal_illegal=5-n,
             nominal_nn_both_supported=int((nn<=1+1e-12).all(1).sum()),
             area_preserved=True,cell_seed_draw_memberships=int(cur.size),
             pooled_empirical_pct=empirical,any_box_seed_cell_pct_stats=stats(100*cur.mean(-1).ravel()),
             baseline_repaired_pct=pct(base&~cur),baseline_new_exit_pct=pct(~base&cur),
             given_geo_inside_width_escape_pct=pct(event['width'][~event['geo']]),
             any_role_axis_pct=by_axis,role_axis_pct=by_role_axis,
             per_role_any_axis_pct={role:pct(exit[...,i,:].any(-1)) for i,role in enumerate(ROLES)},
             analytic_pct_by_cell_stats={k:stats(100*v) for k,v in analytic_event.items()},
             contact_process_rule_any_role_pct=pct(proc.any(-1)),
             contact_process_analytic_pct_by_cell_stats=stats(100*pproc))
        print('Wpu',15+delta,'legal',n,'empirical',empirical,'repaired',out[str(15+delta)]['baseline_repaired_pct'],'new',out[str(15+delta)]['baseline_new_exit_pct'],flush=True)
    pub={'scope':'Fixed five prior nonlinear MC cells, same four independent-seeded tapes (reused across cells/widths/modes). No new circuit/CP calls. Nominal box exit, no physical failure or safety claim. AVT independent of geometry draws.',
         'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'baseline_box_counts_reproduced':True,
         'nmc':NMC,'seeds':SEEDS,'arms':out}
    (HERE/'aggregate.json').write_text(json.dumps(pub,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
