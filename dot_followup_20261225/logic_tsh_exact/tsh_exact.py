"""Single fixed Tsh thinning at each model's own original nominal leak."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'logic_supported_search'),str(HERE.parent/'logic_isoleak_direction')]
from search import O,H,c,KEYS,CLASSES,lock_ns,sha
from isoleak import legal,BOUNDS,VLO,VHI,harmonic
NAMES=('leak','CL','Cside','delay','low_n','low_p','high_n','high_p','Ieff_n','Ieff_p','low_comb','high_comb','Ieff_comb','n_SS','p_SS','n_dibl','p_dibl','n_K','p_K','n_Rs','p_Rs')
I={k:i for i,k in enumerate(NAMES)}
GRID=np.linspace(VLO,VHI,17)
BISECTIONS=28
TOL=1e-7

def summary(v):
    v=np.asarray(v,float)
    if not len(v):return None
    assert np.isfinite(v).all()
    return {'min':float(v.min()),'mean':float(v.mean()),'median':float(np.median(v)),'max':float(v.max())}
def calc(ns,X,V,onlyleak=False):
    assert legal(X,V).all()
    n=ns['model'](ns['shape_dict'](X,V,'Wn',expand=False),'n')
    p=ns['model'](ns['shape_dict'](X,V,'Wp',expand=False),'p')
    if onlyleak:
        a=.5*(c.ids(n,0,c.VDD)+c.ids(p,0,c.VDD))
        assert np.isfinite(a).all() and (a>0).all()
        return a
    low_n,low_p=[c.ids(cp,c.VDD/2,c.VDD) for cp in (n,p)]
    high_n,high_p=[c.ids(cp,c.VDD,c.VDD/2) for cp in (n,p)]
    ine,ipe=.5*(low_n+high_n),.5*(low_p+high_p)
    k=c.logic_metrics(n,p)
    ih=harmonic(ine,ipe)
    assert np.allclose(k['tpd'],.5*c.VDD*k['cl']/ih,rtol=2e-15,atol=1e-26)
    a=np.column_stack([k['leak'],k['cl'],n['Cside']+p['Cside'],k['tpd'],
                       low_n,low_p,high_n,high_p,ine,ipe,harmonic(low_n,low_p),harmonic(high_n,high_p),ih,
                       n['SS'],p['SS'],n['dibl'],p['dibl'],n['K'],p['K'],n['Rs'],p['Rs']])
    assert a.shape==(len(X),len(NAMES)) and np.isfinite(a).all() and (a>0).all()
    return a
def masked_calc(ns,X,V,onlyleak=False):
    shape=(len(X),) if onlyleak else (len(X),len(NAMES))
    out=np.full(shape,np.nan)
    m=legal(X,V)
    if m.any():
        try:out[m]=calc(ns,X[m],V[m],onlyleak)
        except (AssertionError,FloatingPointError,ValueError):
            for i in np.flatnonzero(m):
                try:out[i]=calc(ns,X[i:i+1],V[i:i+1],onlyleak)[0]
                except (AssertionError,FloatingPointError,ValueError):pass
    return out

def masked_delay(ns,X,V,mask):
    out=np.full(len(X),np.nan)
    if mask.any():
        try:out[mask]=ns['delay'](X[mask],V[mask])
        except (AssertionError,FloatingPointError,ValueError):
            for i in np.flatnonzero(mask):
                try:out[i]=ns['delay'](X[i:i+1],V[i:i+1])[0]
                except (AssertionError,FloatingPointError,ValueError):pass
    return out
def solve(ns,X,V,Z):
    base=calc(ns,X,V)
    d0=ns['delay'](X,V)
    gl=legal(Z,V)
    F=np.column_stack([masked_calc(ns,Z,np.full(len(Z),v),True) for v in GRID])
    Y=np.log(F/base[:,I['leak'],None])
    valid=np.isfinite(Y);starts=np.argmax(valid,axis=1)
    valid_count=valid.sum(axis=1)
    good=np.zeros(len(X),bool);lo=np.full(len(X),np.nan);hi=lo.copy()
    stat={}
    for i in range(len(X)):
        if not gl[i]:why='geometry_illegal'
        elif valid_count[i]<2 or not valid[i,starts[i]:].all():why='invalid_grid_or_hole'
        else:
            vals=Y[i,starts[i]:]
            if not (np.diff(vals)<0).all():why='not_monotone_grid'
            else:
                ex=np.flatnonzero(vals==0.)
                x=np.flatnonzero((vals[:-1]>0)&(vals[1:]<0))
                if len(ex)==1 and not len(x):lo[i]=hi[i]=GRID[starts[i]+ex[0]];good[i]=True;why='bracket'
                elif len(x)==1 and not len(ex):lo[i]=GRID[starts[i]+x[0]];hi[i]=GRID[starts[i]+x[0]+1];good[i]=True;why='bracket'
                else:why='no_legal_unique_bracket'
        stat[why]=stat.get(why,0)+1
    initial=good.copy()
    for _ in range(BISECTIONS):
        active=good&(lo<hi)
        if not active.any():break
        mid=(lo+hi)*.5
        a=masked_calc(ns,Z[active],mid[active],True)
        ids=np.flatnonzero(active);valid_mid=np.isfinite(a)
        good[ids[~valid_mid]]=False
        jj=ids[valid_mid];v=a[valid_mid]
        # Keep exact monotone sign bracket, never clamp.
        left=v>base[jj,I['leak']]
        lo[jj[left]]=mid[jj[left]];hi[jj[~left]]=mid[jj[~left]]
    rt=(lo+hi)*.5;rt[~good]=np.nan
    A=masked_calc(ns,Z,rt)
    finite=np.isfinite(A).all(1)
    drift=np.abs(np.log(A[:,I['leak']]/base[:,I['leak']]))
    done=good&finite&(drift<=TOL)
    dd=masked_delay(ns,Z,rt,done)
    valid=done&np.isfinite(dd)
    stat['midpoint_invalid_after_bracket']=int((initial&~good).sum())
    stat['root_output_invalid_or_residual_fail']=int((good&~done).sum())
    stat['delay_proxy_invalid']=int((done&~valid).sum())
    stat['root_and_delay_valid']=int(valid.sum())
    stat['legal_geometry_with_partial_valid_grid_prefix_count']=int((gl&(valid_count<len(GRID))&(valid_count>0)).sum())
    # Name clarified: these have an invalid prefix, may have valid suffix.
    return {'root_status_counts':stat,'root':rt,'valid':valid,'base':base,'changed':A,'d0':d0,'d1':dd,'drift':drift}
def main():
    for line in (HERE/'INPUTS.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(HERE/p)==h
    f=np.load(HERE.parent/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False)
    X=f['x'];V=f['Vth0'];assert list(f['keys'])==KEYS and len(X)==len(V)==16 and legal(X,V).all()
    Z=X.copy();Z[:,KEYS.index('Tsh')]-=.5
    assert np.array_equal(X[:,[i for i,k in enumerate(KEYS) if k!='Tsh']],Z[:,[i for i,k in enumerate(KEYS) if k!='Tsh']])
    p=json.loads((HERE.parent/'logic_supported_search'/'aggregate.json').read_text())
    models={'offset_RBF':O.fit_model('kit_area'),'B_RBF':H.fit_model('kit_area')}
    ns={k:lock_ns(v) for k,v in models.items()}
    S=ns['offset_RBF']['support'](X);SS=ns['offset_RBF']['support'](Z)
    for k,(sl,_) in CLASSES.items():assert int((S<=sl).sum())==p['classes'][k]['independent_eligible_support']
    assert p['status']=='COMPLETE' and all(v['stress_both_seed_pass']==16 for v in p['verification'].values())
    res={}
    for k,v in ns.items():
        z=solve(v,X,V,Z);res[k]=z
        print(k,z['root_status_counts'],flush=True)
    a,b=res.values();old=np.maximum(a['d0'],b['d0'])
    for cl,(sl,dl) in CLASSES.items():assert abs(old[S<=sl].min()-p['classes'][cl]['best_stress_stable_worst_model_delay_ps'])<1e-12
    joint=a['valid']&b['valid']
    # Cross transfer at the offset predetermined exact root, without any retuning.
    br=np.full_like(V,np.nan);br[joint]=a['root'][joint]
    bcommon=masked_calc(ns['B_RBF'],Z,br)
    bcomd=masked_delay(ns['B_RBF'],Z,br,joint&np.isfinite(bcommon).all(1))
    transfer=joint&np.isfinite(bcommon).all(1)&np.isfinite(bcomd)
    r={'scope':'one prelocked Tsh−0.5nm, exact own-model shared-threshold nominal leak restore, no new risk, actual score or selection','legal_thinning_count':int(legal(Z,V).sum()),'original_candidates':16,'both_model_roots_and_delay_valid':int(joint.sum()),'cross_transfer_valid':int(transfer.sum()),'root_status':{k:v['root_status_counts'] for k,v in res.items()},'old_delay_fingerprint_pass':True,'classes':{},'input_manifest_sha256':sha(HERE/'INPUTS.sha256'),'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md')}
    for cl,(sl,dl) in CLASSES.items():
        mask=joint&(S<=sl);good=mask&(SS<=sl)
        out={'original_class_count':int((S<=sl).sum()),'roots_joint_valid_prior_class_count':int(mask.sum()),'new_class_support_joint_valid_count':int(good.sum()),
             'root_disagreement_abs_mV':summary(abs(a['root'][good]-b['root'][good])*1e3),
             'models':{}}
        for k,v in res.items():
            out['models'][k]={'leak_match_max_abs_log_error':summary(v['drift'][good]),'compensating_Vth_change_mV':summary(1e3*(v['root'][good]-V[good])),
                             'relative_change_pct':{n:summary(100*(v['changed'][good,j]/v['base'][good,j]-1)) for j,n in enumerate(NAMES)},
                             '13node_delay_proxy_change_pct':summary(100*(v['d1'][good]/v['d0'][good]-1)),
                             '13node_new_delay_proxy_ps':summary(v['d1'][good])}
        g1=np.minimum(a['changed'][:,I['Ieff_comb']]/a['base'][:,I['Ieff_comb']]-1,b['changed'][:,I['Ieff_comb']]/b['base'][:,I['Ieff_comb']]-1)
        g2=np.maximum(a['changed'][:,I['CL']]/a['base'][:,I['CL']]-1,b['changed'][:,I['CL']]/b['base'][:,I['CL']]-1)
        g3=np.maximum(a['d1'],b['d1']);g4=np.maximum(a['d1']/a['d0']-1,b['d1']/b['d0']-1)
        trans=good&transfer
        out.update(both_Ieff_comb_gain_pct=summary(100*g1[good]),worst_CL_change_pct=summary(100*g2[good]),worst_model_new_delay_proxy_ps=summary(g3[good]),worst_model_p99_proxy_change_pct=summary(100*g4[good]),
                 both_Ieff_ge10pct_CL_nonincrease=int((good&(g1>=.1)&(g2<=0)).sum()),both_speed_guard_pass_at_matched_nominal_leak=int((good&(g3<=dl)).sum()),
                 fixed_offset_root_transfer={'count':int(trans.sum()),'B_RBF_at_offset_root_leak_log_ratio_abs':summary(abs(np.log(bcommon[trans,I['leak']]/b['base'][trans,I['leak']]))),'both_speed_guard_pass':int((trans&(np.maximum(a['d1'],bcomd)<=dl)).sum())})
        r['classes'][cl]=out
    r['status']='NEW_HYPOTHESIS_GATE' if any(v['both_Ieff_ge10pct_CL_nonincrease'] or v['both_speed_guard_pass_at_matched_nominal_leak'] for v in r['classes'].values()) else 'STOP'
    (HERE/'public_summary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    for v in r['classes'].values():
        for w in v['models'].values():
            w['relative_change_pct']={k:{'mean':b['mean'],'min':b['min'],'max':b['max']} if b else None for k,b in w['relative_change_pct'].items()}
    (HERE/'public_compact.json').write_text(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    print(r['status'],flush=True)
if __name__=='__main__':main()
