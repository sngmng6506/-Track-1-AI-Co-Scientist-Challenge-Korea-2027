"""Locked Task5 surrogate first-order local variance attribution (not true SRAM safety)."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,copy,hashlib,json,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/p) for p in ('delivery','practical','task1_vt_offset')]
from sram_locked_reconstruction import make_cells,ROLES,POL,AXES,SIGMA,STEP,TARGETS
from offset_circuit_model import fit_model
from circuit_model import R19_REPORTED
from mbcfet_kit.compact import sram_metrics

METRICS=('rm','wm')
M=.008; I=31.e-6
SCALES=(0.,.5,.6,.7,.8,.9,1.)
def summary(a):
    a=np.asarray(a)
    assert len(a) and np.isfinite(a).all()
    return {k:float(v) for k,v in zip(('min','q05','median','q95','max','mean'),[*np.quantile(a,[0,.05,.5,.95,1]),np.mean(a)])}

def calc(model,ds,base,axis_subset):
    n=len(ds[0]['W'])
    G={m:np.empty((n,len(ROLES),len(axis_subset))) for m in METRICS}
    for r,role in enumerate(ROLES):
        for j,k in enumerate(axis_subset):
            axis=AXES[k];s=SIGMA[k]
            vals=[]
            for sign in (-1,1):
                pert=base.copy()
                pert[r]=model(ds[r],POL[r],{axis:sign*STEP*s})
                vals.append(sram_metrics(*pert))
            for m in METRICS:
                G[m][:,r,j]=(vals[1][m]-vals[0][m])/(2*STEP)
    assert all(np.isfinite(g).all() for g in G.values())
    return G

def group_attribution(v,names):
    # v shape N x G, nonnegative squared gradient contributions.
    tv=v.sum(axis=1);assert (tv>0).all()
    share=v/tv[:,None]
    top=np.argmax(v,axis=1)
    return {k:{'mean_per_cell_share_pct':float(100*share[:,i].mean()),
               'pooled_variance_share_pct':float(100*v[:,i].sum()/tv.sum()),
               'share_pct_distribution':summary(100*share[:,i]),
               'dominant_count':int((top==i).sum())} for i,k in enumerate(names)}

def attribution(g):
    v=g*g
    assert v.shape==(480,5,5)
    return {
        'axis':group_attribution(v.sum(axis=1),AXES),
        'role':group_attribution(v.sum(axis=2),ROLES),
        'role_axis':group_attribution(v.reshape(480,25),[r+'/'+a for r in ROLES for a in AXES]),
        'polarity':group_attribution(np.stack([v[:,[i for i,p in enumerate(POL) if p==k],:].sum(axis=(1,2)) for k in ('n','p')],axis=1),('n','p')),
        'by_area':{str(float(a)):{'mean_zvt_share_pct':float(100*(v.sum(axis=1)[:,4]/v.sum(axis=(1,2))).reshape(32,3,5)[:,i,:].mean()),
                                  'mean_geometry_share_pct':float(100*(v.sum(axis=1)[:,:4].sum(axis=1)/v.sum(axis=(1,2))).reshape(32,3,5)[:,i,:].mean())} for i,a in enumerate(TARGETS)}}

def outcomes(mu,sd,iread,red,threshold=M,iread_min=I):
    m6={k:mu[k]-6*sd[k] for k in METRICS}
    f=(m6['rm']>=threshold)&(m6['wm']>=threshold)&(iread>=iread_min)&(red>=.025-1e-12)
    return {'strict_or_diagnostic_joint_pass':int(f.sum()),
            'rm_ge_threshold':int((m6['rm']>=threshold).sum()),'wm_ge_threshold':int((m6['wm']>=threshold).sum()),
            'joint_pass_by_area':f.reshape(32,3,5).sum(axis=(0,2)).tolist(),
            'rm_margin_mV':summary(1e3*m6['rm']),'wm_margin_mV':summary(1e3*m6['wm']),
            'max_rm6_by_area_mV':(m6['rm'].reshape(32,3,5).max(axis=(0,2))*1e3).tolist(),
            'max_wm6_by_area_mV':(m6['wm'].reshape(32,3,5).max(axis=(0,2))*1e3).tolist()}

def bottleneck(mu,sd,iread,red,margin,current):
    out={}
    act={m:mu[m]-6*sd[m] for m in METRICS}
    for m in METRICS:
        nominal=mu[m]>=margin; six=act[m]>=margin
        out[m]={'nominal_fail':int((~nominal).sum()),'nominal_pass_lost_to_penalty':int((nominal&~six).sum()),
                'sixsigma_pass':int(six.sum()),'nominal_mean_mV':summary(1e3*mu[m]),'fd_sd_mV':summary(1e3*sd[m]),'sixsigma_penalty_mV':summary(6e3*sd[m])}
    nf=(mu['rm']>=margin)&(mu['wm']>=margin)&(iread>=current)&(red>=.025-1e-12)
    ff=(act['rm']>=margin)&(act['wm']>=margin)&(iread>=current)&(red>=.025-1e-12)
    out['joint']={'nominal_pass':int(nf.sum()),'nominal_fail':int((~nf).sum()),'nominal_pass_lost_to_penalty':int((nf&~ff).sum()),
                  'sixsigma_pass':int(ff.sum()),'read_current_nominal_pass':int((iread>=current).sum())}
    return out

def group_removal(mu,g,iread,red):
    # Pure algebraic variance sensitivity. No revised model/parameters.
    groups={}
    for j,a in enumerate(AXES):
        mask=np.ones((5,5),bool);mask[:,j]=False;groups['axis/'+a]=mask
    for i,r in enumerate(ROLES):
        mask=np.ones((5,5),bool);mask[i,:]=False;groups['role/'+r]=mask
        for j,a in enumerate(AXES):
            mask=np.ones((5,5),bool);mask[i,j]=False;groups['coordinate/'+r+'/'+a]=mask
    groups['all_geometry']=np.broadcast_to(np.array([False,False,False,False,True]),(5,5))
    groups['all_variance']=np.zeros((5,5),bool)
    out={}
    orig={m:np.linalg.norm(g[m].reshape(480,25),axis=1) for m in METRICS}
    for name,mask in groups.items():
        s={m:np.linalg.norm(g[m][:,mask],axis=1) for m in METRICS}
        o=outcomes(mu,s,iread,red)
        out[name]={'strict_joint_pass':o['strict_or_diagnostic_joint_pass'],'joint_pass_by_area':o['joint_pass_by_area'],
                   'rm_ge8':o['rm_ge_threshold'],'wm_ge8':o['wm_ge_threshold'],
                   'rm_gain_mV':summary(6e3*(orig['rm']-s['rm'])),'wm_gain_mV':summary(6e3*(orig['wm']-s['wm']))}
    return out

def zvt_sensitivity(mu,g,iread,red):
    geo={m:np.sum(g[m][:,:,:4]**2,axis=(1,2)) for m in METRICS}
    vt={m:np.sum(g[m][:,:,4]**2,axis=1) for m in METRICS}
    out={}
    for t in SCALES:
        sd={m:np.sqrt(geo[m]+t*t*vt[m]) for m in METRICS}
        o=outcomes(mu,sd,iread,red)
        out[str(t)]={'strict_joint_pass':o['strict_or_diagnostic_joint_pass'],'joint_pass_by_area':o['joint_pass_by_area'],'rm_ge8':o['rm_ge_threshold'],'wm_ge8':o['wm_ge_threshold']}
    feasible=(iread>=I)&(red>=.025-1e-12)
    required=[]
    for m in METRICS:
        allow=(mu[m]-M)/6
        ok=(allow>=0)&(allow*allow>=geo[m])
        feasible&=ok
        room=np.maximum(allow*allow-geo[m],0)
        assert (vt[m]>0).all()
        required.append(np.minimum(np.sqrt(room/vt[m]),1))
    t=np.minimum(*required)
    return {'fixed_scale_sensitivity':out,
            'cells_could_pass_solely_hypothetical_zvt_scaling':int(feasible.sum()),
            'cells_could_never_pass_solely_hypothetical_zvt_scaling':int((~feasible).sum()),
            'max_allowed_common_zvt_gradient_scale_feasible_cells':summary(t[feasible]) if feasible.any() else None,
            'required_fractional_reduction_feasible_cells':summary(1-t[feasible]) if feasible.any() else None}

def parity(mu,sd,iread,red,mode):
    prev=json.loads((HERE.parent/'vt_offset_sram'/(mode+'_aggregate.json')).read_text())['result']['offset_RBF']
    v=prev['descriptive']; l=prev['locked_metrics']
    o=outcomes(mu,sd,iread,red);r=outcomes(mu,sd,iread,red,0.,30e-6)
    checks={
        'basic_feasible':abs(o['strict_or_diagnostic_joint_pass']-l['basic_feasible']),
        'max_wm6_by_area':float(np.max(np.abs(np.array(o['max_wm6_by_area_mV'])-l['max_wm6_mV_by_area']))),
        'max_rm6_by_area':float(np.max(np.abs(np.array(o['max_rm6_by_area_mV'])-l['max_rm6_mV_by_area']))),
        'mean_rm_sd_mV':abs(float(sd['rm'].mean()*1e3)-v['mean_rm_sd_mV']),
        'mean_wm_sd_mV':abs(float(sd['wm'].mean()*1e3)-v['mean_wm_sd_mV']),
        'rm6_min_mV':abs(o['rm_margin_mV']['min']-v['rm6_min_mV']),
        'wm6_min_mV':abs(o['wm_margin_mV']['min']-v['wm6_min_mV']),
        'rm_ge8':abs(o['rm_ge_threshold']-v['rm6_ge8_count']),
        'wm_ge8':abs(o['wm_ge_threshold']-v['wm6_ge8_count']),
        'iread_ge31':abs(int((iread>=I).sum())-v['Iread_nominal_ge31_count']),
        'iread_min':abs(float(iread.min()*1e6)-v['nominal_Iread_min_uA']),
        'iread_median':abs(float(np.median(iread)*1e6)-v['nominal_Iread_median_uA_across_cells']),
        'iread_max':abs(float(iread.max()*1e6)-v['nominal_Iread_max_uA']),
        'raw_joint':abs(r['strict_or_diagnostic_joint_pass']-v['raw_ge0_ge30_point_proxy_pass']),
        'raw_by_area':int((np.array(r['joint_pass_by_area'])!=v['areas_raw_point_proxy_pass_count']).sum()),
    }
    rm=mu['rm']-6*sd['rm'];wm=mu['wm']-6*sd['wm']
    pair=(rm>=M)&(wm>=M)&(iread>=I)&(red>=.025-1e-12)
    pair=pair.reshape(32,3,5)
    w=wm.reshape(32,3,5)
    pair &= w-w[:,:,:1]>=.003;pair[:,:,0]=False
    checks['paired_feasible']=abs(int(pair.sum())-l['paired_feasible'])
    assert max(checks.values())<1e-9,checks
    return {'max_abs':float(max(checks.values())),'checks':checks}

def main():
    g,w,red=make_cells();assert len(w)==480
    ds=[dict(g,W=w[:,i]) for i in range(5)]
    model=fit_model('kit_area')
    base=[model(d,p) for d,p in zip(ds,POL)]
    nominal=sram_metrics(*base);mu={m:nominal[m] for m in METRICS};iread=nominal['iread']
    geom=calc(model,ds,base,list(range(4)))
    print('GEOMETRY_DONE',flush=True)
    results={}
    for mode in ('kit_area','r19_reported'):
        a=copy.copy(model);a.avt_mode=mode;a.avt=a.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
        base2=[a(d,p) for d,p in zip(ds,POL)]
        assert all(np.array_equal(base[i][k],base2[i][k]) for i in range(5) for k in base[i])
        v=calc(a,ds,base2,[4])
        grads={m:np.concatenate((geom[m],v[m]),axis=2) for m in METRICS}
        sd={m:np.linalg.norm(grads[m].reshape(480,25),axis=1) for m in METRICS}
        pf=parity(mu,sd,iread,red,mode)
        r={'archive_fingerprint':pf,'nominal_read_current_uA':summary(1e6*iread),
           'variance_attribution':{m:attribution(grads[m]) for m in METRICS},
           'bottleneck_strict':bottleneck(mu,sd,iread,red,M,I),
           'bottleneck_raw_point_proxy':bottleneck(mu,sd,iread,red,0.,30e-6),
           'hypothetical_variance_removal':group_removal(mu,grads,iread,red),
           'hypothetical_zvt_gradient_scaling':zvt_sensitivity(mu,grads,iread,red)}
        results[mode]=r
        print('MODE',mode,'fingerprint',pf['max_abs'],'bottleneck',r['bottleneck_strict']['joint'],'zvt scale',r['hypothetical_zvt_gradient_scaling'],flush=True)
    report={'scope':'fixed Task5 surrogate first-order local independent FD variance contribution; not true SRAM or MC safety, no candidate change or coefficient adoption',
            'cells_per_mode':480,'role_axes':25,'fd_scenarios_per_mode':24000,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
            'results':results}
    (HERE/'aggregate.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
