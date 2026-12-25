"""Independent reconstruction of surviving SRAM_WIDTH_LOCK.md.

Original historical SRAM source bytes unavailable. This reconstructs locked
Sobol/area/width/FD protocol from the surviving written contract and requires
historical cubic/direct aggregate fingerprints before touching frozen B.
No new MC, no changed candidate, no search or release; model proxy only.
All generated private outputs excluded from publication.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse, copy, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import qmc, norm
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'practical'))
import circuit_model as cubic
import leakage_circuit_model as direct
from frozen_b_task1 import load_checkpoint
from mbcfet_kit.compact import SPEC,DEV_KEYS,BOUNDS,process_ok,sram_metrics,sram_area,S_SP
from mbcfet_kit.variation import L

SEED=271205
TARGETS=np.array([.025,.035,.05])
VARIANTS=('uniform','pd1','pd2','pg1','pg2')
ROLES=('pg','pd','pu','pd2','pu2')
POL=('n','n','p','n','p')
AXES=('dLg','dTsh','dW','dTis','zvt')
SIGMA=np.array([L['Lg_nm'],L['Tsh_nm'],L['W_nm'],L['Tis_nm'],1.])
STEP=.1
# Prior report's decimal precision, mV. These are validation fingerprints,
# not calibration targets; protocol is fixed and must not be tuned to them.
HIST_MAX={
    'cubic':{'kit_area':[-13.4908,-23.7258,-41.5819],'r19_reported':[5.5960,-4.1418,-21.1028]},
    'direct':{'kit_area':[-13.7759,-24.0216,-41.8613],'r19_reported':[5.3021,-4.4283,-21.3704]}
}
def need(flag,msg):
    if not bool(flag): raise RuntimeError(msg)

def make_cells():
    domain=np.array([BOUNDS[k] for k in DEV_KEYS])
    x=qmc.scale(qmc.Sobol(len(DEV_KEYS),scramble=True,seed=SEED).random_base2(5),domain[:,0],domain[:,1])
    legal=process_ok({k:x[:,i] for i,k in enumerate(DEV_KEYS)})
    need(x.shape==(32,7) and legal.all(),'locked shape pool differs from historical 32 legal shapes')
    ref=SPEC['reference_sram'];ref_area=sram_area(ref['W_PU'],ref['W_PD'],ref['W_PG'])
    rec=[]
    for i,shape in enumerate(x):
        for j,area in enumerate(TARGETS):
            wpu=15.
            M=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*S_SP)*(1-area)-wpu-1.5*S_SP
            need(np.isclose(M,[21.975,21.165,19.95][j],rtol=0,atol=1e-12),'width target differs from lock')
            for k,(dpg,dpd) in enumerate([(0,0),(0,-1),(0,-2),(-1,0),(-2,0)]):
                wpg=M+dpg;wpd=M+dpd
                widths=[wpg,wpd,wpu,wpd,wpu]
                need(np.all((np.asarray(widths)>=BOUNDS['W'][0])&(np.asarray(widths)<=BOUNDS['W'][1])),'illegal nominal width')
                reduction=1-sram_area(wpu,wpd,wpg)/ref_area
                need(np.isclose(reduction,area,rtol=0,atol=1e-12),'non-isosized width variant')
                rec.append((i,j,k,shape,widths,reduction))
    need(len(rec)==480,'incorrect frozen cell count')
    matrix=np.array([r[3] for r in rec]);widths=np.array([r[4] for r in rec]);red=np.array([r[5] for r in rec])
    return {k:matrix[:,i] for i,k in enumerate(DEV_KEYS)},widths,red

def support_probability(g,widths):
    """Independent local geometry offsets only; no threshold/margin safety claim."""
    N=len(widths);inside=np.ones(N)
    for role in range(5):
        for key,s in zip(('Lg','Tsh','W','Tis'),SIGMA[:4]):
            x=widths[:,role] if key=='W' else g[key]
            lo,hi=BOUNDS[key]
            inside*=norm.cdf((hi-x)/s)-norm.cdf((lo-x)/s)
    return 1-inside

def evaluate(model,g,widths,red):
    N=len(widths);need(N==480,'incorrect cell count')
    ds=[dict(g,W=widths[:,i]) for i in range(5)]
    ts=time.perf_counter()
    base=[model(d,p) for d,p in zip(ds,POL)]
    mdl=sram_metrics(*base)
    gradients={'rm':[],'wm':[]};calls=0
    for role in range(5):
        for axis,s in zip(AXES,SIGMA):
            vals=[]
            for sign in (-1,1):
                pert=base.copy();pert[role]=model(ds[role],POL[role],{axis:sign*STEP*s})
                vals.append(sram_metrics(*pert));calls+=N
            for metric in gradients:
                gradients[metric].append((vals[1][metric]-vals[0][metric])/(2*STEP))
    need(calls==24000,'incorrect frozen stencil scenario count')
    sd={k:np.linalg.norm(np.stack(v,axis=1),axis=1) for k,v in gradients.items()}
    rm=mdl['rm']-6*sd['rm'];wm=mdl['wm']-6*sd['wm'];ir=mdl['iread']
    need(np.isfinite(np.column_stack([rm,wm,ir,sd['rm'],sd['wm']])).all(),'invalid frozen cell/stencil')
    # Compare each variant to its same shape, same area uniform control.
    rm=rm.reshape(32,3,5);wm=wm.reshape(32,3,5);ir=ir.reshape(32,3,5)
    rmean=mdl['rm'].reshape(32,3,5);wmean=mdl['wm'].reshape(32,3,5)
    rsd=sd['rm'].reshape(32,3,5);wsd=sd['wm'].reshape(32,3,5)
    dr=rm-rm[:,:,:1];dw=wm-wm[:,:,:1]
    area=red.reshape(32,3,5)
    feasible=(rm>=.008)&(wm>=.008)&(ir>=31e-6)&(area>=.025-1e-12)
    paired=feasible&(dw>=.003);paired[:,:,0]=False
    out={'cells':N,'uniform_controls':96,'paired_variants':384,'stencil_scenarios':calls,
         'invalid':0,'basic_feasible':int(feasible.sum()),'paired_feasible':int(paired.sum()),
         'max_wm6_mV_by_area':(np.max(wm,axis=(0,2))*1e3).tolist(),
         'max_rm6_mV_by_area':(np.max(rm,axis=(0,2))*1e3).tolist(),
         'minutes':float((time.perf_counter()-ts)/60),'paired_effects':{}}
    for k,name in enumerate(VARIANTS[1:],1):
        out['paired_effects'][name]={'wm6_mean_gain_mV_by_area':(np.mean(dw[:,:,k],axis=0)*1e3).tolist(),
            'rm6_mean_gain_mV_by_area':(np.mean(dr[:,:,k],axis=0)*1e3).tolist(),
            'wm_nominal_mean_gain_mV_by_area':(np.mean(wmean[:,:,k]-wmean[:,:,0],axis=0)*1e3).tolist(),
            'wm_sd_mean_gain_mV_by_area':(np.mean(wsd[:,:,k]-wsd[:,:,0],axis=0)*1e3).tolist(),
            'rm_nominal_mean_gain_mV_by_area':(np.mean(rmean[:,:,k]-rmean[:,:,0],axis=0)*1e3).tolist(),
            'rm_sd_mean_gain_mV_by_area':(np.mean(rsd[:,:,k]-rsd[:,:,0],axis=0)*1e3).tolist(),
            'wm6_positive_count':int((dw[:,:,k]>0).sum()),'wm6_ge_3mV_count':int((dw[:,:,k]>=.003).sum())}
    return out, (rm,wm,ir,rsd,wsd)

def validate_historical(out,method,mode):
    expected=np.array(HIST_MAX[method][mode])
    actual=np.array(out['max_wm6_mV_by_area'])
    need(np.max(np.abs(expected-actual))<=.000055,f'{method}/{mode}: prior max fingerprints mismatch, expected {expected}, got {actual}')
    need(out['basic_feasible']==0 and out['paired_feasible']==0,'historical feasibility fingerprint mismatch')
    if method=='cubic' and mode=='kit_area':
        d=out['paired_effects']['pd2']
        need(d['wm6_positive_count']==96 and d['wm6_ge_3mV_count']==43,'historical PD2 improvement count mismatch')
        need(np.max(np.abs(np.array(d['wm6_mean_gain_mV_by_area'])-np.array([2.87,2.97,3.13])))<=.0051,'historical PD2 rounded mean fingerprint mismatch')
    return float(np.max(np.abs(expected-actual)))

def main():
    a=argparse.ArgumentParser();a.add_argument('--checkpoint',type=Path,default=HERE/'artifacts'/'frozen_b_checkpoint.npz')
    a.add_argument('--out',type=Path,default=HERE/'artifacts'/'sram_locked_reconstruction.json');args=a.parse_args()
    g,widths,red=make_cells();support=support_probability(g,widths)
    allr={'purpose':'independent written-lock reconstruction; old source bytes absent, not exact historical source replay; no new MC/candidate selection',
          'lock_sha256':hashlib.sha256((HERE.parent/'practical'/'SRAM_WIDTH_LOCK.md').read_bytes()).hexdigest(),
          'checkpoint_file_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
          'support_probability_any_local_perturbed_geometry_outside_box':{'min':float(support.min()),'median':float(np.median(support)),'max':float(support.max())},
          'historical_fingerprints':{},'results':{},'paired_model_change':{}}
    metrics={}
    # Fail closed BEFORE B inference if surviving contract cannot reproduce
    # previously published baselines at their decimal precision.
    for method,module in [('cubic',cubic),('direct',direct)]:
        base=module.fit_model('kit_area')
        for mode in ('kit_area','r19_reported'):
            m=copy.copy(base)
            m.avt_mode=mode
            m.avt=m.kit_area.copy() if mode=='kit_area' else cubic.R19_REPORTED.copy()
            out,metrics[(method,mode)]=evaluate(m,g,widths,red)
            print(method,mode,json.dumps(out),flush=True)
            discrepancy=validate_historical(out,method,mode)
            allr['historical_fingerprints'][method+'/'+mode]={'max_wm6_rounding_discrepancy_mV':discrepancy,'matched':True}
            allr['results'][method+'/'+mode]=out
    model,meta,digest=load_checkpoint(args.checkpoint)
    allr['checkpoint_canonical_array_sha256']=digest
    for mode in ('kit_area','r19_reported'):
        m=copy.copy(model);m.avt_mode=mode
        m.avt=m.kit_area.copy() if mode=='kit_area' else cubic.R19_REPORTED.copy()
        out,metrics[('B',mode)]=evaluate(m,g,widths,red)
        allr['results']['B/'+mode]=out
        print('B',mode,json.dumps(out),flush=True)
        for old in ('cubic','direct'):
            before=metrics[(old,mode)];after=metrics[('B',mode)]
            comparisons={}
            for k,x,y,s in zip(('rm6_mV','wm6_mV','iread_uA','rm_sd_mV','wm_sd_mV'),before,after,(1e3,1e3,1e6,1e3,1e3)):
                delta=(y-x)*s;comparisons[k]={'mean':float(delta.mean()),'min':float(delta.min()),'max':float(delta.max()),'mean_abs':float(np.mean(np.abs(delta)))}
            allr['paired_model_change'][old+'->B/'+mode]=comparisons
    allr['conclusion']='STOP if no unchanged gate pass; only proxy transfer, no geometric candidates chosen or promoted'
    args.out.parent.mkdir(exist_ok=True,parents=True);args.out.write_text(json.dumps(allr,indent=2,allow_nan=False))
if __name__=='__main__':main()
