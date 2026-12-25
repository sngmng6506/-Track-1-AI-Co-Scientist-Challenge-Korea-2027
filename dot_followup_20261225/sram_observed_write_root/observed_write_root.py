"""Locked observed full-gate IdVd sign-bracket write-node diagnostic; aggregate only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,hashlib,json,subprocess
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment,brentq
from scipy.spatial.distance import cdist
from scipy.interpolate import PchipInterpolator
from sklearn.preprocessing import StandardScaler
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'task1_vt_offset_repro'),str(HERE.parent/'task1_oof')]
from vt_offset_repro import predictions,metric_diff,r,need,ARMS
from task1_oof import metrics,errors
from mbcfet_kit.compact import VDD,VD_GRID,ids,_bisect

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fold(d,p):
    order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}'.encode()).digest())
    z=np.empty(len(d),int);z[order]=np.arange(len(d))%5
    need(len(d)==1200 and d.design_id.is_unique and not d[r.GEO].duplicated().any() and np.array_equal(np.bincount(z),np.full(5,240)),'fold contract');return z

def stats(x):
    a=np.asarray(x,float);need(a.size>0 and np.isfinite(a).all(),'finite values');return {k:float(v) for k,v in zip(('mean','median','p95','max','min'),(a.mean(),np.median(a),np.quantile(a,.95),a.max(),a.min()))}
def prepare():
    d={p:pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv',usecols=['design_id']+r.GEO) for p in 'np'}
    folds={p:fold(d[p],p) for p in 'np'};pair={};hash=hashlib.sha256()
    for j in range(5):
        x={p:r.feature_raw(d[p])[:,:7] for p in 'np'}
        t=StandardScaler().fit(np.concatenate([x[p][folds[p]!=j] for p in 'np']))
        h={p:np.flatnonzero(folds[p]==j) for p in 'np'}
        c=cdist(t.transform(x['n'][h['n']]),t.transform(x['p'][h['p']]),'sqeuclidean')
        ni,pi=linear_sum_assignment(c);need(np.array_equal(ni,np.arange(240)) and len(set(pi))==240,'pairings')
        i=np.column_stack([h['n'][ni],h['p'][pi]]);hash.update(np.ascontiguousarray(i,dtype='<i8').tobytes());pair[j]=(ni,pi,np.sqrt(c[ni,pi]))
    sig=hash.hexdigest();p=HERE/'PAIR_LOCK.sha256'
    if p.exists():need(p.read_text().strip()==sig,'pair signature drift')
    else:p.write_text(sig+'\n')
    return d,folds,pair,sig

def balance(a,b):return a-b[:,::-1]

def root_grid(F):
    need(F.ndim==2 and F.shape[1]==8 and np.isfinite(F).all(),'finite 8point curves');need((np.diff(F,axis=1)>0).all(),'non-monotone balance; HOLD, no dropped pairs')
    need((F[:,0]<0).all() and (F[:,-1]>0).all(),'invalid endpoint bracket')
    j=np.sum(F<0,axis=1)-1;ix=np.arange(len(F));need(((j>=0)&(j<7)).all())
    lo=VD_GRID[j];hi=VD_GRID[j+1];f0=F[ix,j];f1=F[ix,j+1];s=(f1-f0)/(hi-lo);z=lo-f0/s
    need(((z>=lo)&(z<=hi)).all() and (s>0).all(),'bad PWL')
    # Only coarse sign interval for exact-zero observed grid value, force a degenerate interval there.
    eq=f1==0;lo=np.where(eq,hi,lo)
    return z,s,j,lo,hi

def true_pchip(F):
    return np.array([brentq(PchipInterpolator(VD_GRID,f,extrapolate=False),0,VDD,xtol=1e-13) for f in F])

def evaluate(cp_n,cp_p,pg,pw, F, obs):
    z,sec,j,lo,hi,pchip=obs
    P=balance(pg,pw);zgrid,secp,_,_,_=root_grid(P)
    fun=lambda v:ids(cp_n,VDD,v)-ids(cp_p,VDD,VDD-v)
    exact=_bisect(fun,0.,np.ones(len(P))*VDD)
    ix=np.arange(len(P));predsec=(P[ix,j+1]-P[ix,j])/(VD_GRID[j+1]-VD_GRID[j]);
    tol=VDD/(2**23) # half supplied outer bisection bracket width
    false=(exact<lo-tol)|(exact>hi+tol)
    dist=np.maximum.reduce([lo-exact,exact-hi,np.zeros(len(P))])
    return {'grid_proxy_abs_mV':1000*abs(zgrid-z),'continuous_minus_PWL_proxy_abs_mV':1000*abs(exact-z),
            'continuous_minus_PCHIP_proxy_abs_mV':1000*abs(exact-pchip),'continuous_grid_interp_shift_abs_mV':1000*abs(exact-zgrid),
            'continuous_outside_observed_bracket':false,'continuous_bracket_distance_mV':1000*dist,
            'grid_sign_disagreements':np.sum(np.sign(P)!=np.sign(F),axis=1),'same_observed_bracket_secant_relerr':abs(predsec-sec)/sec}

def summarize(x):
    o={}
    for k,v in x.items():
        if k=='continuous_outside_observed_bracket':o[k]=int(v.sum())
        elif k=='grid_sign_disagreements':o[k]=int(v.sum());o['pairs_with_grid_sign_disagreement']=int((v>0).sum())
        else:o[k]=stats(v)
    return o

def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    inputs,folds,pair,sig=prepare();print('LOCKED_PAIRS',sig,flush=True)
    d={p:pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv')for p in 'np'};old=json.loads((HERE.parent/'task1_vt_offset_oof'/'aggregate.json').read_text())
    cols={p:[k for k in d[p] if k.startswith(('logId_','Id_','Cgg_'))]for p in 'np'}
    for p in 'np':
        need(inputs[p].equals(d[p][inputs[p].columns]) and len(cols[p])==58 and all(k.startswith('Id_vg0.65_vd') for k in cols[p][36:44]),'read order/curve schema')
    folds_out={};arrays={a:[] for a in ARMS};oobs=[];fingerprints=[]
    for j in range(5):
        nidx,pidx,di=pair[j];ix={'n':nidx,'p':pidx};held={};arms={};share={};y={}
        for p in 'np':
            h=folds[p]==j;tr,te=d[p].loc[~h],d[p].loc[h];held[p]=te[r.GEO].copy();need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,held[p].to_numpy()))),'held leak')
            arms[p],err=predictions(tr,held[p],cols[p]);need(set(arms[p])==set(ARMS) and not err,'held predictions');share[p]=r.shares(tr);y[p]=te[cols[p]].to_numpy(float)
            for a in ARMS:
                f=arms[p][a][1];m=metrics(y[p],f,errors(y[p],f));delta=metric_diff(m,old['cells'][p+'_'+str(j)]['metrics'][a]);need(delta<=1e-10,'prior fingerprint drift');fingerprints.append(delta)
        F=balance(y['n'][nidx,36:44],y['p'][pidx,36:44]);z,s,jj,lo,hi=root_grid(F);pch=true_pchip(F)
        need(((pch>=lo-1e-12)&(pch<=hi+1e-12)).all(),'PCHIP bracket')
        oo={'distance':di,'observed_bracket_width_mV':1e3*(hi-lo),'pwl_pchip_shift_abs_mV':1e3*abs(z-pch),'observed_pwl_root_mV':1e3*z,'observed_bracket_secant_uA_per_V':1e6*s};oobs.append(oo)
        obs=(z,s,jj,lo,hi,pch);m={}
        for a in ARMS:
            cp={p:r.decode(arms[p][a][0],held[p].W.to_numpy(),share[p]) for p in 'np'}
            cp={p:{k:v[ix[p]] for k,v in cp[p].items()}for p in 'np'}
            vals=evaluate(cp['n'],cp['p'],arms['n'][a][1][nidx,36:44],arms['p'][a][1][pidx,36:44],F,obs);arrays[a].append(vals);m[a]=summarize(vals)
        folds_out[str(j)]={'pairs':240,'observed':{k:stats(v) for k,v in oo.items()},'models':m}
        print('FOLD',j,[(a,m[a]['grid_proxy_abs_mV']['mean'],m[a]['continuous_outside_observed_bracket'])for a in ARMS],flush=True)
    ag={a:summarize({k:np.concatenate([v[k]for v in arrays[a]])for k in arrays[a][0]})for a in ARMS}
    ob={k:stats(np.concatenate([v[k]for v in oobs]))for k in oobs[0]}
    gates={}
    x=ag['offset_RBF']
    for a in ('B','B_RBF'):
        b=ag[a];gates[a]={'pooled_grid_root_MAE_10pct_lower':x['grid_proxy_abs_mV']['mean']<=.9*b['grid_proxy_abs_mV']['mean'],
                         'pooled_grid_root_p95_nonincrease':x['grid_proxy_abs_mV']['p95']<=b['grid_proxy_abs_mV']['p95'],
                         'pooled_bracket_nonincrease':x['continuous_outside_observed_bracket']<=b['continuous_outside_observed_bracket'],
                         'all_fold_bracket_nonincrease':all(v['models']['offset_RBF']['continuous_outside_observed_bracket']<=v['models'][a]['continuous_outside_observed_bracket'] for v in folds_out.values()),
                         'median_secant_nonincrease':x['same_observed_bracket_secant_relerr']['median']<=b['same_observed_bracket_secant_relerr']['median']}
    # Locked paired comparisons, aggregate only; preserve pairwise rather than unpaired interpretation.
    paired={}
    for a in ('B','B_RBF'):
        paired[a]={}
        for metric in ('grid_proxy_abs_mV','continuous_minus_PWL_proxy_abs_mV','continuous_minus_PCHIP_proxy_abs_mV','same_observed_bracket_secant_relerr'):
            oldv=np.concatenate([v[metric] for v in arrays[a]])
            newv=np.concatenate([v[metric] for v in arrays['offset_RBF']]);delta=oldv-newv
            paired[a][metric]={'improved_count':int((delta>0).sum()),'equal_count':int((delta==0).sum()),'worsened_count':int((delta<0).sum()),'signed_gain':stats(delta)}
    baseline_saturated=(ag['B_RBF']['continuous_outside_observed_bracket']<=12)
    interpolation_dominance=ob['pwl_pchip_shift_abs_mV']['mean']>max(0.,ag['B_RBF']['grid_proxy_abs_mV']['mean']-x['grid_proxy_abs_mV']['mean'])
    out={'scope':'OOF TRAIN observed full-gate current sign brackets, artificial cross-polarity pairing; interpolation is not observed true root; no actual shared geometry SRAM, MC, yield or score','pairs':1200,'folds':folds_out,'observed':ob,'models':ag,'gates':gates,'paired_offset_RBF_vs_baseline':paired,'B_RBF_coarse_bracket_saturated_99pct':baseline_saturated,'interpolation_difference_exceeds_grid_root_gain_vs_B_RBF':interpolation_dominance,'max_archived_nominal_fingerprint_abs_diff':max(fingerprints),'archived_metric_pairs_checked':len(fingerprints),'pairing_sha256':sig,'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__)}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('RESULT',json.dumps({k:out[k]for k in ('models','gates','observed','interpolation_difference_exceeds_grid_root_gain_vs_B_RBF','B_RBF_coarse_bracket_saturated_99pct')}),flush=True)
if __name__=='__main__':main()
