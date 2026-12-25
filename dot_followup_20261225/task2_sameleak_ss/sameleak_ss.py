"""Retrospective observed-quantity matching only; no matched causal intervention."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO
from mbcfet_kit.compact import BOUNDS,process_ok,VD_GRID,VDD
MATCH=['Ioff','SS','logId_vd0.05_vg0.05','logId_vd0.05_vg0.15','Id_vg0.325_vd0.650','Id_vg0.65_vd0.279','Id_vg0.65_vd0.371','Cgg_vd0_vg0.00','Cgg_vd0_vg0.65']
TARGET=['logId_vd0.65_vg0.10','logId_vd0.65_vg0.20']
DEFS=('supplied_SS','low_vd_curve_SS')
TOL=np.array([.05,.025,.025])
MINCOUNT=10
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(v):
    v=np.asarray(v,float);assert len(v)>0 and np.isfinite(v).all()
    return dict(mean=float(v.mean()),median=float(np.median(v)),p05=float(np.quantile(v,.05)),p95=float(np.quantile(v,.95)))
def prep(p):
    f=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id']+GEO+MATCH)
    assert len(f)==1200 and f.design_id.is_unique and not f[GEO].duplicated().any() and not set(f).intersection(TARGET)
    ds={k:f[k].to_numpy(float)for k in GEO};legal=np.logical_and.reduce([(ds[k]>=BOUNDS[k][0])&(ds[k]<=BOUNDS[k][1])for k in GEO])&process_ok(ds)
    order=sorted(range(len(f)),key=lambda i:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{f.design_id.iloc[i]}'.encode()).digest());fold=np.empty(len(f),int);fold[order]=np.arange(len(f))%5;assert np.array_equal(np.bincount(fold),np.full(5,240))
    assert np.isclose((VD_GRID[3]+VD_GRID[4])/2,VDD/2)
    mid=.5*(f['Id_vg0.65_vd0.279'].to_numpy()+f['Id_vg0.65_vd0.371'].to_numpy())
    ieff=.5*(mid+f['Id_vg0.325_vd0.650'].to_numpy())
    cap=(1.5*f['Cgg_vd0_vg0.65'].to_numpy()+1.9*f['Cgg_vd0_vg0.00'].to_numpy())/.85
    ioff=f.Ioff.to_numpy();assert all(np.isfinite(x).all() and (x>0).all()for x in (ieff,cap,ioff))
    logs=np.column_stack([np.log10(v)for v in (ioff,ieff,cap)])
    bins=np.floor(logs[:,0]/.1).astype(int)
    dy=f['logId_vd0.05_vg0.15'].to_numpy()-f['logId_vd0.05_vg0.05'].to_numpy();assert np.isfinite(dy).all() and (dy>0).all()
    ss={'supplied_SS':f.SS.to_numpy(),'low_vd_curve_SS':100./dy};assert all(np.isfinite(x).all() and (x>0).all()for x in ss.values())
    ids=f.design_id.astype(str).to_numpy();pairs={};diag={}
    for j in range(5):
        ids0=np.flatnonzero(legal&(fold==j));a,b=np.triu_indices(len(ids0),1);a=ids0[a];b=ids0[b]
        dist=abs(logs[a]-logs[b]);eligible=(bins[a]==bins[b])&(dist<=TOL+1e-12).all(1)
        a=a[eligible];b=b[eligible];l2=np.linalg.norm(dist[eligible]/TOL,axis=1)
        for name in DEFS:
            S=ss[name];lo=np.where(S[a]<=S[b],a,b);hi=np.where(S[a]<=S[b],b,a);gap=S[hi]-S[lo];good=gap>=3.-1e-12
            Lo,Hi=lo[good],hi[good];D=l2[good];G=gap[good]
            ii=np.lexsort((ids[Hi],ids[Lo],D));av=np.ones(len(f),bool);idx=[]
            for i in ii:
                if av[Lo[i]] and av[Hi[i]]:idx.append(i);av[Lo[i]]=av[Hi[i]]=False
            ix=np.array(idx,int);P=np.column_stack([Lo[ix],Hi[ix]]).astype('<i8')
            assert len(np.unique(P))==2*len(P)
            k=(name,j);pairs[k]=P;diag[name+'_'+str(j)]={'fold':j,'definition':name,'eligible_inputs':len(ids0),'pre_SS_matching_pairs':len(a),'ss_gap_eligible_pairs':len(Lo),'disjoint_pairs':len(P),'qualified':len(P)>=MINCOUNT,
                'distinct_bins_selected':len(set(bins[P[:,0]])),'pair_sha256':hashlib.sha256(P.tobytes()).hexdigest()}
            if len(P):
                z=diag[name+'_'+str(j)];z['SS_gap_mV_dec_rounded_median']=round(float(np.median(G[ix])),2)
                z['abs_match_log_gap_rounded_medians']=[round(float(t),4)for t in np.median(abs(logs[P[:,0]]-logs[P[:,1]]),axis=0)]
    return f,logs,ss,pairs,diag
def outcomes(p,prep):
    f,logs,ss,pairs,diag=prep
    good={k:pair for k,pair in pairs.items() if diag[k[0]+'_'+str(k[1])]['qualified']}
    if not good:return {}
    indices=set(np.concatenate([a.ravel()for a in good.values()]).tolist())
    tq=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id']+TARGET,skiprows=lambda j:j!=0 and j-1 not in indices)
    assert set(tq.design_id)==set(f.design_id.iloc[sorted(indices)]) and len(tq)==len(indices)
    tq=tq.set_index('design_id');o={}
    for (name,j),P in good.items():
        L,H=P[:,0],P[:,1];il=f.design_id.iloc[L].to_numpy();ih=f.design_id.iloc[H].to_numpy()
        r={}
        for col in TARGET:
            vl=tq.loc[il,col].to_numpy();vh=tq.loc[ih,col].to_numpy();raw=vl-vh;norm=raw-(logs[L,0]-logs[H,0]);gap=ss[name][H]-ss[name][L]
            corr=spearmanr(gap,norm).statistic
            assert np.isfinite(raw).all() and np.isfinite(norm).all()
            r[col]={'raw_low_minus_high_SS_logI_difference':stats(raw),'normalized_low_minus_high_SS_log_rise_difference':stats(norm),
                    'positive_count':int((norm>0).sum()),'negative_count':int((norm<0).sum()),'zero_count':int((norm==0).sum()),
                    'gap_vs_normalized_difference_spearman':float(corr)if np.isfinite(corr)else None}
        o[name+'_'+str(j)]={'disjoint_pairs':len(P),'target':r,'signed_match_log_gap_means':[float(t)for t in (logs[L]-logs[H]).mean(0)]}
    return o
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    allp={p:prep(p)for p in 'np'};diags={p:allp[p][4]for p in 'np'}
    setup={'cells':diags,'support':{p:{n:{'qualified_folds':sum(int(diags[p][n+'_'+str(j)]['qualified'])for j in range(5)),
              'disjoint_selected_pairs':sum(diags[p][n+'_'+str(j)]['disjoint_pairs']for j in range(5))}for n in DEFS} for p in 'np'}}
    lock=HERE/'PAIR_LOCK.json'
    if lock.exists():assert json.loads(lock.read_text())==setup
    else:lock.write_text(json.dumps(setup,indent=2)+'\n')
    print('MATCH_LOCK',setup['support'],flush=True)
    result={p:outcomes(p,allp[p])for p in 'np'}
    OK=all(setup['support'][p][n]['qualified_folds']>=3 for p in 'np' for n in DEFS)
    out={'scope':'retrospective provided label matching, no predictive or actual matched same-leak intervention; full-drain low-gate target not used in matching',
         'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'input_matching':setup,'support_gate_pass':OK,
         'outcomes':result,'interpretation':'DESCRIPTIVE_CROSS_BIAS_ASSOCIATION_ONLY' if OK else 'STOP_SPARSE'}
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('OUTCOME_CELL_COUNTS',{p:len(result[p])for p in 'np'},'PASS',OK,flush=True)
if __name__=='__main__':main()
