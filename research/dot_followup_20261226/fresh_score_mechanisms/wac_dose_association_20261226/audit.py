"""Fixed observed-row WAC dose-association audit; no model checkpoint changes or MC."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

GEO=["Lg","Tsh","Tis","Tsp","ksp","logN","Vth0","W"]
OUTCOME=["Ion","Ioff","Rs","Cside"]
CP=["Rc","Rv","Rx","Cgc","Cfr","Cis"]
def need(expr,msg):
    if not bool(expr): raise ValueError(msg)
def mean_axis(a):
    return np.mean(a,axis=0)
def num(z): return np.asarray(z).tolist()
def bands(d):
    need(np.all((d>=0)&(d<=1)), "unexpected depth outside legal")
    return np.minimum(np.asarray(d*4,dtype=int),3)
def folds(d,p):
    order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK-WAC-ANCHOR-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
    for h in np.array_split(order,5):
        h=np.asarray(h); t=np.setdiff1d(np.arange(len(d)),h)
        need(len(h)==160 and len(t)==640, "held split mismatch")
        yield t,h
def features(x,t,h,degree):
    scaler=StandardScaler().fit(x[t]); train=scaler.transform(x[t]);held=scaler.transform(x[h])
    if degree==1:return train,held
    poly=PolynomialFeatures(2,include_bias=False).fit(train)
    a=poly.transform(train);b=poly.transform(held);s=StandardScaler().fit(a)
    return s.transform(a),s.transform(b)
def fit(d,p,degree,alpha):
    x=d[GEO].to_numpy().copy(); need(np.all(x[:,4]>0),"bad ksp");x[:,4]=np.log(x[:,4])
    b=bands(d.wac.to_numpy())
    raw=np.column_stack([d.Ion,d.Ioff,d[CP[:3]].sum(axis=1),d[CP[3:]].sum(axis=1)])
    need(np.isfinite(raw).all() and (raw>0).all(),"invalid outcome")
    y=np.log10(raw); N=len(d)
    mu=np.full((N,4,4),np.nan); pi=np.full((N,4),np.nan)
    base=np.full((N,4),np.nan); foldidx=np.full(N,-1,dtype=int)
    for f,(t,h) in enumerate(folds(d,p)):
        z,zh=features(x,t,h,degree)
        prop=LogisticRegression(C=.1,max_iter=2000).fit(z,b[t])
        need(np.array_equal(prop.classes_,np.arange(4)) and np.all(prop.n_iter_<2000),"propensity fit fail")
        pi[h]=prop.predict_proba(zh)
        base[h]=Ridge(alpha=alpha).fit(z,y[t]).predict(zh)
        for k in range(4):
            m=b[t]==k
            need(m.sum()>80, "insufficient arm train")
            mu[h,k]=Ridge(alpha=alpha).fit(z[m],y[t][m]).predict(zh)
        need(np.all(foldidx[h]<0),"duplicate held rows")
        foldidx[h]=f
    need(np.isfinite(mu).all() and np.isfinite(pi).all() and np.isfinite(base).all() and (pi>0).all() and (foldidx>=0).all(),"bad OOF predictions")
    need(np.allclose(pi.sum(axis=1),1,atol=1e-12),"bad probabilities")
    pred=mu[np.arange(N),b]
    ps=pi[np.arange(N),b]; weights=1/ps
    pseudo=mu.copy(); pseudo[np.arange(N),b]+=(y-pred)*weights[:,None]
    ess=np.array([weights[b==k].sum()**2/np.square(weights[b==k]).sum() for k in range(4)])
    rawmean=np.stack([mean_axis(y[b==k]) for k in range(4)])
    plug=mean_axis(mu); aug=mean_axis(pseudo)
    base_mae=np.mean(abs(y-base),axis=0);dose_mae=np.mean(abs(y-pred),axis=0)
    contrast=aug[-1]-aug[0]
    fc=np.stack([mean_axis(pseudo[foldidx==f])[-1]-mean_axis(pseudo[foldidx==f])[0] for f in range(5)])
    gates={"propensity_min_ge_025":bool(np.min(pi)>=.025),"ess_each_ge_80":bool((ess>=80).all()),
           "ion_material_0015dec":bool(contrast[0]>=.0015),"ioff_nonalarming_le_01dec":bool(contrast[1]<=.01),
           "ion_mae_nonincrease":bool(dose_mae[0]<=base_mae[0]),"ioff_mae_nonincrease":bool(dose_mae[1]<=base_mae[1]),
           "ion_folds_positive_ge4":bool((fc[:,0]>0).sum()>=4)}
    return {"degree":degree,"ridge_alpha":alpha,"held_count":int(N),"propensity_min_per_band":num(pi.min(axis=0)),
            "propensity_max_per_band":num(pi.max(axis=0)),"ess_per_band":num(ess),
            "unadjusted_log10_means":num(rawmean),"standardized_plugin_log10_means":num(plug),
            "augmented_association_log10_means":num(aug),
            "unadjusted_high_minus_low":num(rawmean[-1]-rawmean[0]),"plugin_high_minus_low":num(plug[-1]-plug[0]),
            "augmented_high_minus_low":num(contrast),"high_vs_low_percent_ratio":num((10**contrast-1)*100),
            "geometry_only_oof_mae_log10":num(base_mae),"depth_aware_oof_mae_log10":num(dose_mae),
            "relative_oof_mae_change_pct":num((dose_mae/base_mae-1)*100),"augmentation_fold_contrasts_log10":num(fc),
            "ion_positive_folds":int((fc[:,0]>0).sum()),"gates":gates,
            "secondary_Rs_nonalarming":bool(contrast[2]<=0),
            "all_primary_pass":all(gates.values())}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("kit",type=Path);args=ap.parse_args()
    arms={}
    for p in ("n","p"):
        d=pd.read_csv(args.kit/"data"/f"wac_train_{p}.csv",usecols=["design_id","wac"]+GEO+["Ion","Ioff"]+CP)
        need(len(d)==800 and d.design_id.is_unique and not d[GEO].duplicated().any(),"source rows invalid")
        depth=d.wac.to_numpy()
        arms[p]={"band_counts":num(np.bincount(bands(depth),minlength=4)),
                 "max_abs_spearman_depth_geometry":float(max(abs(spearmanr(np.column_stack([d[GEO],depth])).statistic[-1,:-1]))),
                 "linear":fit(d,p,1,1),"quadratic":fit(d,p,2,10)}
    passed=all(arms[p][key]["all_primary_pass"] for p in arms for key in ("linear","quadratic"))
    out={"scope":"Provided observational WAC geometry-distribution coarse depth-band associations only. No causal treatment, policy regret, official context, score or simulated labels.","outcome_order":OUTCOME,"bands":[0,.25,.5,.75,1],
         "rows":1600,"folds_per_polarity":5,"all_primary_pass":passed,"status":"HOLD_ASSOCIATIVE_DIRECTION_ONLY" if passed else "STOP_MATERIAL_DIRECTION_GATE_FAIL","polarities":arms,"new_model_checkpoint_fits":0,"new_helper_calls":0}
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":main()
