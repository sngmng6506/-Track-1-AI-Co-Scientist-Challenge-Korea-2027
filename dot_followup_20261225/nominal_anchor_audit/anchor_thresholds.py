"""Observed nominal CP-anchor audit; no predictive model learning or tuning."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/x) for x in ('recovered','pilot')]
import root_pilot as r,cubic_pilot as c
from mbcfet_kit.compact import CP_KEYS,finalize,idvg,idvd,cvg,ids,VDD
CAPS=(3e-9,6e-9);BANDS=(.05,.1)
POS=np.r_[29:36,37:58]
def need(flag,msg):
    if not bool(flag):raise RuntimeError(msg)
def forward(cp):
    f=np.concatenate([np.log10(idvg(cp,.05)),np.log10(idvg(cp,VDD)),idvd(cp,VDD/2),idvd(cp,VDD),cvg(cp)],axis=1)
    need(np.isfinite(f).all() and np.all(f[:,[28,36]]==0.) and np.all(f[:,POS]>0),'invalid curve contract')
    return f
def rate(n,d):return float(n/d) if d else None
def signed_diag(y,f):
    residual=y[:,14]-f[:,14]
    absr=np.abs(residual);opt=np.maximum(0.,residual)
    return {'mean_signed_decades':float(residual.mean()),'underestimate_fraction':float((residual>0).mean()),
        'mean_positive_optimism_decades':float(opt.mean()),
        'abs_log_error':{str(q):float(np.quantile(absr,q)) for q in (.5,.9,.95,.99,1.)},
        'optimism_log_error':{str(q):float(np.quantile(opt,q)) for q in (.5,.9,.95,.99,1.)},
        'signed_log_residual_quantiles':{str(q):float(np.quantile(residual,q)) for q in (0.,.01,.05,.5,.95,.99,1.)},
        'empirical_one_sided_factors':{str(q):float(10.**np.quantile(opt,q)) for q in (.95,.99,1.)},
        'empirical_symmetric_factors':{str(q):float(10.**np.quantile(absr,q)) for q in (.95,.99,1.)}}
def confusion(truth,pred,cap,mask):
    t=truth[mask];p=pred[mask];n=len(t);ts=t<=np.log10(cap);ps=p<=np.log10(cap)
    tp=int(np.sum(ts&ps));tn=int(np.sum(~ts&~ps));fp=int(np.sum(~ts&ps));fn=int(np.sum(ts&~ps))
    wrong=(~ts)&ps;over=10.**(t[wrong]-np.log10(cap));under=10.**(t[wrong]-p[wrong])
    need(tp+tn+fp+fn==n,'confusion count mismatch')
    return {'rows':n,'observed_safe':tp+fn,'predicted_safe':tp+fp,'safe_correct':tp,'unsafe_correct':tn,
        'false_safe':fp,'false_reject':fn,'false_safe_fraction_all':rate(fp,n),
        'false_safe_fraction_predicted_safe':rate(fp,tp+fp),'false_reject_fraction_observed_safe':rate(fn,tp+fn),
        'false_safe_truth_over_cap_median':float(np.median(over)) if fp else None,
        'false_safe_truth_over_cap_max':float(over.max()) if fp else None,
        'false_safe_truth_over_pred_median':float(np.median(under)) if fp else None,
        'false_safe_truth_over_pred_max':float(under.max()) if fp else None}
def summarize(y,f):
    q=r.per_errors(y,f)
    a={'rows':len(y),'IV':float(q[0].mean()),'CV':float(q[1].mean()),'composite':float(q[2].mean()),
       'iV_components':{'logId_MAE_decades':float(np.mean(np.abs(f[:,:28]-y[:,:28]))),
                      'IdVd_MARE':float(np.mean(np.abs((f[:,r.IVD]-y[:,r.IVD])/y[:,r.IVD]))),
                      'logIon_MAE_decades':float(np.mean(np.abs(f[:,27]-y[:,27])))},
       'leakage':signed_diag(y,f),'thresholds':{}}
    t=y[:,14];p=f[:,14]
    for cap in CAPS:
        key=str(int(cap*1e9))+'nA'
        a['thresholds'][key]={'all':confusion(t,p,cap,np.ones(len(t),bool))}
        for band in BANDS:
            mask=np.abs(t-np.log10(cap))<=band
            a['thresholds'][key][f'within_{band:.2f}_decades_observed']=confusion(t,p,cap,mask)
    return a
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'aggregate.json');args=p.parse_args()
    result={'scope':'observed nominal TRAIN rows only; no fit/generalization/circuit p99/hidden scores',
            'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'polarity':{},'pooled':{}}
    yall=[];fall={'provided_CP':[],'recovered_CP':[]}
    for pol in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{pol}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','train contract')
        y=d[cols].to_numpy(float);need(np.isfinite(y).all() and np.all(y[:,[28,36]]==0.) and np.all(y[:,POS]>0),'observed curve invalid')
        cp=finalize({k:d[k].to_numpy(float) for k in CP_KEYS},d.W.to_numpy(float))
        need(all(np.isfinite(cp[k]).all() and np.all(cp[k]>0) for k in CP_KEYS) and np.all(cp['n']>=1),'supplied invalid CP')
        direct=forward(cp)
        sh=r.shares(d);raw_shared=r.forward(r.rawz(d),d.W.to_numpy(),sh)
        raw_q=r.per_errors(y,raw_shared);direct_q=r.per_errors(y,direct)
        raw_shared_diff={'log_max_abs':float(np.max(abs(direct[:,:28]-raw_shared[:,:28]))),
                         'positive_max_relative':float(np.max(abs(direct[:,POS]-raw_shared[:,POS])/direct[:,POS])),
                         'IV_mean':float(raw_q[0].mean()),'CV_mean':float(raw_q[1].mean())}
        need(max(abs(float(a.mean()-b.mean())) for a,b in zip(raw_q[:3],direct_q[:3]))<1e-10,'raw direct vs shared extraction fingerprint mismatch')
        z,diag=c.recover(d,cols);rec=r.forward(z,d.W.to_numpy(),sh)
        scalar_abs=np.abs(np.log10(d.Ioff.to_numpy())-y[:,14])
        ion_scalar_abs=np.abs(np.log10(d.Ion.to_numpy())-y[:,27])
        scalar={'Ioff_log_abs_max':float(scalar_abs.max()),'Ion_log_abs_max':float(ion_scalar_abs.max()),
            'threshold_mismatch_counts':{str(int(k*1e9))+'nA':int(np.sum((d.Ioff.to_numpy()<=k)!=(y[:,14]<=np.log10(k)))) for k in CAPS}}
        rec_cp=r.decode(z,d.W.to_numpy(),sh)
        need(all(np.isfinite(rec_cp[k]).all() and np.all(rec_cp[k]>0) for k in CP_KEYS) and np.all(rec_cp['n']>1),'recovered invalid CP')
        result['polarity'][pol]={'scalar_endpoint_consistency':scalar,'raw_shared_fingerprint':raw_shared_diff,
                                    'recovery_diagnostic':diag,'provided_CP':summarize(y,direct),'recovered_CP':summarize(y,rec)}
        yall.append(y);fall['provided_CP'].append(direct);fall['recovered_CP'].append(rec)
    y=np.concatenate(yall)
    for arm,fs in fall.items():result['pooled'][arm]=summarize(y,np.concatenate(fs))
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result['pooled'],indent=2))
if __name__=='__main__':main()
