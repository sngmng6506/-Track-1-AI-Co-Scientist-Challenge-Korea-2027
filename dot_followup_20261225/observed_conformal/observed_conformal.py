"""Observed nominal device split-conformal screen, fixed model recipes."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
from latent_kernel import fit,compatibility,r,MODELS,need
import numpy as np,pandas as pd
from mbcfet_kit.compact import process_ok
SAL='ASK2027-observed-conformal-v1:'
LEVELS=(90,95,99)
CAPS=(3,6)
MODES=('uncalibrated','90','95','99')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def scalar(a,b):return a/b if b else None
def counts(y,u,t,keep):
    sy=(y<=t)&keep;ad=(u<=t)&keep
    c=dict(total=int(keep.sum()),true_safe=int(sy.sum()),true_unsafe=int(keep.sum()-sy.sum()),admitted_safe=int((ad&sy).sum()),admitted_unsafe=int((ad&~sy).sum()),
           abstained_safe=int((~ad&sy).sum()),abstained_unsafe=int((keep&~ad&~sy).sum()),covered=int(((y<=u)&keep).sum()))
    assert c['admitted_safe']+c['abstained_safe']==c['true_safe']
    assert c['admitted_unsafe']+c['abstained_unsafe']==c['true_unsafe']
    return c
def augment(c):
    v=dict(c);T=v['total'];A=v['admitted_safe']+v['admitted_unsafe'];F=T-A; S=v['true_safe'];U=v['true_unsafe']
    v.update(admitted=A,abstained=F,coverage=scalar(v['covered'],T),admission_fraction=scalar(A,T),abstention_fraction=scalar(F,T),
        unsafe_admitted_fraction_all=scalar(v['admitted_unsafe'],T),unsafe_among_admitted=scalar(v['admitted_unsafe'],A),
        unsafe_admitted_fraction_of_unsafe=scalar(v['admitted_unsafe'],U),unsafe_rejected_fraction_of_unsafe=scalar(v['abstained_unsafe'],U),
        safe_retention=scalar(v['admitted_safe'],S))
    return v
def main():
    result={};raw={}
    for typ in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{typ}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and not d.duplicated(r.GEO).any() and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','input contract')
        keys=np.array([hashlib.sha256((SAL+typ+':'+str(v)).encode()).hexdigest() for v in d.design_id])
        need(len(set(keys))==1200,'hash ties');order=np.lexsort((d.design_id.astype(str).to_numpy(),keys))
        tr=d.iloc[order[:720]].copy();cal=d.iloc[order[720:960]].copy();te=d.iloc[order[960:]].copy()
        gs=[set(map(tuple,z[r.GEO].to_numpy())) for z in (tr,cal,te)]
        ids=[set(z.design_id) for z in (tr,cal,te)]
        need(all(not gs[i]&gs[j] and not ids[i]&ids[j] for i,j in [(0,1),(0,2),(1,2)]),'split leak')
        predin=pd.concat([cal[r.GEO+['design_id']],te[r.GEO+['design_id']]],ignore_index=True)
        arms,diag,err=fit(tr,predin,cols);need(len(arms)==2 and not err,'invalid arms '+str(err))
        ycal=cal[cols[14]].to_numpy(float);yt=te[cols[14]].to_numpy(float);need(np.isfinite(ycal).all() and np.isfinite(yt).all(),'bad target')
        # Observed curve is the sole target; raw Ioff is an independently supplied
        # descriptive consistency cross-check, never used to fit/calibrate.
        check=float(np.max(np.abs(np.log10(pd.concat([cal,te]).Ioff.to_numpy())-np.r_[ycal,yt])))
        keep={'all':np.ones(len(te),bool),'process_legal':process_ok({k:te[k].to_numpy() for k in r.GEO})}
        res={'train_rows':len(tr),'cal_rows':len(cal),'test_rows':len(te),'cal_test_curve_vs_reported_raw_Ioff_max_abs_log':check,'diag':diag,'models':{}}
        for arm,(_,f) in arms.items():
            comp=compatibility(f);need(all(v==0 for v in comp['negative_increment_rows'].values()) and comp['same_bias_endpoint_gt_1e_8_rows']==0,'physical curve compatibility')
            pc=f[:240,14];pt=f[240:,14];e=ycal-pc
            u={'uncalibrated':pt};quant={}
            for lev in LEVELS:
                # integer-safe ceil((m+1)*lev/100)
                rank=((len(e)+1)*lev+99)//100;need(1<=rank<=len(e),'order rank')
                q=float(np.sort(e)[rank-1]);u[str(lev)]=pt+q
                quant[str(lev)]={'order_rank':rank,'cal_signed_log_residual_quantile':q,'multiplicative_factor':float(10**q),'cal_covered':int((e<=q).sum())}
            need(all(np.isfinite(v).all() for v in u.values()),'invalid upper endpoint')
            ss={'nominal_test_logIoff_MAE':float(np.mean(np.abs(yt-pt))),'nominal_test_p95_abs_logIoff':float(np.quantile(np.abs(yt-pt),.95)),
                'quantiles':quant,'compatibility_cal_test':comp,'screens':{}}
            for subset,k in keep.items():
                ss['screens'][subset]={}
                for mode,z in u.items():
                    ss['screens'][subset][mode]={}
                    for cap in CAPS:
                        c=counts(yt,z,np.log10(cap*1e-9),k);raw[(typ,arm,subset,mode,cap)]=c
                        ss['screens'][subset][mode][str(cap)]=augment(c)
            # Monotone nesting among conformal levels and sample coverage.
            for subset in keep:
                for cap in CAPS:
                    z=[ss['screens'][subset][str(l)][str(cap)] for l in LEVELS]
                    need(all(a['admitted']>=b['admitted'] and a['covered']<=b['covered'] for a,b in zip(z,z[1:])),'nested screens')
            res['models'][arm]=ss
        result[typ]=res
        print(typ,json.dumps({m:result[typ]['models'][m]['quantiles'] for m in MODELS}),flush=True)
    pooled={}
    for m in MODELS:
        pooled[m]={}
        for s in ('all','process_legal'):
            pooled[m][s]={}
            for mo in MODES:
                pooled[m][s][mo]={}
                for cap in CAPS:
                    a,b=[raw[(p,m,s,mo,cap)] for p in 'np']
                    z=augment({k:a[k]+b[k] for k in a})
                    pooled[m][s][mo][str(cap)]=z
    out=dict(scope='fixed 720/240/240 TRAIN-only retrospective split per polarity; marginal empirical screen only',
             lock_sha256=sha(HERE/'LOCK.md'),source_sha256=sha(Path(__file__)),frozen_model_source_sha256=sha(HERE.parent/'latent_kernel'/'latent_kernel.py'),per_polarity=result,pooled=pooled)
    (HERE/'observed_conformal_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(pooled,allow_nan=False),flush=True)
if __name__=='__main__':main()
