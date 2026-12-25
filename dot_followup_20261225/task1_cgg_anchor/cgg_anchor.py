"""Fixed Cgg endpoint projection on Task1 development views, no hidden data."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys, json, hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
import latent_kernel as lk
r=lk.r
from mbcfet_kit.compact import PHIT,VDD,VG_GRID
ARMS=('B','B_RBF')
def need(cond,msg): 
    if not bool(cond):raise ValueError(msg)
def endpoint_head(tr,te,cols):
    assert len(cols)==58 and cols[44]=='Cgg_vd0_vg0.00' and cols[57]=='Cgg_vd0_vg0.65' and VG_GRID[0]==0 and np.isclose(VG_GRID[-1],VDD)
    X=r.feature_raw(tr);h=r.feature_raw(te);s=StandardScaler().fit(X);x=s.transform(X);xh=s.transform(h)
    p=PolynomialFeatures(3,include_bias=False).fit(x);f=p.transform(x);fh=p.transform(xh);sp=StandardScaler().fit(f)
    y=tr[[cols[44],cols[57]]].to_numpy(float);need(np.all(y>0) and np.isfinite(y).all(),'train endpoints invalid')
    sy=StandardScaler().fit(np.log(y));m=Ridge(alpha=.1).fit(sp.transform(f),sy.transform(np.log(y)));t=sy.inverse_transform(m.predict(sp.transform(fh)))
    out=np.exp(t);need(np.isfinite(out).all() and np.all(out>0),'held endpoints invalid')
    return out
def projection(z,ep,W,sh):
    cp=r.decode(z,W,sh);vt=cp['Vt0'];n=cp['n'];f0=.15+.85*expit(-vt/(n*PHIT));f1=.15+.85*expit((VDD-vt)/(n*PHIT))
    delta=f1-f0;need(np.isfinite(delta).all() and np.all(delta>0),'nonpositive inversion denominator')
    cint=(ep[:,1]-ep[:,0])/delta;cside=(ep[:,0]-f0*cint)/2
    diag={'rows':len(z),'nonpositive_Cint':int(np.sum(cint<=0)),'nonpositive_Cside':int(np.sum(cside<=0)),'nonfinite_components':int(np.sum(~np.isfinite(cint)|~np.isfinite(cside))),
          'minimum_f_delta':float(np.min(delta))}
    if not np.isfinite(cint).all() or not np.isfinite(cside).all() or not np.all(cint>0) or not np.all(cside>0):
        return None,None,diag
    zp=z.copy();zp[:,5]=np.log(cint);zp[:,6]=np.log(cside)
    need(np.array_equal(zp[:,:5],z[:,:5]),'changed non-capacitance CP')
    cp=r.decode(zp,W,sh)
    need(all(np.isfinite(cp[k]).all() and np.all(cp[k]>0) for k in r.CP_KEYS) and np.all(cp['n']>=1) and np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2)),'invalid CP')
    f=r.forward(zp,W,sh)
    closure=np.abs(f[:,[44,57]]/ep-1);diag['max_relative_endpoint_closure']=float(closure.max());need(closure.max()<=1e-10,'closure')
    return zp,f,diag
def compare(parent,child,fp,fc):
    a=parent['compatibility'];b=child['compatibility']
    return dict(IV_exact=bool(np.array_equal(fp[:,:44],fc[:,:44]) and parent['IV']==child['IV']),
                leakage_exact=bool(parent['p95_Ioff']==child['p95_Ioff'] and parent['p95_Ioff_optimism']==child['p95_Ioff_optimism']),
                frontier_exact=bool(parent['frontier']==child['frontier']),
                CV_5pct_better=bool(child['CV']<=.95*parent['CV']),
                zero_invalid=b['invalid']==0,
                physical_compatibility=bool(all(v<=a['negative_increment_rows'][k] for k,v in b['negative_increment_rows'].items()) and b['same_bias_endpoint_gt_1e_8_rows']==0))
def extra(truth,f):
    re=abs(f[:,44:]/truth[:,44:]-1)
    return {'Cgg_MARE_each_bias':re.mean(0).tolist(),'Cgg_rel_p95_mean_row':float(np.quantile(re.mean(1),.95)),
            'Cgg_endpoint_MARE':float(re[:,[0,13]].mean()),'Cgg_interior_MARE':float(re[:,1:13].mean())}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archived=json.loads((HERE.parent/'latent_kernel/latent_kernel_aggregate.json').read_text());cells={};qq={};extras={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58,'schema')
        masks={v:r.split(d,v) for v in lk.VIEWS[:3]};masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for view,h in masks.items():
            name=p+'_'+view;tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'held leak')
            base,di,err=lk.fit(tr,te,cols);need(set(base)==set(ARMS) and not err,'frozen model error')
            rec={'train':len(tr),'held':len(te),'models':{},'diagnostics':{},'errors':{},'gates':{},'fingerprint':{}}
            sh=r.shares(tr);ep=endpoint_head(tr,te,cols);truth=te[cols].to_numpy(float)
            for arm,(z,f) in base.items():
                m,qr=lk.summarize(tr,te,cols,f);old=archived['cells'][name]['models'][arm]
                fp=max(abs(m[k]-old[k]) for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism'));need(fp<=1e-10,'fingerprint '+arm+':'+name)
                rec['fingerprint'][arm]=fp;rec['models'][arm]=m;qq[(name,arm)]=qr;ex=extra(truth,f);extras[(name,arm)]=ex;rec['models'][arm].update(ex)
                alias=arm+'_CGG'
                try:
                    zz,ff,diag=projection(z,ep,te.W.to_numpy(),sh);rec['diagnostics'][alias]=diag
                    need(zz is not None,'invalid projection')
                    child,q=lk.summarize(tr,te,cols,ff)
                    rec['models'][alias]=child;qq[(name,alias)]=q;ex=extra(truth,ff);extras[(name,alias)]=ex;child.update(ex)
                    rec['gates'][alias]=compare(m,child,f,ff)
                except ValueError as e:
                    rec['errors'][alias]=str(e);rec['gates'][alias]={'complete':False}
            cells[name]=rec
            print(name,json.dumps({'held':len(te),'errors':rec['errors'],'gates':rec['gates'],'CV':{k:v['CV'] for k,v in rec['models'].items()}},allow_nan=False),flush=True)
    report={}
    for arm in ARMS:
        alias=arm+'_CGG';complete=all(alias in v['models'] for v in cells.values())
        if not complete:report[alias]={'complete':False};continue
        for g,keys in {'all10':list(cells),'original6':[k for k in cells if k.split('_')[1] in lk.VIEWS[:3]],'Vth4':[k for k in cells if k.split('_')[1] not in lk.VIEWS[:3]]}.items():
            rr={m:lk.pooled(cells,keys,qq,m) for m in (arm,alias)}
            for m in rr:
                rr[m]['equal_view_Cgg_MARE_each_bias']=np.mean([extras[(k,m)]['Cgg_MARE_each_bias'] for k in keys],axis=0).tolist()
                for metric in ('Cgg_endpoint_MARE','Cgg_interior_MARE','Cgg_rel_p95_mean_row'):
                    rr[m]['equal_view_'+metric]=float(np.mean([extras[(k,m)][metric] for k in keys]))
            rr['gate_pass_cells']=sum(all(cells[k]['gates'][alias].values()) for k in keys)
            rr['gate_passes']=sum(sum(cells[k]['gates'][alias].values()) for k in keys)
            rr['gate_total']=sum(len(cells[k]['gates'][alias]) for k in keys)
            report.setdefault(alias,{})[g]=rr
    out={'scope':'reused TRAIN views, endpoint hypothesis only; no hidden data, no circuit optimization, no adoption','source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),
         'base_source_sha256':sha(HERE.parent/'latent_kernel'/'latent_kernel.py'),'cells':cells,'aggregate':report,
         'all_gates_pass':all(all(all(g.values()) for g in v['gates'].values()) for v in cells.values())}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({a:{g:{m:v[m]['equal_view_curve'] for m in (a,a.removesuffix('_CGG'))} if isinstance(v,dict) and a in v else v for g,v in rr.items()} for a,rr in report.items()},allow_nan=False),flush=True)
if __name__=='__main__':main()
