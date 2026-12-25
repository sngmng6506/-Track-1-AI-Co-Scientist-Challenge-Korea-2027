"""Independent fixed boundary-view explanation head vs train mean fractions, no nominal model."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge

HERE=Path(__file__).resolve().parent
PRIVATE=HERE.parent
ROOT=PRIVATE.parent
KIT=next((ROOT/'track1_in/extracted').iterdir())
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
BUDGETS={'R':['Rc','Rv','Rx'],'C':['Cgc','Cfr','Cis']}
MODELS=('fixed_mean','linear_ALR','quadratic_ALR')
PANELS=('Lg_Tis8','ksp_Tsp8')
PRIOR=PRIVATE/'task1_vt_offset_repro/aggregate.json'
PRIOR_SRC=PRIVATE/'task1_vt_offset_repro/vt_offset_repro.py'
PRIMARY_LOCK=PRIVATE/'nominal_composition_head_20261226/LOCK.md'
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def masks(d):
    # Exact existing formulas from vt_offset_repro.masks for only two chosen panels.
    low=lambda x,q:(x<=x.quantile(q)).to_numpy()
    high=lambda x,q:(x>=x.quantile(q)).to_numpy()
    corner={a+'Lg_'+b+'Tis':(low(d.Lg,.3) if a=='low' else high(d.Lg,.7))&(low(d.Tis,.3) if b=='low' else high(d.Tis,.7))for a in ('low','high')for b in ('low','high')}
    spacer={a+'_'+b:low(d[a],.2) if b=='low' else high(d[a],.8) for a in ('ksp','Tsp')for b in ('low','high')}
    return dict(zip(PANELS,(corner,spacer)))
def geom(d):
    need(list(d)==GEO,'held input must contain only geometry')
    out=d[GEO].to_numpy(float).copy()
    need(np.isfinite(out).all() and (out[:,[0,1,2,3,4,7]]>0).all(),'invalid log geom')
    out[:,[0,1,2,3,4,7]]=np.log(out[:,[0,1,2,3,4,7]])
    return out
def fraction(a):
    need(np.isfinite(a).all() and (a>0).all(),'invalid reported component labels')
    return a/a.sum(axis=1,keepdims=True)
def valid(pred):
    need(np.isfinite(pred).all() and (pred>0).all() and np.max(abs(pred.sum(axis=1)-1))<=1e-12,'invalid positive normalized fractions')
def softmax(a):
    a=np.c_[a,np.zeros((len(a),1))]
    a=np.exp(a-a.max(axis=1,keepdims=True))
    return a/a.sum(axis=1,keepdims=True)
def metrics_parts(y,pred):
    valid(y);valid(pred);need(y.shape==pred.shape and y.shape[1]==3,'fraction shape mismatch')
    ae=abs(y-pred)*100
    d=np.log(pred)-np.log(y)
    ad=np.linalg.norm(d-d.mean(axis=1,keepdims=True),axis=1)
    return ae,ad
def summarize(parts):
    ae=np.concatenate([p[0] for p in parts],axis=0)
    ad=np.concatenate([p[1] for p in parts],axis=0)
    return {'held_memberships':len(ae),'MAF_pp':float(ae.mean()),
            'per_component_MAF_pp':[float(v) for v in ae.mean(axis=0)],
            'p95_row_MAF_pp':float(np.quantile(ae.mean(axis=1),.95)),
            'mean_Aitchison_L2_CLR':float(ad.mean()),'invalid_count':0}
def support(x,y,xt,yt):
    # x,y raw log geometry; xt,yt train-standardized. No labels or filtering.
    outside=((y<x.min(axis=0))|(y>x.max(axis=0))).any(axis=1)
    d=cdist(xt,xt,'euclidean');np.fill_diagonal(d,np.inf)
    nn=d.min(axis=1);rad=float(np.quantile(nn,.90))
    h=cdist(yt,xt,'euclidean').min(axis=1)
    return {'held_any_log_geometry_axis_outside_train_minmax_count':int(outside.sum()),
            'held_any_log_geometry_axis_outside_train_minmax_fraction':float(outside.mean()),
            'train_LOO_NN_q90_standardized':rad,'held_NN_median_standardized':float(np.median(h)),
            'held_NN_above_train_q90_fraction':float(np.mean(h>rad))}
def main():
    need((HERE/'LOCK.md').exists() and PRIMARY_LOCK.exists() and not (HERE/'aggregate.json').exists(),'lock missing / refuse overwrite')
    old=json.loads(PRIOR.read_text());need(old['source_sha256']==sha(PRIOR_SRC),'prior masks source digest mismatch')
    data={};parts={};cells={};unions={}
    for p in 'np':
        path=KIT/'data'/f'device_train_{p}.csv'
        d=pd.read_csv(path,usecols=['design_id','type',*GEO])
        need(len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all(),'input rows')
        _=geom(d[GEO])
        ds={}
        for panel,views in masks(d).items():
            ds[panel]={};uu=[]
            for key,h0 in views.items():
                heldkeys=set(map(tuple,d.loc[h0,GEO].to_numpy()))
                h=np.array([tuple(x) in heldkeys for x in d[GEO].to_numpy()])
                tr=d.loc[~h];te=d.loc[h].sort_values('design_id')
                need(len(te)>=30 and set(tr.design_id).isdisjoint(te.design_id)
                     and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(set(map(tuple,te[GEO].to_numpy()))),'split leak/support')
                q=old['panels'][panel]['cells'][p+'_'+key]
                need((len(tr),len(te),len(te)-int(h0.sum()))==(q['train'],q['held'],q['group_added']),'prior split fingerprint mismatch')
                ds[panel][key]=(tr.index.to_numpy(),te.index.to_numpy());uu.append(h)
            unions.setdefault(panel,{})[p]={'memberships':sum(int(h.sum()) for h in uu),
                                           'unique_held_rows':int(np.logical_or.reduce(uu).sum())}
        data[p]=(d,ds)
    # Only after fixing all preexisting partitions, load the six reported
    # positive components. No electrical curves, test or CP labels beyond six.
    for p in 'np':
        d,ds=data[p]
        lbl=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id','type',*sum(BUDGETS.values(),[])])
        need(lbl[['design_id','type']].equals(d[['design_id','type']]),'label alignment')
        for b,cols in BUDGETS.items():valid(fraction(lbl[cols].to_numpy(float)))
        cells[p]={}
        for panel,views in ds.items():
            cells[p][panel]={}
            for key,(it,ih) in views.items():
                tr=d.loc[it,GEO];held=d.loc[ih,GEO]
                x=geom(tr);y=geom(held)
                s=StandardScaler().fit(x);xt=s.transform(x);yt=s.transform(y)
                sup=support(x,y,xt,yt)
                feat={}
                for deg,name in ((1,'linear_ALR'),(2,'quadratic_ALR')):
                    poly=PolynomialFeatures(degree=deg,include_bias=False).fit(xt)
                    t=poly.transform(xt);v=poly.transform(yt)
                    s2=StandardScaler().fit(t);feat[name]=(s2.transform(t),s2.transform(v))
                record={'train':len(it),'held':len(ih),'exact_prior_split_count_parity':True,'input_support':sup,'budgets':{}}
                for b,cols in BUDGETS.items():
                    train=lbl.loc[it,cols].to_numpy(float);test=lbl.loc[ih,cols].to_numpy(float)
                    trf=fraction(train);tef=fraction(test)
                    pred={'fixed_mean':np.repeat(trf.mean(axis=0,keepdims=True),len(test),axis=0)}
                    alr=np.log(train[:,:2]/train[:,2,None])
                    for name,(t,v) in feat.items():
                        head=Ridge(alpha=1.,fit_intercept=True).fit(t,alr)
                        pred[name]=softmax(head.predict(v))
                    rr={}
                    for name,f in pred.items():
                        z=metrics_parts(tef,f);parts[p,panel,key,b,name]=z;rr[name]=summarize([z])
                    base=rr['fixed_mean']['MAF_pp'];new=rr['quadratic_ALR']['MAF_pp'];need(base>0,'zero baseline MAF')
                    rr['quadratic_reduction_fraction_vs_fixed']=float(1-new/base)
                    rr['quadratic_noninferior_1p01_vs_fixed']=bool(new<=1.01*base)
                    record['budgets'][b]=rr
                cells[p][panel][key]=record
    pooled={};overall={};gates=[];view_gates=[]
    for p,ps in cells.items():
        pooled[p]={}
        for panel,vs in ps.items():
            pooled[p][panel]={}
            for b in BUDGETS:
                q={name:summarize([parts[p,panel,v,b,name] for v in vs]) for name in MODELS}
                base=q['fixed_mean']['MAF_pp'];new=q['quadratic_ALR']['MAF_pp']
                q['quadratic_reduction_fraction_vs_fixed']=float(1-new/base)
                q['quadratic_pass_20pct_reduction']=bool(new<=.8*base)
                gates.append(q['quadratic_pass_20pct_reduction'])
                view_gates.extend(r['budgets'][b]['quadratic_noninferior_1p01_vs_fixed'] for r in vs.values())
                pooled[p][panel][b]=q
        overall[p]={}
        for b in BUDGETS:
            q={name:summarize([parts[p,panel,v,b,name] for panel,vs in ps.items() for v in vs]) for name in MODELS}
            q['quadratic_reduction_fraction_vs_fixed']=float(1-q['quadratic_ALR']['MAF_pp']/q['fixed_mean']['MAF_pp'])
            overall[p][b]=q
    need(len(gates)==8 and len(view_gates)==32,'missing locked gates')
    need(sum(v['memberships'] for panel in unions.values() for v in panel.values())==2793,'held membership count mismatch')
    rank=[{'polarity':p,'panel':panel,'view':k,'budget':b,'reduction':v['quadratic_reduction_fraction_vs_fixed']}
          for p,ps in cells.items() for panel,vs in ps.items() for k,r in vs.items() for b,v in r['budgets'].items()]
    result={'scope':'explanation-only reported noisy CP fractions, existing nominal TRAIN boundary masks; no carrier refit, curve/circuit/physical/hidden score claim',
      'prior_source_sha256':sha(PRIOR_SRC),'primary_lock_sha256':sha(PRIMARY_LOCK),'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),
      'held_panel_union':unions,'held_memberships':2793,'exact_prior_split_counts_all16':True,
      'panel_polarity_budget_pooled':pooled,'all_boundary_combined_descriptive':overall,'cells':cells,
      'pool_20pct_reduction_pass_count':sum(gates),'pool_gate_count':len(gates),
      'view_1p01_noninferiority_pass_count':sum(view_gates),'view_gate_count':len(view_gates),
      'strict_boundary_robustness_pass':all(gates) and all(view_gates),
      'worst_view_quad_reduction':min(rank,key=lambda z:z['reduction']),
      'decision':'no nominal carrier change, no curve/FO3 effect tested. Explicitly noisy reported component fractions only.'}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    brief={'scope':result['scope'],'memberships':2793,
          'pooled':{p:{panel:{b:{name:v[name]['MAF_pp'] for name in MODELS}|{'quad_reduction':v['quadratic_reduction_fraction_vs_fixed']} for b,v in qq.items()} for panel,qq in pp.items()} for p,pp in pooled.items()},
          'view_gates_pass':sum(view_gates),'view_gate_count':32,'pooled_gate_pass':sum(gates),'pooled_gate_count':8,
          'worst_view':result['worst_view_quad_reduction'],'strict_pass':result['strict_boundary_robustness_pass'],
          'support_ranges':{panel:{k:[float(min(q['input_support'][k] for p in cells for q in cells[p][panel].values())),float(max(q['input_support'][k] for p in cells for q in cells[p][panel].values()))] for k in ('held_any_log_geometry_axis_outside_train_minmax_fraction','held_NN_above_train_q90_fraction')} for panel in PANELS}}
    (HERE/'compact.json').write_text(json.dumps(brief,indent=2,allow_nan=False)+'\n')
    print(json.dumps(brief,indent=2,allow_nan=False))
if __name__=='__main__':main()

