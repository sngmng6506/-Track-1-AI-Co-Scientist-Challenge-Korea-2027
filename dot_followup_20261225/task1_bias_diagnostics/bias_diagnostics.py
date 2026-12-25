"""Task1 held fixed B/B_RBF error-family and CP oracle diagnosis; no model tuning."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
import latent_kernel as lk
r,c=lk.r,lk.c
FAMILIES={
    'IdVg_lowVd':np.arange(14),
    'IdVg_highVd':np.arange(14,28),
    'IdVd_halfVg':np.arange(29,36),
    'IdVd_fullVg':np.arange(37,44),
    'Cgg':np.arange(44,58),
}
BRANCH_WEIGHT={k:(1./3 if k=='Cgg' else 1./6) for k in FAMILIES}
CP_KEYS=['Vt0','dibl','n_minus_1','K','Rs','Cint','Cside']
SCORES=('IV','CV','composite','p95_Ioff')
MODELS=('B','B_RBF')
ANCHOR_KEYS=('dibl','n_minus_1','K','Rs')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):
    return {'mae':float(abs(v).mean()),'signed_mean':float(v.mean()),'p95_abs':float(np.quantile(abs(v),.95))}
def residual(f,y):
    lk.need(np.array_equal(f[:,[28,36]],np.zeros((len(f),2))),'nonzero zero endpoints')
    lk.need((y[:,r.IVD]>0).all() and (y[:,44:]>0).all(),'invalid truth')
    out=f-y
    out[:,r.IVD]/=y[:,r.IVD]
    out[:,44:]/=y[:,44:]
    return out
def family_stats(e):
    return {k:{**stats(e[:,ix]),'composite_contribution':float(np.abs(e[:,ix]).mean()/0.1*BRANCH_WEIGHT[k])}
            for k,ix in FAMILIES.items()}
def score(f,y):
    q=r.per_errors(y,f)
    s={k:float(v.mean()) for k,v in zip(SCORES[:3],q[:3])}
    s['p95_Ioff']=float(np.quantile(q[3],.95))
    return s
def curve_valid(f,cp,sh,W):
    lk.need(np.isfinite(cp).all(),'CP nonfinite')
    de=r.decode(cp,W,sh)
    lk.need(all(np.isfinite(de[k]).all() and (de[k]>0).all() for k in r.CP_KEYS),'CP invalid')
    lk.need((de['n']>=1).all() and (de['Vt0']>1e-9).all() and (de['Vt0']<2.).all(),'CP out of bounds')
    v=lk.compatibility(f)
    lk.need(all(i==0 for i in v['negative_increment_rows'].values()) and v['same_bias_endpoint_gt_1e_8_rows']==0,'curve incompatibility')
def oracle_diagnostic(cp,f,ztrue,y,W,sh):
    refscore=score(f,y); out={}
    def run(name,z,forced_anchor=False):
        rec={'status':'HOLD'}
        try:
            if forced_anchor:
                q,di=lk.invert_vt(z,W,sh,f[:,14]);rec['inversion']=di
                lk.need(q is not None and di['other6_bitwise_equal'],'inversion failure')
                z=q
            f1=r.forward(z,W,sh);curve_valid(f1,z,sh,W)
            s=score(f1,y)
            rec.update(status='COMPLETE',metrics=s,branch=family_stats(residual(f1,y)),
                       Ioff_change_abs_max=float(np.max(abs(f1[:,14]-f[:,14]))),
                       composite_reduction=float(refscore['composite']-s['composite']))
            if forced_anchor: lk.need(rec['Ioff_change_abs_max']<=1e-5,'predicted leakage not preserved')
        except ValueError as exc: rec.update(status='HOLD',reason=str(exc))
        out[name]=rec
    for j,k in enumerate(CP_KEYS):
        z=cp.copy();z[:,j]=ztrue[:,j]
        run(k,z)
        if k in ANCHOR_KEYS: run(k+'_preserve_predicted_Ioff',z.copy(),True)
    run('full_recovery_oracle',ztrue)
    return out
def grouped_oracle(cells,keys,arms):
    out={}
    for arm in arms:
        names=list(cells[keys[0]]['oracles'][arm])
        viewstats={}
        for name in names:
            records=[cells[k]['oracles'][arm][name] for k in keys]
            good=[j for j in records if j['status']=='COMPLETE']
            row={'complete_cells':len(good),'total_cells':len(records)}
            if len(good)==len(records):
                row['mean_metrics']={k:float(np.mean([j['metrics'][k] for j in good])) for k in SCORES}
                row['mean_composite_reduction']=float(np.mean([j['composite_reduction'] for j in good]))
                row['branch_contribution']={k:float(np.mean([j['branch'][k]['composite_contribution'] for j in good])) for k in FAMILIES}
                row['max_Ioff_change']=max(j['Ioff_change_abs_max'] for j in good)
            viewstats[name]=row
        out[arm]=viewstats
    return out
def main():
    archive_path=HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json';archive=json.loads(archive_path.read_text())
    out_cells={};cache={};viewpoint={};colnames=None;all_predicted=set()
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        lk.need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','dataset schema')
        if colnames is None:colnames=cols
        else:lk.need(colnames==cols,'schemas differ')
        masks={v:r.split(d,v) for v in lk.VIEWS[:3]}
        masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for label,h in masks.items():
            key=f'{p}_{label}';tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            lk.need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'holdout leak')
            all_predicted.update((p,str(i)) for i in te.design_id)
            arms,diag,err=lk.fit(tr,te,cols)
            lk.need(set(arms)==set(MODELS) and not err,'frozen model output failure')
            W=te.W.to_numpy();sh=r.shares(tr);y=te[cols].to_numpy(float)
            record={'train':len(tr),'held':len(te),'models':{},'oracles':{}}
            ztrue,recd=c.recover(te,cols)
            ftrue=r.forward(ztrue,W,sh)
            record['recovery_score']=score(ftrue,y)
            for arm,(cp,f) in arms.items():
                s=score(f,y);a=archive['cells'][key]['models'][arm]
                diff=max(abs(s[k]-a[k]) for k in SCORES);lk.need(diff<=1e-10,'archive fingerprint '+key)
                curve_valid(f,cp,sh,W)
                e=residual(f,y);famil=family_stats(e)
                lk.need(abs(sum(v['composite_contribution'] for v in famil.values())-s['composite'])<1e-12,'curve loss decomposition mismatch')
                zerr=cp-ztrue
                record['models'][arm]={'metrics':s,'archive_max_abs':diff,'branches':famil,
                                      'recovered_CP_log_coordinate_error':{k:stats(zerr[:,j]) for j,k in enumerate(CP_KEYS)}}
                cache[(key,arm)]=e
                viewpoint[(key,arm)]=zerr
                # Both arm diagnostics are kept; no oracle is a proposed model.
                record['oracles'][arm]=oracle_diagnostic(cp,f,ztrue,y,W,sh)
            out_cells[key]=record
            print(key,json.dumps({a:{k:v['mae'] for k,v in record['models'][a]['branches'].items()} for a in MODELS}),flush=True)
    keys=list(out_cells)
    def aggregate(ks):
        arms={}
        for arm in MODELS:
            es=[cache[(k,arm)]for k in ks];pool=np.concatenate(es)
            vb={}
            for fam,ix in FAMILIES.items():
                av=[out_cells[k]['models'][arm]['branches'][fam] for k in ks]
                vb[fam]={'equal_view':{metric:float(np.mean([j[metric]for j in av]))for metric in av[0]},
                         'pooled':stats(pool[:,ix]),
                         'view_p95_abs_range':[min(j['p95_abs']for j in av),max(j['p95_abs']for j in av)],
                         'normalized_worst_biases':sorted([{'bias':colnames[i],'equal_view_mae':float(np.mean([abs(e[:,i]).mean() for e in es])),
                                                          'pool_p95_abs':float(np.quantile(abs(pool[:,i]),.95)),
                                                          'equal_view_signed_mean':float(np.mean([e[:,i].mean() for e in es])),
                                                          'composite_contribution':float(np.mean([abs(e[:,i]).mean() for e in es])/.1*BRANCH_WEIGHT[fam]/len(ix))}
                                                         for i in ix],key=lambda x:x['equal_view_mae'],reverse=True)}
            cp_pool=np.concatenate([viewpoint[k,arm]for k in ks])
            cp_err={k:{'equal_view':{j:float(np.mean([out_cells[v]['models'][arm]['recovered_CP_log_coordinate_error'][k][j] for v in ks]))
                                     for j in ('mae','signed_mean','p95_abs')},'pooled':stats(cp_pool[:,i])}
                     for i,k in enumerate(CP_KEYS)}
            arms[arm]={'memberships':len(pool),'equal_view_composite':float(np.mean([out_cells[k]['models'][arm]['metrics']['composite']for k in ks])),
                       'branches':vb,'top_five_bias_points_by_composite_share':sorted([j for v in vb.values() for j in v['normalized_worst_biases']],key=lambda x:x['composite_contribution'],reverse=True)[:5],
                       'recovered_CP_error':cp_err}
        return arms
    groups={'all10':keys,'n':[k for k in keys if k.startswith('n_')],'p':[k for k in keys if k.startswith('p_')]}
    agg={g:{'models':aggregate(ks),'oracles':grouped_oracle(out_cells,ks,MODELS)}for g,ks in groups.items()}
    result={'scope':'reused Task1 held TRAIN views; observed supplied labels only; held extracted CPs are nondeployable oracle, not independent physical truth; no new model or circuit evaluation',
            'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),'archive_sha256':sha(archive_path),
            'archive_fingerprint_max_abs':max(m['archive_max_abs']for v in out_cells.values() for m in v['models'].values()),
            'unique_held_polarity_designs':len(all_predicted),'cells':out_cells,'aggregate':agg}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'equal_view':agg['all10']['models']['B_RBF']['equal_view_composite'],
                      'oracle_composite':{k:v.get('mean_metrics',{}).get('composite')for k,v in agg['all10']['oracles']['B_RBF'].items()}},allow_nan=False))
if __name__=='__main__':main()
