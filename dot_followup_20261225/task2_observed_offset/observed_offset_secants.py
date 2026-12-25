"""Prespecified offset-model replay of exact prior observed confounded secants."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE.parent/'delivery'),str(HERE.parent/'task1_vt_offset_repro'),str(HERE.parent/'pilot')]
import task2_observed_secants as old
from vt_offset_repro import predictions,ARMS,metric_diff,r
KEYS=('logIoff','logIeff_proxy')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def archive():
    t=(HERE.parent/'decision_followup/task2_secants_aggregate.log').read_text()
    return json.loads(t[t.index('\n{')+1:])
def prepare(ref):
    frozen={};hash=hashlib.sha256()
    need={'n':177,'p':198}
    for p in 'np':
        d=pd.read_csv(old.KIT/'data'/f'device_train_{p}.csv',usecols=old.MIN_COLS).sort_values('design_id').reset_index(drop=True)
        assert len(d)==1200 and d.design_id.is_unique and not d[old.GEO].duplicated().any()
        pairs=[old.match(d,s)for s in old.steps]+[old.match(d,next(s for s in old.steps if s['knob']=='Tsh'),True)]
        entries=[x for x in ref['cells']if x['polarity']==p];assert len(entries)==len(pairs)==8
        for (a,b,i),q in zip(pairs,entries):
            for k,v in i.items():
                if k=='status' and i['qualified']:assert q[k]=='COMPLETE'
                else:assert q[k]==v,(p,k,q[k],v)
            hash.update(np.ascontiguousarray(np.column_stack([a,b]),dtype='<i8').tobytes())
        held=np.unique(np.concatenate([np.r_[a,b]for a,b,i in pairs if i['qualified']]))
        assert len(held)==need[p]
        frozen[p]=(d,pairs,held,entries)
    sig=hash.hexdigest();p=HERE/'PAIR_LOCK.sha256'
    if p.exists():assert p.read_text().strip()==sig
    else:p.write_text(sig+'\n')
    return frozen,sig
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    prior=archive();frozen,sig=prepare(prior);print('PAIR_LOCKED',sig,flush=True)
    results=[];arr={a:{k:[]for k in KEYS}for a in ARMS};fp_old=0.;fp_B=0.;train_stats={}
    for pol,(geo,pairs,held,ref) in frozen.items():
        d=pd.read_csv(old.KIT/'data'/f'device_train_{pol}.csv').sort_values('design_id').reset_index(drop=True)
        assert geo.equals(d[geo.columns]);cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58
        tr=d.drop(index=held);te=d.iloc[held].copy();hx=te[old.GEO].copy()
        assert list(hx.columns)==r.GEO and set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,hx.to_numpy())))
        legacy,_=old.fit(tr,hx,cols);pred,err=predictions(tr,hx,cols);assert set(pred)==set(ARMS) and not err
        truth=old.currents(te[cols].to_numpy(),cols);curr={a:old.currents(v[1],cols)for a,v in pred.items()}
        legacyc={a:old.currents(v,cols)for a,v in legacy.items()}
        train_stats[pol]={'train_rows':len(tr),'held_unique':len(te)}
        for (a,b,i),q in zip(pairs,ref):
            rec=dict(polarity=pol,**i)
            if i['qualified']:
                aa=np.searchsorted(held,a);bb=np.searchsorted(held,b);assert np.array_equal(held[aa],a) and np.array_equal(held[bb],b)
                for arm,c in legacyc.items():
                    v=old.assess(truth,c,aa,bb);delta=metric_diff(v,q['results'][arm]);assert delta<=1e-10;fp_old=max(fp_old,delta)
                bbnew=old.assess(truth,curr['B'],aa,bb);delta=metric_diff(bbnew,q['results']['B']);assert delta<=1e-10;fp_B=max(fp_B,delta)
                rec['status']='COMPLETE';rec['results']={arm:old.assess(truth,c,aa,bb)for arm,c in curr.items()}
                yy=truth[bb]-truth[aa]
                for arm,c in curr.items():
                    hh=c[bb]-c[aa]
                    for k,j in zip(KEYS,range(2)):arr[arm][k].append(np.abs(hh[:,j]-yy[:,j]))
            results.append(rec)
    qual=[v for v in results if v['status']=='COMPLETE'];assert len(qual)==13 and len(results)==16 and sum(v['disjoint_pairs']for v in qual)==206
    summary={}
    for k in KEYS:
        summary[k]={}
        for a in ARMS:
            rs=[v['results'][a][k]for v in qual];v=np.concatenate(arr[a][k]);summary[k][a]={'equalcell_MAE':float(np.mean([r['MAE_delta']for r in rs])),'membership_pooled_MAE':float(v.mean()),'membership_p95_abs_error':float(np.quantile(v,.95)),'sign_match_n':sum(z['sign_match_n']for z in rs),'sign_denom':sum(z['n']for z in rs)}
    paired={};gates={}
    for a in ('B','B_RBF'):
        paired[a]={};gates[a]={}
        for k in KEYS:
            d=np.concatenate(arr[a][k])-np.concatenate(arr['offset_RBF'][k]);x=summary[k]['offset_RBF'];b=summary[k][a];paired[a][k]={'improved_memberships':int((d>0).sum()),'equal_memberships':int((d==0).sum()),'worsened_memberships':int((d<0).sum()),'lower_MAE_cells':sum(v['results']['offset_RBF'][k]['MAE_delta']<v['results'][a][k]['MAE_delta']for v in qual)}
            gates[a][k]={'equal_cell_MAE_10pct_lower':x['equalcell_MAE']<=.9*b['equalcell_MAE'],'all_cell_MAE_le_1p05_baseline':all(v['results']['offset_RBF'][k]['MAE_delta']<=1.05*v['results'][a][k]['MAE_delta']for v in qual),'all_cell_sign_nonloss':all(v['results']['offset_RBF'][k]['sign_match_n']>=v['results'][a][k]['sign_match_n']for v in qual),'pooled_sign_nonloss':x['sign_match_n']>=b['sign_match_n']}
    out={'scope':'Historical fixed observed device-data geometry-confounded finite secants; proxy drive not actual iso-leak FO3 or score','source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'pair_sha256':sig,'legacy_archive_metric_max_abs_diff':fp_old,'new_B_archive_metric_max_abs_diff':fp_B,'qualified_cells':13,'total_cells':16,'memberships':206,'fit_counts':train_stats,'summary':summary,'paired':paired,'gates':gates,'cells':results}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'summary':summary,'paired':paired,'gates':gates},indent=2))
if __name__=='__main__':main()
