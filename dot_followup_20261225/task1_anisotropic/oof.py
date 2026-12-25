"""Fixed anisotropic recipe on all previous OOF masks; not fresh independent data."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'task1_oof'))
from task1_oof import errors,metrics
from anisotropic import fit,r,need,NAMES
def compare(a,b):
    gg={k:bool(b[k]<=1.05*a[k])for k in ('IdVg_decade','IdVd_relative','Cgg_relative')}
    gg['p95_reduction']=b['p95_Ioff']<=.95*a['p95_Ioff'];gg['optimism']=b['p95_Ioff_optimism']<=a['p95_Ioff_optimism']+1e-12
    for v in a['thresholds']:gg['false_safe_'+v]=b['thresholds'][v]['false_safe']<=a['thresholds'][v]['false_safe']
    gg['physical']=not b['compatibility']['invalid'] and not any(b['compatibility']['negative_increment_rows'].values()) and not b['compatibility']['same_bias_endpoint_gt_1e_8_rows']
    return gg
def main():
    old=json.loads((HERE.parent/'task1_oof'/'aggregate.json').read_text())['cells'];cells={};pools={k:[]for k in NAMES};ys=[]
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and not d[r.GEO].duplicated().any(),'schema or groups')
        order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
        folds=np.empty(len(d),int);folds[order]=np.arange(len(d))%5;need(np.array_equal(np.bincount(folds),np.full(5,240)))
        for j in range(5):
            h=folds==j;tr=d.loc[~h];te=d.loc[h];need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'leak')
            arms,diag,err=fit(tr,te,cols);need(set(arms)==set(NAMES) and not err,'physical fit failed')
            need(all(np.array_equal(arms[k][0][:,1:],arms['B'][0][:,1:])for k in NAMES),'six CP mismatch')
            y=te[cols].to_numpy(float);ys.append(y);m={};finger={}
            key=p+'_'+str(j)
            for arm,(_,z) in arms.items():
                q=errors(y,z);pools[arm].append((z,q));m[arm]=metrics(y,z,q)
                if arm!='B_RBF_aniso':
                    a=old[key]['metrics'][arm];b=m[arm]
                    need(a['thresholds']==b['thresholds'] and a['compatibility']==b['compatibility'],'archive counts mismatch')
                    finger[arm]=max(abs(b[k]-a[k])for k in ('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff','p95_Ioff_optimism','illustrative_linear_score'))
                    need(finger[arm]<=1e-10,'OOF archive mismatch')
            g={'iso_vs_B':compare(m['B'],m['B_RBF']),'aniso_vs_B':compare(m['B'],m['B_RBF_aniso']),'aniso_vs_iso':compare(m['B_RBF'],m['B_RBF_aniso'])}
            cells[key]={'train':len(tr),'held':len(te),'metrics':m,'gates':g,'fingerprint_max_abs':finger}
            print(key,json.dumps({k:v['illustrative_linear_score'] for k,v in m.items()}),json.dumps(g),flush=True)
    y=np.concatenate(ys);need(len(y)==2400);agg={k:metrics(y,np.concatenate([x[0]for x in arr]),np.concatenate([x[1]for x in arr]))for k,arr in pools.items()}
    counts={}
    for a in ('iso_vs_B','aniso_vs_B','aniso_vs_iso'):
        g=[v['gates'][a] for v in cells.values()]
        counts[a]={'passed':sum(sum(x.values())for x in g),'total':sum(len(x)for x in g),'cells_all_pass':sum(all(x.values())for x in g)}
    out={'scope':'fixed subsequent 5-fold full reused TRAIN population, 2,400 supplied simulator labels only, no actual score or adoption','rows':len(y),'cells':cells,'aggregate':agg,'gate_counts':counts,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'OOF_LOCK.md').read_bytes()).hexdigest()}
    (HERE/'oof_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('SUMMARY',json.dumps({'aggregate':agg,'gate_counts':counts},allow_nan=False),flush=True)
if __name__=='__main__':main()
