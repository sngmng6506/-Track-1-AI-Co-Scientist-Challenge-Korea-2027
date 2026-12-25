import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd, warnings,tempfile,shutil,importlib.util
P=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(P/'task1_oof'),str(P/'baseline_compare')]
from task1_oof import r,fit,compatibility
from compactnet_matched import official_curves
old=json.loads((P/'task1_oof/aggregate.json').read_text())
oldnet=json.loads((P/'task1_oof/compactnet_aggregate.json').read_text())
assert hashlib.sha256((P/'task1_oof/task1_oof.py').read_bytes()).hexdigest()==old['source_sha256']
assert hashlib.sha256((P/'task1_oof/LOCK.md').read_bytes()).hexdigest()==old['lock_sha256']
assert hashlib.sha256((r.KIT/'baseline'/'common.py').read_bytes()).hexdigest()==oldnet['source_sha256']
def independent(y,z,cols):
    gr1=np.array([c.startswith('logId_')for c in cols])
    gr2=np.array([c.startswith('Id_')and '_vd0.000' not in c for c in cols])
    gr3=np.array([c.startswith('Cgg_')for c in cols])
    assert tuple(map(sum,(gr1,gr2,gr3)))==(28,14,14)
    loc=cols.index('logId_vd0.65_vg0.00')
    assert np.all(y[:,gr2]>0) and np.all(y[:,gr3]>0)
    E=np.column_stack([np.abs(y[:,gr1]-z[:,gr1]).mean(1),np.abs(1-z[:,gr2]/y[:,gr2]).mean(1),np.abs(1-z[:,gr3]/y[:,gr3]).mean(1),abs(y[:,loc]-z[:,loc]),np.maximum(y[:,loc]-z[:,loc],0.)])
    T={}
    for cap in (3e-9,6e-9):
        a,b=10.**y[:,loc]<=cap,10.**z[:,loc]<=cap
        T[str(cap)]={'true_safe':int(a.sum()),'predicted_safe':int(b.sum()),'false_safe':int((b&~a).sum()),'false_abstain':int((a&~b).sum())}
    m=E.mean(0);Q=np.quantile(E[:,3:],.95,axis=0)
    return E,dict(IdVg_decade=m[0],IdVd_relative=m[1],Cgg_relative=m[2],p95_Ioff=Q[0],p95_Ioff_optimism=Q[1],illustrative_linear_score=(np.maximum(1-10*m[:3],0)*100).mean(),thresholds=T)
def compare(a,b):
    F=('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff','p95_Ioff_optimism','illustrative_linear_score')
    assert a['thresholds']==b['thresholds']
    return max(abs(a[k]-b[k])for k in F)
allY=[];allZ={k:[]for k in ('B','B_RBF','CompactNet')};maxerr=0;gatecount=0;rows=set();Nwarn=0
with tempfile.TemporaryDirectory()as tmp:
    cp=Path(tmp)/'baseline'/'common.py';cp.parent.mkdir();shutil.copyfile(r.KIT/'baseline'/'common.py',cp)
    spec=importlib.util.spec_from_file_location('independent_oof_baseline',cp);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    for pol in ('n','p'):
        d=pd.read_csv(r.KIT/'data'/f'device_train_{pol}.csv');cols=[c for c in d if c.startswith(('logId_','Id_','Cgg_'))]
        rank=sorted((hashlib.sha256(f'ASK2027-Task1-OOF-v1:{pol}:{i}'.encode()).digest(),j)for j,i in enumerate(d.design_id))
        buckets=[set(j for _,j in rank[k::5])for k in range(5)]
        assert len(set.union(*buckets))==sum(map(len,buckets))==1200
        for i,H in enumerate(buckets):
            h=np.array([j in H for j in range(len(d))]);tr,te=d.loc[~h],d.loc[h];key=f'{pol}_{i}'
            assert len(tr)==960 and len(te)==240 and not set(map(tuple,tr[r.GEO].to_numpy()))&set(map(tuple,te[r.GEO].to_numpy()))
            new_ids=set((pol,j)for j in te.design_id);assert not rows&new_ids;rows|=new_ids
            arms,diag,err=fit(tr,te,cols);assert not err and diag['other_six_bitwise_equal_B']
            y=te[cols].to_numpy(float);allY.append(y);ms={}
            for k,(_,z) in arms.items():
                E,m=independent(y,z,cols);q=compatibility(z);m['compatibility']=q;maxerr=max(maxerr,compare(m,old['cells'][key]['metrics'][k]));allZ[k].append(z)
                assert q==old['cells'][key]['metrics'][k]['compatibility']
                ms[k]=m
            a,b=ms['B'],ms['B_RBF'];g=[b[k]<=1.05*a[k]for k in ('IdVg_decade','IdVd_relative','Cgg_relative')]
            g.extend([b['p95_Ioff']<=.95*a['p95_Ioff'],b['p95_Ioff_optimism']<=a['p95_Ioff_optimism']+1e-12]);g.extend([b['thresholds'][v]['false_safe']<=a['thresholds'][v]['false_safe']for v in a['thresholds']]);q=b['compatibility'];g.append(q['invalid']==0 and not any(q['negative_increment_rows'].values())and not q['same_bias_endpoint_gt_1e_8_rows'])
            assert all(g) and len(g)==8 and all(old['cells'][key]['gates'].values());gatecount+=sum(g)
            with warnings.catch_warnings(record=True)as warn:
                warnings.simplefilter('always');mdl=mod.CompactNet().fit({pol:tr});cpred=mdl({k:te[k].to_numpy()for k in mod.IN},pol);z=official_curves(cpred)
            assert mdl.m[pol][2].n_iter_==oldnet['cells'][key]['iterations'];assert [w.category.__name__ for w in warn]==oldnet['cells'][key]['warnings'];Nwarn+=len(warn)
            E,m=independent(y,z,cols);maxerr=max(maxerr,compare(m,oldnet['cells'][key]['metrics']));assert compatibility(z)==oldnet['cells'][key]['metrics']['compatibility'];allZ['CompactNet'].append(z)
            print(key,'all 8 gates pass',flush=True)
assert len(rows)==2400
result={}
for k,z in allZ.items():
    z=np.concatenate(z);y=np.concatenate(allY);_,m=independent(y,z,cols)
    m['compatibility']=compatibility(z)
    ref=old['aggregate'][k] if k!='CompactNet'else oldnet['aggregate']
    maxerr=max(maxerr,compare(m,ref));assert m['compatibility']==ref['compatibility'];result[k]=m
print(json.dumps({'unique_held_polarity_ids':len(rows),'gate_count':gatecount,'max_aggregate_and_cell_numeric_abs_difference':maxerr,'baseline_warnings':Nwarn,'metrics':result},indent=2,default=lambda x:x.item()))
