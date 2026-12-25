"""Shipped CompactNet unchanged on the same fixed full-population fivefold replay."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,tempfile,shutil,importlib.util,warnings
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'baseline_compare'))
from task1_oof import r,errors,metrics,need
from compactnet_matched import official_curves
def main():
    path=r.KIT/'baseline'/'common.py';prior=json.loads((HERE/'aggregate.json').read_text());out={};allY=[];allZ=[];allE=[]
    with tempfile.TemporaryDirectory(prefix='ask-oof-') as tmp:
        copied=Path(tmp)/'baseline'/'common.py';copied.parent.mkdir();shutil.copyfile(path,copied);assert copied.read_bytes()==path.read_bytes()
        spec=importlib.util.spec_from_file_location('oof_compactnet',copied);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        for p in 'np':
            d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
            order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
            folds=np.empty(len(d),int);folds[order]=np.arange(len(d))%5
            for j in range(5):
                h=folds==j;tr=d.loc[~h];te=d.loc[h];key=p+'_'+str(j)
                need(len(tr)==prior['cells'][key]['train'] and len(te)==prior['cells'][key]['held'])
                with warnings.catch_warnings(record=True)as warn:
                    warnings.simplefilter('always');model=mod.CompactNet().fit({p:tr});param=model.m[p][2].get_params();assert param['hidden_layer_sizes']==(64,64) and param['activation']=='tanh' and param['max_iter']==2000 and param['alpha']==1e-5 and param['random_state']==0
                    cp=model({k:te[k].to_numpy()for k in mod.IN},p);z=official_curves(cp)
                y=te[cols].to_numpy(float);e=errors(y,z)
                m=metrics(y,z,e);out[key]={'metrics':m,'iterations':int(model.m[p][2].n_iter_),'warnings':[x.category.__name__ for x in warn]}
                allY.append(y);allZ.append(z);allE.append(e)
    result={'scope':'unchanged shipped baseline, fixed same 5-fold supplied nominal TRAIN observations; not official score','source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'cells':out,'aggregate':metrics(np.concatenate(allY),np.concatenate(allZ),np.concatenate(allE))}
    (HERE/'compactnet_aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
