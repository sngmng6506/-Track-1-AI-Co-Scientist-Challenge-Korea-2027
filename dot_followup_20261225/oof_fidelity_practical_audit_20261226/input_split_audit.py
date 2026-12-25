"""Input-only validation for fixed held OOF. Print no row IDs, coordinates, labels."""
from pathlib import Path
import hashlib,json,os
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
KIT=Path(os.environ['ASK_TRACK1_KIT']) if 'ASK_TRACK1_KIT' in os.environ else next((ROOT/'track1_in'/'extracted').iterdir())
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']

def fold_by_id(d,p):
    ordered=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
    f=np.empty(len(d),dtype=int);f[ordered]=np.arange(len(d))%5
    return f

def main():
    ds={};result={}
    for p in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id','type']+GEO)
        assert len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all() and np.isfinite(d[GEO].to_numpy()).all()
        geometry=list(map(tuple,d[GEO].to_numpy()));assert len(set(geometry))==1200
        f=fold_by_id(d,p);assert np.array_equal(np.bincount(f),np.full(5,240));held_once=np.zeros(len(d),int)
        legal=43-d.Lg-2*d.Tsp>=10
        cells=[]
        for j in range(5):
            h=f==j;held_once+=h
            t=set(d.design_id[~h]);v=set(d.design_id[h]);tg=set(map(tuple,d.loc[~h,GEO].to_numpy()));vg=set(map(tuple,d.loc[h,GEO].to_numpy()))
            assert len(t)==960 and len(v)==240 and len(tg)==960 and len(vg)==240 and not t&v and not tg&vg
            cells.append(dict(fold=j,train=len(t),held=len(v),ID_overlap=len(t&v),geometry_overlap=len(tg&vg),held_contact_legal=int((h&legal).sum())))
        assert (held_once==1).all()
        result[p]=dict(rows=len(d),unique_IDs=len(set(d.design_id)),unique_geometries=len(set(geometry)),all_rows_held_exactly_once=bool((held_once==1).all()),full_contact_legal=int(legal.sum()),cells=cells)
        ds[p]=set(geometry)
    result['scope']='input-only independent audit of the established deterministic hash-fold assignment; no held outcome read or fit'
    result['cross_polarity_geometry_overlap']=len(ds['n']&ds['p'])
    result['total_distinct_polarity_design_memberships']=sum(result[p]['rows'] for p in 'np')
    return result
if __name__=='__main__':
    o=main();(HERE/'input_audit_public_safe.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');print(json.dumps(o,indent=2))
