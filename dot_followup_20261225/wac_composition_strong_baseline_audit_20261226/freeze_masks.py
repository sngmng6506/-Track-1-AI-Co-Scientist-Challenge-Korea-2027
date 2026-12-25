"""Freeze authorized geometry-only historical folds before response parse."""
import os,sys,hashlib,json
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path[:0]=[str(BASE/'wac_restricted'),str(BASE/'wac_depth_hold')]
from wac_restricted import mask,GEO,b
from wac_depth import grouped_mask
PANELS=('low','high','random','random_new')
INPUT=['design_id','type',*GEO,'wac']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hash_ids(values):
    return hashlib.sha256(json.dumps(sorted(str(v)for v in values),separators=(',',':')).encode()).hexdigest()
def load_geo(pol):
    f=b.KIT/'data'/f'wac_train_{pol}.csv'
    d=pd.read_csv(f,usecols=INPUT)
    assert len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any()
    assert d.type.nunique()==1 and np.isfinite(d[GEO+['wac']].to_numpy()).all() and d.wac.between(0,1).all()
    return f,d
def folds(d,p):
    for lab in PANELS:
        h=mask(d,lab,p);tr=d.loc[~h];te=d.loc[h]
        assert len(tr)==640 and len(te)==160
        assert set(tr.design_id).isdisjoint(te.design_id)
        assert set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy()))
        if lab in ('low','high'):
            assert np.array_equal(h,grouped_mask(d,h)),'old depth grouped closure differs'
        yield lab,h,dict(train=len(tr),held=len(te),train_sorted_ids_sha256=hash_ids(tr.design_id),held_sorted_ids_sha256=hash_ids(te.design_id),exact8D_disjoint=True,ID_disjoint=True,depth_old_group_closure_match=lab in ('low','high'))
def main():
    archive=BASE/'wac_depth_hold'/'wac_depth_aggregate.json';old=json.loads(archive.read_text())
    assert sha(BASE/'wac_depth_hold'/'wac_depth.py')==old['source_sha256']and sha(BASE/'wac_depth_hold'/'LOCK.md')==old['lock_sha256']
    oldoffset=json.loads((BASE/'wac_offset_transfer'/'aggregate.json').read_text())
    assert sha(BASE/'wac_restricted'/'wac_restricted.py')==oldoffset['prior_wac_restricted_source_sha256']
    files={};cells={}
    for p in 'np':
        f,d=load_geo(p);files[p]=sha(f)
        for lab,h,diag in folds(d,p):cells[p+'_'+lab]=diag
    out={'scope':'WAC authorized input-only masks frozen before labels, no raw IDs or geometry outputs','input_file_sha256':files,'input_columns':INPUT,'source_hashes':{str(f.relative_to(BASE)):sha(f)for f in (BASE/'wac_depth_hold'/'wac_depth.py',BASE/'wac_depth_hold'/'LOCK.md',BASE/'wac_restricted'/'wac_restricted.py',BASE/'wac_restricted'/'LOCK.md',HERE/'LOCK.md',Path(__file__))},'cells':cells}
    with (HERE/'FOLD_LOCK.json').open('x')as z:json.dump(out,z,indent=2);z.write('\n')
    print('8 geometry-only 640/160 old masks frozen; held geometry and IDs disjoint')
if __name__=='__main__':main()
