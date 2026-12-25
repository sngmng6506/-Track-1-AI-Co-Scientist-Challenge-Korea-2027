"""Input-only pairing/fold freeze, no response/prediction parse."""
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
P=HERE.parent;KIT=next((P.parent/'track1_in/extracted').iterdir())
OLD=P/'observed_pair_interactions_20261226'
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
PAIRS=[('Lg','Vth0'),('Tsh','Vth0'),('W','Tsh'),('ksp','Tsp'),('Lg','logN')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(ids,fold,groups):
    q=sorted(zip(ids,fold.tolist(),groups.tolist()),key=lambda x:x[0])
    return hashlib.sha256(json.dumps(q,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def get(d,p):
    ids=d.design_id.astype(str).tolist()
    order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{ids[i]}".encode()).digest())
    fold=np.empty(len(d),int);fold[order]=np.arange(len(d))%5
    assert np.bincount(fold).tolist()==[240]*5
    groups={}
    for a,b in PAIRS:groups[a+'x'+b]=(d[a].gt(d[a].median()).astype(int)*2+d[b].gt(d[b].median()).astype(int)).to_numpy(int)
    return fold,groups
def main():
    old=json.loads((OLD/'aggregate.json').read_text())
    assert old['source_sha256']==sha(OLD/'analyze.py') and old['lock_sha256']==sha(OLD/'LOCK.md')
    out={}
    for pol in 'np':
        path=KIT/'data'/f'device_train_{pol}.csv';assert sha(path)==old['provided_input_sha256'][pol]
        d=pd.read_csv(path,usecols=['design_id','type',*GEO],dtype={'design_id':str,'type':str})
        assert len(d)==1200 and d.design_id.is_unique and not d[GEO].duplicated().any() and d.type.eq(pol).all()
        fold,groups=get(d,pol);out[pol]={'geometry_only_rows':len(d),'cells':{}}
        for n,g in groups.items():
            counts=np.bincount(g,minlength=4).tolist()
            assert counts==old['per_polarity'][pol][n]['cell_counts_00_01_10_11'] and min(counts)>=100
            out[pol]['cells'][n]={'counts':counts,'group_fold_ID_digest':digest(d.design_id.tolist(),fold,g)}
    result={'scope':'geometry-only group/fold freeze before primary predictions', 'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'observed_archive_sha256':sha(OLD/'aggregate.json'),'polarities':out}
    with (HERE/'INPUT_ONLY_BIN_LOCK.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print('Frozen 10 polarity-pair bins; no label or prediction parse.')
if __name__=='__main__':main()
