"""Static independent historical Task1 folds and geometry leakage check.
Only authorized provided input identifiers/geometry features, no labels, fitting, or public identity values.
"""
from pathlib import Path
import csv,hashlib,json,collections,numpy as np
P=Path(__file__).resolve().parents[1];K=next((P.parent/'track1_in/extracted').glob('*/data/spec.json')).parent
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
N=0
def need(b,k):
    global N
    if not b:raise AssertionError(k)
    N+=1
def read(pol):
    path=K/f'device_train_{pol}.csv'
    with path.open(newline='')as f:
        r=csv.reader(f);h=next(r);idx=[h.index(x) for x in ('design_id','type',*GEO)]
        rows=[]
        for v in r:
            i,t,*g=[v[j]for j in idx]
            need(t==pol,'polarity');q=tuple(float(x)for x in g);need(np.isfinite(q).all(),'finite geo')
            rows.append((i,t,q))
    need(len(rows)==1200,'input count');need(len({r[0]for r in rows})==1200,'within polarity ID unique')
    need(len({r[2]for r in rows})==1200,'within polarity exact geo unique')
    # Independent SHA lexical digest sort, then interleaved balanced fold.
    order=sorted(rows,key=lambda r:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{pol}:{r[0]}'.encode()).hexdigest())
    ans=[(*r,j%5)for j,r in enumerate(order)]
    need(collections.Counter(r[3]for r in ans)==dict.fromkeys(range(5),240),'exact fold balance')
    return ans
def main():
    n=read('n');p=read('p');allr=n+p
    need(len({(x[0],x[1])for x in allr})==2400,'joint ID keyed by polarity')
    duplicate_geometries=len({x[2]for x in n}&{x[2]for x in p})
    counts=[]
    for j in range(5):
        te=[x for x in allr if x[3]==j];tr=[x for x in allr if x[3]!=j]
        need(len(te)==480 and len(tr)==1920,'joint fold dimensions')
        pair={(x[0],x[1])for x in te}&{(x[0],x[1])for x in tr}
        cross={x[2]for x in te}&{x[2]for x in tr}
        need(not pair and not cross,'no joint train-held identity or geometry overlap')
        counts.append(dict(fold=j,train_rows=len(tr),held_rows=len(te),train_held_geometry_overlap=len(cross),
          n_train=sum(x[1]=='n'for x in tr),p_train=sum(x[1]=='p'for x in tr),n_held=sum(x[1]=='n'for x in te),p_held=sum(x[1]=='p'for x in te)))
    # Distinct folds partition supplied training population; not an independent external test.
    need(len({(x[0],x[1])for x in allr if 0<=x[3]<5})==2400,'OOF complete')
    out={'scope':'Independent exact old SHA-ranked 5fold split and cross-polarity raw 8-D geometry leakage check. Input columns only; no fit, no external test, no raw IDs/geometries or digests output.',
      'checks':N,'all_pass':True,'rows':2400,'exact_n_p_geometry_overlap':duplicate_geometries,'exact_joint_geometry_unique':len({x[2]for x in allr}),
      'folds':counts,'no_external_validation':True}
    (Path(__file__).resolve().parent/'folds_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()
