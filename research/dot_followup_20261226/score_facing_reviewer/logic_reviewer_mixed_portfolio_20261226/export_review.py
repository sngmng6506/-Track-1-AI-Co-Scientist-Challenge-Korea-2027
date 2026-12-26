from pathlib import Path
import csv,json,sys,numpy as np,os
p=Path(sys.argv[1]);r=json.loads(p.read_text());kit=Path('track1_in/extracted/2_참가자_스타터키트');sys.path.insert(0,str(kit))
from mbcfet_kit.compact import BOUNDS,process_ok,DEV_KEYS
keys=['Lg','Tsh','Tis','Tsp','ksp','logN','Wn','Wp'];cols=next(csv.reader(open(kit/'submission_templates/task4_stdcell.csv',newline='')));assert cols==['rank']+list(DEV_KEYS)+['Wn','Wp','pred_tpd_p99_ps','pred_leak_p99_nA']
X=np.array(r['x']);V=np.array(r['Vth0']);R=r['records'];assert X.shape==(5,8) and V.shape==(5,) and len(np.unique(np.c_[X,V],axis=0))==5 and len(np.unique(X,axis=0))==3
rows=[]
for i in range(5):
    d=dict(zip(keys,map(float,X[i])));d['Vth0']=float(V[i]);assert all(BOUNDS['W' if k in ('Wn','Wp') else k][0]<=a<=BOUNDS['W' if k in ('Wn','Wp') else k][1] for k,a in d.items()) and process_ok(d)
    offset=R[i][1];assert len(offset)==4 and all(np.isfinite(q['delay']) and np.isfinite(q['leak']) for q in offset)
    rows.append(dict(**d,pred_tpd_p99_ps=max(q['delay'] for q in offset),pred_leak_p99_nA=max(q['leak'] for q in offset)))
rows.sort(key=lambda d:d['pred_tpd_p99_ps']);rows=[dict(rank=i+1,**d) for i,d in enumerate(rows)];out=p.parent/'PRIVATE_TASK4_REVIEW_MIXED_OFFSET_ONLY_NOT_SUBMISSION.csv'
with out.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
os.chmod(out,0o600)
with out.open(newline='') as f:q=csv.DictReader(f);assert q.fieldnames==cols;got=list(q)
assert len(got)==len(rows)==5 and all(int(b['rank'])==a['rank'] and all(float(b[k])==a[k] for k in cols[1:]) for a,b in zip(rows,got));print('5/5 exact round-trip, process/bounds legal; fresh offset_RBF max p99 per metric; NOT_SUBMISSION')
