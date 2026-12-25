"""Exploratory Task1 train-only OOF distance-bin selector; no candidate adoption."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
import latent_kernel as l
r=l.r
MODELS=('B','B_RBF','B_CAL')
VIEWS=('lowW','joint','random')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(cond,msg):l.need(cond,msg)
def bins(train,held):
    s=StandardScaler().fit(r.feature_raw(train));x=s.transform(r.feature_raw(train));z=s.transform(r.feature_raw(held))
    d=cdist(x,x);np.fill_diagonal(d,np.inf)
    nn=d.min(1);q=np.quantile(nn,[.5,.9]);e=cdist(z,x).min(1)
    need(np.isfinite(q).all() and 0<q[0]<q[1] and np.isfinite(e).all(),'invalid geometry distances')
    return np.searchsorted(q,e,side='left'),q.tolist()
def fold_assignment(train,p):
    k=[hashlib.sha256(('ASK2027-latent-calibrated-gate-v1:'+p+':'+str(v)).encode()).hexdigest() for v in train.design_id]
    j=np.argsort(k);f=np.zeros(len(train),int);f[j]=np.arange(len(train))%3
    return f
def disjoint(tr,te):
    need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'geometry leakage')
def point(y,f):
    q=r.per_errors(y,f);c=l.compatibility(f)
    return dict(IV=float(q[0].mean()),CV=float(q[1].mean()),composite=float(q[2].mean()),
                p95_Ioff=float(np.quantile(q[3],.95)),p95_Ioff_optimism=float(np.quantile(np.maximum(0,y[:,14]-f[:,14]),.95)),compatibility=c)
def gate(c,b,n):
    return {k:bool(v) for k,v in dict(enough=n>=30,IV=c['IV']<=1.05*b['IV'],CV=c['CV']<=1.05*b['CV'],
        p95_Ioff=c['p95_Ioff']<=.95*b['p95_Ioff'],p95_Ioff_optimism=c['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-12,
        physical=c['compatibility']['invalid']==0 and all(v<=b['compatibility']['negative_increment_rows'][k] for k,v in c['compatibility']['negative_increment_rows'].items()) and c['compatibility']['same_bias_endpoint_gt_1e_8_rows']==0).items()}
def calibrate(train,p,cols):
    f=fold_assignment(train,p);oof={k:np.zeros((len(train),58)) for k in MODELS[:2]};bidx=np.full(len(train),-1,int)
    audits={}
    for i in range(3):
        h=f==i;t=train.loc[~h].copy();v=train.loc[h].copy();disjoint(t,v)
        b,q=bins(t,v);arms,diag,err=l.fit(t,v,cols)
        audits[str(i)]={'train':len(t),'validation':len(v),'distance_cutoffs':q,'bin_counts':np.bincount(b,minlength=3).tolist(),'errors':err}
        if set(arms)!=set(MODELS[:2]) or err:
            return [False]*3,{'status':'INNER_HOLD_FULL_FALLBACK','folds':audits}
        need(diag['other_six_bitwise_equal_B'],'inner CP mismatch')
        for name,(_,F) in arms.items():
            l.compatibility(F);oof[name][h]=F
        bidx[h]=b
    need((bidx>=0).all(),'OOF incomplete')
    y=train[cols].to_numpy(float);out={};enable=[]
    for j in range(3):
        h=bidx==j;n=int(h.sum())
        if not n:
            out[str(j)]={'n':0,'enable':False};enable.append(False);continue
        pts={k:point(y[h],v[h]) for k,v in oof.items()};g=gate(pts['B_RBF'],pts['B'],n);ok=all(g.values())
        out[str(j)]={'rows':n,'point_metrics':pts,'gates':g,'enable':ok};enable.append(ok)
    return enable,dict(status='COMPLETE',folds=audits,bins=out)
def eş(b,c):
    return {k:bool(v) for k,v in {
      mode+'_'+metric: (c[mode]['safe_optimal']>=b[mode]['safe_optimal']-1e-12 if metric=='safe_optimal' else
          c[mode]['conditional_regret'] is not None and b[mode]['conditional_regret'] is not None and c[mode]['conditional_regret']<=b[mode]['conditional_regret']+1e-12)
      for mode in ('grid','continuum') for metric in ('safe_optimal','conditional_regret')}.items()}
def main():
    old=json.loads((HERE.parent/'latent_kernel'/'latent_kernel_aggregate.json').read_text())
    cells={};qq={}
    for p in 'np':
        df=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in df if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(df)==1200 and df.design_id.is_unique and not df[r.GEO].duplicated().any() and len(cols)==58,'dataset schema')
        for v in VIEWS:
            lab=p+'_'+v;h=r.split(df,v);tr=df.loc[~h].copy();te=df.loc[h].sort_values('design_id').copy();disjoint(tr,te)
            enable,audit=calibrate(tr,p,cols)
            arms,diag,err=l.fit(tr,te,cols)
            rec=dict(train=len(tr),held=len(te),calibration=audit,enabled_bins=enable,errors=err,models={})
            if set(arms)==set(MODELS[:2]) and not err:
                bidx,dist=bins(tr,te);sel=np.array(enable)[bidx]
                z=np.where(sel[:,None],arms['B_RBF'][0],arms['B'][0]);expected=np.where(sel[:,None],arms['B_RBF'][1],arms['B'][1])
                need(np.array_equal(z[:,1:],arms['B'][0][:,1:]),'other six CP changed')
                f=r.forward(z,te.W.to_numpy(),r.shares(tr));need(np.array_equal(f,expected),'rowwise CP forward mismatch')
                arms['B_CAL']=(z,f)
                rec['selection']=dict(distance_cutoffs=dist,bin_counts=np.bincount(bidx,minlength=3).tolist(),selected_RBF=int(sel.sum()),selected_B=int((~sel).sum()),other_six_exact=True,curve_row_exact=True)
            for name,(_,f) in arms.items():
                try:rec['models'][name],qq[(lab,name)]=l.summarize(tr,te,cols,f)
                except ValueError as exc:rec['errors'][name]=str(exc)
            if set(rec['models'])==set(MODELS):
                rec['fingerprint']={name:max(abs(rec['models'][name][k]-old['cells'][lab]['models'][name][k]) for k in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism')) for name in MODELS[:2]}
                need(max(rec['fingerprint'].values())<=1e-10,'frozen baseline fingerprint')
                rec['gates_vs_B']=l.gates(rec['models']['B_CAL'],rec['models']['B']);rec['gates_vs_B']['other_six_exact']=True
                rec['RBF_gates_vs_B']=l.gates(rec['models']['B_RBF'],rec['models']['B']);rec['RBF_gates_vs_B']['other_six_exact']=True
            else:rec['gates_vs_B']={'complete':False}
            cells[lab]=rec
            print(lab,json.dumps(dict(metrics={k:{j:m[j] for j in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism')} for k,m in rec['models'].items()},selection=rec.get('selection'),enabled=enable,gates=rec['gates_vs_B'],calibration_rows={k:v.get('rows') for k,v in audit.get('bins',{}).items()}),allow_nan=False),flush=True)
    eq={}
    if all(set(v['models'])==set(MODELS) for v in cells.values()):
        eq={k:l.pooled(cells,list(cells),qq,k) for k in MODELS};eq['CAL_equal_gates_vs_B']=eş(eq['B'],eq['B_CAL']);eq['RBF_equal_gates_vs_B']=eş(eq['B'],eq['B_RBF']);eq['CAL_equal_gates_vs_RBF']=eş(eq['B_RBF'],eq['B_CAL'])
    out=dict(scope='reused TRAIN exploratory train-only 3-fold OOF selector, no promotion/hidden labels',source_sha256=sha(__file__),lock_sha256=sha(HERE/'LOCK.md'),base_source_sha256=sha(l.__file__),cells=cells,aggregate=eq,all_cell_gates=all(all(v['gates_vs_B'].values()) for v in cells.values()),all_equal_gates=bool(eq and all(eq['CAL_equal_gates_vs_B'].values())))
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(eq,allow_nan=False),flush=True)
if __name__=='__main__':main()
