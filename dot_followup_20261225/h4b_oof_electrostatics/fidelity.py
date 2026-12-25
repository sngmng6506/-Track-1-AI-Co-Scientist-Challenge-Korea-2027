"""Fixed OOF observed SS/DIBL and half-gate-current fidelity, aggregate only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/'task1_vt_offset_repro'),str(P/'task1_oof')]
from vt_offset_repro import predictions,metric_diff,r,need,ARMS
from task1_oof import metrics,errors
from mbcfet_kit.compact import PHIT,VDD
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fold(d,p):
    order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}'.encode()).digest())
    z=np.empty(len(d),int);z[order]=np.arange(len(d))%5
    assert len(d)==1200 and d.design_id.is_unique and not d[r.GEO].duplicated().any() and np.array_equal(np.bincount(z),np.full(5,240));return z
def score(y,pred):
    x=abs(pred-y);rel=x/abs(y)
    return dict(MAE=float(x.mean()),p95_abs=float(np.quantile(x,.95)),MARE=float(rel.mean()),p95_rel=float(np.quantile(rel,.95)),signed_mean=float((pred-y).mean()))
def extract(curves,cp=None):
    low=curves[:,35];high=(curves[:,39]+curves[:,40])/2
    return {'low_gate_A':low,'high_gate_PWL_A':high,'Ieff_PWL_A':(low+high)/2,'Ioff_A':10**curves[:,14]}
def main():
    old=json.load(open(P/'task1_vt_offset_oof'/'aggregate.json'));maxdiff=0;result={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        assert len(cols)==58 and cols[35].startswith('Id_vg0.325_vd0.65') and cols[39].startswith('Id_vg0.65_vd0.27') and cols[40].startswith('Id_vg0.65_vd0.37')
        z=fold(d,p);preds={a:{} for a in ARMS};record={a:[] for a in ARMS};truth=extract(d[cols].to_numpy());truth['SS_mVdec']=d.SS.to_numpy();truth['dibl']=(d.Vtlin.to_numpy()-d.Vtsat.to_numpy())/.6
        for a in ARMS:preds[a]={k:np.empty(len(d)) for k in truth}
        for j in range(5):
            h=z==j;tr=d.loc[~h];te=d.loc[h];geo=te[r.GEO].copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,geo.to_numpy()))),'held leak')
            arms,err=predictions(tr,geo,cols);need(set(arms)==set(ARMS) and not err,'held predictions')
            yd=te[cols].to_numpy();sh=r.shares(tr);cpb=None
            for a in ARMS:
                cp,f=arms[a];m=metrics(yd,f,errors(yd,f));delta=metric_diff(m,old['cells'][p+'_'+str(j)]['metrics'][a]);assert delta<=1e-10;maxdiff=max(maxdiff,delta)
                dec=r.decode(cp,geo.W.to_numpy(),sh)
                vals=extract(f);vals['SS_mVdec']=dec['n']*1000*PHIT*np.log(10);vals['dibl']=dec['dibl']
                if cpb is None:cpb=cp[:,1:].copy()
                else:assert np.array_equal(cpb,cp[:,1:])
                for k,v in vals.items():assert (v>0).all() and np.isfinite(v).all();preds[a][k][h]=v
            print(p,j,'parity',maxdiff,flush=True)
        sub={'all':np.ones(len(d),bool),'high_Vth':d.Vth0.to_numpy()>=.45,'thin_Tsh':d.Tsh.to_numpy()<=5.5};sub['joint']=sub['high_Vth']&sub['thin_Tsh'];result[p]={}
        for label,h in sub.items():
            o={'rows':int(h.sum()),'observed':{k:dict(mean=float(v[h].mean()),median=float(np.median(v[h]))) for k,v in truth.items()},'models':{}}
            for a in ARMS:o['models'][a]={k:score(v[h],preds[a][k][h]) for k,v in truth.items()}
            result[p][label]=o
    gate={}
    for base in ('B','B_RBF'):
        gate[base]={}
        for p in 'np':
            for s in ('all','joint'):
                x=result[p][s]['models'];gate[base][p+'_'+s+'_low10pct']=x['offset_RBF']['low_gate_A']['MARE']<=.9*x[base]['low_gate_A']['MARE']
                for met in ('SS_mVdec','dibl'):gate[base][p+'_'+s+'_'+met+'_nonincrease']=x['offset_RBF'][met]['MAE']<=x[base][met]['MAE']+1e-15
    out={'scope':'observed nominal OOF model fidelity; no same-leak response, candidate or physical score','max_prior_OOF_metric_abs_diff':maxdiff,'per_pol':result,'gates':gate,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(gate,flush=True)
if __name__=='__main__':main()
