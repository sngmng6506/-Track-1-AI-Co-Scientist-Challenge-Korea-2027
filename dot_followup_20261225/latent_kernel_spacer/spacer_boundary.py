"""Frozen B/B_RBF input-only ksp and Tsp marginal tail holdouts."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'latent_kernel'))
from latent_kernel import fit,summarize,gates,pooled,MODELS,r,need
import numpy as np,pandas as pd

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    cells={};qq={};union={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00','input schema')
        low=lambda x,q:(x<=x.quantile(q)).to_numpy();high=lambda x,q:(x>=x.quantile(q)).to_numpy()
        old=r.split(d,'lowW')|r.split(d,'joint')|r.split(d,'random')|low(d.Vth0,.2)|high(d.Vth0,.8)|high(d.W,.8)|(high(d.Lg,.7)&low(d.Tsh,.3))
        corners=(low(d.Lg,.3)|high(d.Lg,.7))&(low(d.Tis,.3)|high(d.Tis,.7))
        old=old|corners
        m0={axis+'_'+edge:(low(d[axis],.2) if edge=='low' else high(d[axis],.8)) for axis in ('ksp','Tsp') for edge in ('low','high')}
        need(all(not np.any(m0[a+'_low']&m0[a+'_high']) for a in ('ksp','Tsp')),'same-axis mask overlap')
        expanded=[]
        for label,h in m0.items():
            n0=int(h.sum());heldkeys=set(map(tuple,d.loc[h,r.GEO].to_numpy()))
            h=np.array([tuple(x) in heldkeys for x in d[r.GEO].to_numpy()])
            expanded.append(h);tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy();name=f'{p}_{label}'
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'group split leak')
            rec={'train':len(tr),'held':len(te),'group_added':len(te)-n0,'overlap_prior_panel_union':int((old&h).sum()),'models':{}}
            if len(te)<30:
                rec.update(errors={'insufficient_held':len(te)},gates={'complete':False});cells[name]=rec;print(name,rec,flush=True);continue
            arms,diag,err=fit(tr,te,cols);rec.update(diagnostic=diag,errors=err)
            for arm,(_,f) in arms.items():
                try:rec['models'][arm],qq[(name,arm)]=summarize(tr,te,cols,f)
                except ValueError as e:rec['errors'][arm]=str(e)
            if len(rec['models'])==2:
                rec['gates']=gates(rec['models']['B_RBF'],rec['models']['B']);rec['gates']['other_six_exact']=diag['other_six_bitwise_equal_B']
            else:rec['gates']={'complete':False}
            cells[name]=rec
            print(name,json.dumps(dict(train=rec['train'],held=rec['held'],prior_overlap=rec['overlap_prior_panel_union'],errors=rec['errors'],metrics={k:{j:v[j] for j in ('IV','CV','composite','p95_Ioff','p95_Ioff_optimism')} for k,v in rec['models'].items()},gates=rec['gates']),allow_nan=False),flush=True)
        hu=np.logical_or.reduce(expanded)
        union[p]={'unique_held_rows':int(hu.sum()),'unique_rows_overlap_prior_panel_union':int((hu&old).sum()),'held_memberships':sum(int(h.sum()) for h in expanded)}
    agg={};eg={}
    if len(cells)==8 and all(len(v['models'])==2 for v in cells.values()):
        agg={arm:pooled(cells,list(cells),qq,arm) for arm in MODELS}
        for mode in ('grid','continuum'):
            b,c=agg['B'][mode],agg['B_RBF'][mode]
            eg[mode+'_safe_optimal_non_decrease']=bool(c['safe_optimal']+1e-12>=b['safe_optimal'])
            eg[mode+'_conditional_regret_nonincrease']=bool(c['conditional_regret'] is not None and b['conditional_regret'] is not None and c['conditional_regret']<=b['conditional_regret']+1e-12)
    out=dict(scope='new ksp and Tsp marginal tail split definitions; reused TRAIN data, exploratory, no tuning, no hidden/test or new MC',lock_sha256=sha(HERE/'LOCK.md'),source_sha256=sha(Path(__file__)),base_frozen_source_sha256=sha(HERE.parent/'latent_kernel'/'latent_kernel.py'),cells=cells,held_union=union,aggregate=agg,decision_equal_gates=eg,all_cell_gates=all(all(v['gates'].values()) for v in cells.values()),all_equal_gates=bool(eg and all(eg.values())))
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('AGGREGATE',json.dumps(agg,allow_nan=False),flush=True)
if __name__=='__main__':main()
