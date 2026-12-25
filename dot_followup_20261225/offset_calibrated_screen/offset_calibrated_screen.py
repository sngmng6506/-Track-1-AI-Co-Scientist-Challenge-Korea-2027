"""OOF signed leakage margin on unchanged frozen offset_RBF; no true circuit guarantee."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,math
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'task1_vt_offset_repro'))
from vt_offset_repro import predictions,r,need,summarize,metric_diff
from latent_kernel import compatibility
from frontier_audit import outcome,aggregate
from mbcfet_kit.compact import process_ok
VIEWS=('lowW','joint','random','lowVth','highVth')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def disjoint(tr,te):
    need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy()))),'split overlap')
def pred(tr,te,cols):
    arms,e=predictions(tr,te[r.GEO].copy(),cols);need(not e and 'offset_RBF' in arms,'offset fit or inversion failed')
    cp,f=arms['offset_RBF'];m=compatibility(f)
    need(m['invalid']==0 and not any(m['negative_increment_rows'].values()) and m['same_bias_endpoint_gt_1e_8_rows']==0,'physical validity')
    return f
def calibrate(tr,cols,p):
    order=sorted(range(len(tr)),key=lambda i:hashlib.sha256(f"ASK2027-offset-screen-v1:{p}:{tr.design_id.iloc[i]}".encode()).digest())
    fold=np.empty(len(tr),int);fold[order]=np.arange(len(tr))%3;e=np.full(len(tr),np.nan);audits=[]
    for i in range(3):
        h=fold==i;t,v=tr.loc[~h].copy(),tr.loc[h].copy();disjoint(t,v)
        try:
            f=pred(t,v,cols);y=np.log10(v.Ioff.to_numpy());need(np.isfinite(y).all(),'invalid observed leakage');e[h]=y-f[:,14]
            audits.append(dict(train=len(t),held=len(v),status='COMPLETE'))
        except (ValueError,AssertionError) as ex:
            audits.append(dict(train=len(t),held=len(v),status='HOLD',error=str(ex)));return None,dict(status='HOLD',folds=audits)
    need(np.isfinite(e).all(),'incomplete OOF residuals');m=len(e);rank=math.ceil((m+1)*.95);need(rank<=m)
    q=float(np.partition(e,rank-1)[rank-1]);margin=max(0.,q)
    return margin,dict(status='COMPLETE',samples=m,rank=rank,q95_signed_decades=q,margin_decades=margin,factor=float(10**margin),
                       OOF_coverage=float((e<=margin).mean()),folds=audits)
def evaluate(tr,te,f,margin):
    proc=process_ok({k:te[k].to_numpy()for k in r.GEO});pc=int(proc.sum())
    ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();pi=10**f[:,27];pl=10**(f[:,14]+margin);need(pc>0 and np.isfinite(pl).all() and (pl>0).all())
    caps=np.quantile(tr.Ioff,np.arange(1,10)/10);lo,hi=np.log10(caps[[0,-1]])
    br=np.unique(np.r_[lo,hi,np.log10(tl[proc]),np.log10(pl[proc])]);br=br[(br>=lo)&(br<=hi)]
    ev=lambda cap:outcome(cap,ti,tl,pi,pl,proc)
    return dict(grid=aggregate([ev(t)for t in caps],np.ones(9),pc),continuum=aggregate([ev(t)for t in 10**((br[1:]+br[:-1])/2)],np.diff(br),pc),
        held_coverage=dict(total_n=len(te),total_covered=int((tl<=pl).sum()),legal_n=pc,legal_covered=int(((tl<=pl)&proc).sum())))
def guard(c,b,strict=False):
    gg={}
    for mode in ('grid','continuum'):
        u,v=c[mode],b[mode];gg[mode+'_false_nonincrease']=u['false_selected']<=v['false_selected']+1e-12
        if strict:gg[mode+'_zero_miss']=u['missed_feasible']<=1e-12
        else:
            gg[mode+'_miss_nonincrease']=u['missed_feasible']<=v['missed_feasible']+1e-12
            gg[mode+'_safe_optimal_nondecrease']=u['safe_optimal']>=v['safe_optimal']-1e-12
            gg[mode+'_regret_nonincrease']=u['conditional_regret'] is not None and v['conditional_regret'] is not None and u['conditional_regret']<=v['conditional_regret']+1e-12
    return {k:bool(v)for k,v in gg.items()}
def eq(cells,arm):
    m=[v['models'][arm]for v in cells.values()]
    ret={}
    for mode in ('grid','continuum'):
        u=[x[mode]for x in m];j={k:float(np.mean([x[k]for x in u]))for k in u[0]if k!='conditional_regret'}
        j['conditional_regret']=j['regret_mass']/j['safe_mass'] if j['safe_mass']>0 else None;ret[mode]=j
    n={k:sum(x['held_coverage'][k]for x in m)for k in m[0]['held_coverage']};ret['held_coverage']=n
    return ret
def main():
    archive=json.loads((HERE.parent/'task1_vt_offset'/'aggregate.json').read_text())
    cells={}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        need(len(d)==1200 and d.design_id.is_unique and not d[r.GEO].duplicated().any() and len(cols)==58,'schema')
        masks={v:r.split(d,v)for v in VIEWS[:3]}
        masks.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
        for label,h in masks.items():
            name=p+'_'+label;tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy();disjoint(tr,te)
            margin,cal=calibrate(tr,cols,p);rec=dict(train=len(tr),held=len(te),calibration=cal,models={})
            if margin is None:
                rec['status']='HOLD';cells[name]=rec;print(name,'HOLD',flush=True);continue
            f=pred(tr,te,cols);base=archive['cells'][name]['models']
            metric,_=summarize(tr,te,cols,f);diff=metric_diff(metric,base['offset_RBF']);need(diff<=1e-10,'archive mismatch')
            original=evaluate(tr,te,f,0.);upper=evaluate(tr,te,f,margin)
            x=metric_diff({k:original[k]for k in ('grid','continuum')},metric['frontier']);need(x<=1e-10,'screen mismatch')
            rec.update(status='COMPLETE',base_metric_archive_max_abs=diff,original_screen_max_abs=x,models={'offset_RBF':original,'offset_RBF_upper':upper},
                guards={'vs_original':guard(upper,original),'vs_B':guard(upper,base['B']['frontier'],True),'vs_B_RBF':guard(upper,base['B_RBF']['frontier'],True)},
                original_strict_guards={'vs_B':guard(original,base['B']['frontier'],True),'vs_B_RBF':guard(original,base['B_RBF']['frontier'],True)})
            cells[name]=rec
            print(name,json.dumps(dict(margin=margin,original={k:{j:original[k][j]for j in ('false_selected','missed_feasible','safe_optimal','conditional_regret')}for k in ('grid','continuum')},upper={k:{j:upper[k][j]for j in ('false_selected','missed_feasible','safe_optimal','conditional_regret')}for k in ('grid','continuum')},guards=rec['guards'],held_coverage=[original['held_coverage'],upper['held_coverage']]),allow_nan=False),flush=True)
    complete=all(v['status']=='COMPLETE' for v in cells.values());ag={}
    if complete:
        ag={arm:eq(cells,arm)for arm in ('offset_RBF','offset_RBF_upper')};ag['equal_view_gates_vs_original']=guard(ag['offset_RBF_upper'],ag['offset_RBF'])
    out=dict(scope='exploratory TRAIN OOF empirical leakage margin, no curve/CP/candidate change or conditional guarantee',source_sha256=sha(__file__),lock_sha256=sha(HERE/'LOCK.md'),offset_repro_source_sha256=sha(HERE.parent/'task1_vt_offset_repro'/'vt_offset_repro.py'),archive_sha256=sha(HERE.parent/'task1_vt_offset'/'aggregate.json'),cells=cells,aggregate=ag,complete=complete,
             all_cell_guards=bool(complete and all(all(x for q in v['guards'].values() for x in q.values()) for v in cells.values())))
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(ag,allow_nan=False),flush=True)
if __name__=='__main__':main()
