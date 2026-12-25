"""H4a frozen held observed device secants; not independent physical/FO3 observations."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'task2_observed_offset'))
import observed_offset_secants as prev
from observed_offset_secants import old,predictions,ARMS,metric_diff,r
KEYS=('low_I','high_I_proxy','Ioff','Cgg_high','Cgg_zero','load_proxy')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metrics(y,cols,W):
    ix=lambda k:y[:,cols.index(k)]
    il=ix(old.I3);ih=.5*(ix(old.I1)+ix(old.I2));ch=ix('Cgg_vd0_vg0.65');cz=ix('Cgg_vd0_vg0.00')
    # Ideal f_inv zero/full at endpoint approximation to per-device kit load contribution.
    ld=(30/17)*ch+(38/17)*cz+.15e-18*(W+10)
    p=np.column_stack([il,ih,ch,cz,ld]);assert np.isfinite(p).all() and (p>0).all() and np.isfinite(ix(old.OFF)).all()
    return np.column_stack([np.log10(il),np.log10(ih),ix(old.OFF),np.log10(ch),np.log10(cz),np.log10(ld)])
def masks(y):
    a=(y[:,0]>0)&(y[:,2]<=0)&(y[:,5]<=0)
    return {'primary':a,'both_drive':a&(y[:,1]>0),'Cgg_high_nonworse':a&(y[:,3]<=0)}
def count(m):return {k:int(v.sum())for k,v in m.items()}
def obs_stats(y):
    return {'n':len(y),'signs':{k:[int((y[:,i]>0).sum()),int((y[:,i]==0).sum()),int((y[:,i]<0).sum())]for i,k in enumerate(KEYS)},
            'mean_delta_decade':{k:float(y[:,i].mean())for i,k in enumerate(KEYS)},'median_delta_decade':{k:float(np.median(y[:,i]))for i,k in enumerate(KEYS)},
            'joint':count(masks(y))}
def compare(y,h):
    a,b=masks(y),masks(h);conf={}
    for k in a:
        z,w=a[k],b[k];conf[k]=[int((z&w).sum()),int((~z&w).sum()),int((z&~w).sum()),int((~z&~w).sum())]
    return {'MAE_delta_decade':{k:float(np.mean(abs(y[:,i]-h[:,i])))for i,k in enumerate(KEYS)},'sign_match':{k:int((np.sign(y[:,i])==np.sign(h[:,i])).sum())for i,k in enumerate(KEYS)},'predicted_joint':count(b),'confusion':conf}
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    prior=json.loads((HERE.parent/'task2_observed_offset/aggregate.json').read_text());ref=prev.archive();frozen,sig=prev.prepare(ref);assert sig==prior['pair_sha256'] and sig==(HERE.parent/'task2_observed_offset/PAIR_LOCK.sha256').read_text().strip()
    fp=0.;rec=[];arr={di:{'truth':[],**{a:[]for a in ARMS}}for di in ('official','opposite')}
    for p,(geo,pairs,held,_) in frozen.items():
        d=pd.read_csv(old.KIT/'data'/f'device_train_{p}.csv').sort_values('design_id').reset_index(drop=True)
        assert geo.equals(d[geo.columns]);tr=d.drop(index=held);te=d.iloc[held].copy();hx=te[old.GEO].copy()
        assert set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,hx.to_numpy())))
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58
        pred,err=predictions(tr,hx,cols);assert not err and set(pred)==set(ARMS)
        obs=te[cols].to_numpy();truth=metrics(obs,cols,hx.W.to_numpy());predicted={a:metrics(v[1],cols,hx.W.to_numpy())for a,v in pred.items()}
        for a,b,i in pairs:
            if not i['qualified']:continue
            aa=np.searchsorted(held,a);bb=np.searchsorted(held,b);assert np.array_equal(held[aa],a) and np.array_equal(held[bb],b)
            oldrec=next(z for z in prior['cells']if z['polarity']==p and z['knob']==i['knob'] and z['view']==i['view'])
            for m,z in pred.items():
                gap=metric_diff(old.assess(old.currents(obs,cols),old.currents(z[1],cols),aa,bb),oldrec['results'][m]);assert gap<=1e-10;fp=max(fp,gap)
            row={'polarity':p,'axis':i['knob'],'view':i['view'],'pairs':len(a),'directions':{}}
            for di,f in [('official',1),('opposite',-1)]:
                y=f*(truth[bb]-truth[aa]);arr[di]['truth'].append(y)
                m={}
                for name,z in predicted.items():
                    h=f*(z[bb]-z[aa]);arr[di][name].append(h);m[name]=compare(y,h)
                row['directions'][di]={'observed':obs_stats(y),'models':m}
            rec.append(row)
    assert len(rec)==13 and sum(k['pairs']for k in rec)==206
    axes=[]
    for axis in old.steps:
        rows=[r for r in rec if r['axis']==axis['knob'] and r['view']=='all_legal']
        for di in ('official','opposite'):
            p={r['polarity']:{'pairs':r['pairs'],'observed_joint':r['directions'][di]['observed']['joint']}for r in rows}
            ok=set(p)=={'n','p'} and all(v['observed_joint']['primary']>=.8*v['pairs'] and v['observed_joint']['both_drive']>=.7*v['pairs']for v in p.values())
            axes.append({'axis':axis['knob'],'direction':di,'cells':p,'qualifies_axis_gate':ok})
    pool={}
    for di,s in arr.items():
        y=np.concatenate(s['truth']);assert len(y)==206
        pool[di]={'observed':obs_stats(y),'models':{a:compare(y,np.concatenate(s[a]))for a in ARMS}}
    out={'scope':'Frozen geometry-confounded held device finite secants, observed curves and load interpolation proxies, no actual shared cell, p99, iso-leak FO3 or score','source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'pair_sha256':sig,'prior_all_four_secant_metric_max_abs_diff':fp,'cells':rec,'qualified_cells':13,'memberships':206,'pooled':pool,'axes':axes,'pass_axes_count':sum(v['qualifies_axis_gate']for v in axes),'sign_count_order':['positive','zero','negative'],'confusion_order':['TP','FP','FN','TN']}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'axes':axes,'pooled':pool,'pass_axes_count':out['pass_axes_count']},indent=2))
if __name__=='__main__':main()
