"""Direct observed raw CP level OLS association accounting; no predictive model/simulator."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
B=HERE.parent
sys.path.insert(0,str(B/'task2_observed_partial_association_20261226'))
import observed_partial as prev
from scipy.stats import spearmanr
R=['Rc','Rv','Rx'];C=['Cgc','Cfr','Cis'];OBS='Cgg_vd0_vg0.65'
RAW=R+C+['Cint',OBS]
TOTAL={'Rs':R, 'Cside':C, 'C_budget':['Cint','2Cgc','2Cfr','2Cis'], 'Cgg_observed':['Cgg_observed']}
ORDER=prev.knobs
# Single OLS matrix with distinct per-group CP denominators.
def matrix(d,broad):
    r=d[R].to_numpy(float);c=d[C].to_numpy(float);ci=d[['Cint']].to_numpy(float);b=np.concatenate((ci,2*c),axis=1)
    mats={'Rs':r,'Cside':c,'C_budget':b,'Cgg_observed':d[[OBS]].to_numpy(float)}
    out=[];col={}
    for t,a in mats.items():
        z=a.sum(1)
        div=float(z[broad].mean())
        assert np.isfinite(div) and div>0
        labels=TOTAL[t]
        # Each observed Cgg is included once only, label equal to total.
        if len(labels)==1:
            up=100*z[:,None]/div
            col[t]=(len(out),{t:len(out)})
            out.append(up)
        else:
            start=sum(b.shape[1] for b in out)
            up=100*np.column_stack((z,a))/div
            col[t]=(start,{v:start+1+i for i,v in enumerate(labels)})
            out.append(up)
    # Fix index for singleton after summing varying blocks.
    pos=sum(a.shape[1] for a in out[:-1]);col['Cgg_observed']=(pos,{'Cgg_observed':pos})
    m=np.column_stack(out);assert np.isfinite(m).all()
    return m,col
def calculate(x,y):
    sd=x.std(0)
    z=np.column_stack((np.ones(len(x)),(x-x.mean(0))/sd))
    slopes=np.linalg.lstsq(z,y,rcond=None)[0][1:,:]/sd[:,None]
    # same all-eight design; Vth0 only nuisance
    return slopes[prev.idx,:]*prev.signed_steps[prev.idx,None]
def summary(z):
    # first item = full group, rest deterministic five deletes
    q=np.asarray(z,float);v=float(q[0]);abslo,abshi=float(abs(q).min()),float(abs(q).max())
    stable=bool(np.all(np.sign(q)==np.sign(v)))
    return {'signed_step_pct_point':v,'all_delete_range_pct_point':[float(q.min()),float(q.max())],
      'all_delete_abs_range_pct_point':[abslo,abshi],'stable_sign':stable,
      'stable_material_sign':bool(stable and abslo>=1.)}
def rank(v):return [ORDER[i] for i in np.argsort(-abs(v),kind='stable')]
def run_group(x,y,ids,col):
    support=prev.support(x)
    if not support['supported']:return {'support':support}
    f=prev.partition(ids); ds=[prev.support(x[f!=i]) for i in range(5)]
    if not all(v['supported']for v in ds):return {'support':{**support,'supported':False,'reason':'delete-fold support failed'},'delete_support':ds}
    stacked=np.stack([calculate(x,y)]+[calculate(x[f!=i],y[f!=i])for i in range(5)])
    result={};err=0.
    for t,(s,sc) in col.items():
        z=stacked[:,:,s];ax=stacked[:,:,list(sc.values())]
        e=float(np.max(abs(z-ax.sum(-1))))
        assert e<=1e-9; err=max(err,e)
        rr=rank(z[0]);ti=set(rr[:3])
        result[t]={'rank_abs_total':rr,'stable_top3_total':all(set(rank(a)[:3])==ti for a in z),
                   'by_knob':{}}
        components=list(sc)
        for j,k in enumerate(ORDER):
            idx=np.argsort(-np.abs(ax[:,j,:]),axis=-1,kind='stable')[:,0]
            o={'total':summary(z[:,j]),
               'components':{c:summary(ax[:,j,i])for i,c in enumerate(components)},
               'major_abs_component':components[idx[0]],'major_abs_component_stable':bool((idx==idx[0]).all())}
            result[t]['by_knob'][k]=o
    return {'support':support,'delete_min_n':min(v['n']for v in ds),'delete_max_cond':max(v['condition_number']for v in ds),
      'delete_min_sd_step':min(v['min_SD_in_step_units']for v in ds),'max_same_design_additivity_abs_pp':err,'effects':result}
def cross(b,l):
    if not b['support']['supported'] or not l['support']['supported']:return {'status':'ABSTAIN'}
    out={}
    for t in TOTAL:
        u,v=b['effects'][t],l['effects'][t]
        changes=[];reversal=[]
        for k in ORDER:
            xx,yy=u['by_knob'][k],v['by_knob'][k]
            for c,i,j in [('total',xx['total'],yy['total'])]+[(c,xx['components'][c],yy['components'][c]) for c in TOTAL[t] if len(TOTAL[t])>1]:
                a0,a1=i['all_delete_abs_range_pct_point'];b0,b1=j['all_delete_abs_range_pct_point']
                if i['stable_material_sign'] and j['stable_material_sign'] and np.sign(i['signed_step_pct_point'])!=np.sign(j['signed_step_pct_point']):
                    reversal.append({'knob':k,'component':c})
                if max(a0,b0)>=2*min(a1,b1) and max(a0,b0)-min(a1,b1)>=1:
                    changes.append({'knob':k,'component':c,'direction':'local_larger' if b0>=a0 else 'broad_larger'})
        out[t]={'stable_material_sign_reversals':reversal,'stable_material_magnitude_changes':changes,
         'absolute_total_rank_spearman':float(spearmanr([u['rank_abs_total'].index(k) for k in ORDER],[v['rank_abs_total'].index(k) for k in ORDER]).statistic),
         'total_top3_overlap':len(set(u['rank_abs_total'][:3])&set(v['rank_abs_total'][:3])),
         'both_stable_top3_total':bool(u['stable_top3_total'] and v['stable_top3_total'])}
    return out
def with_quartile(a,quart):
   agree=0; pairs=0;mismatch=[]
   for t in TOTAL:
    for k in ORDER:
      o=a['effects'][t]['by_knob'][k];q=quart['knob_results'][k]['contrasts'][t]
      s=float(np.sign(prev.steps[k]))
      for c,i,j in [('total',o['total'],q['legal_total_pct'])]+[(c,o['components'][c],q['legal_component_pct'][c])for c in TOTAL[t] if len(TOTAL[t])>1]:
         if abs(j)>=5 and i['stable_material_sign']:
             pairs+=1
             ok=np.sign(i['signed_step_pct_point'])==np.sign(s*j)
             agree+=int(ok)
             if not ok:mismatch.append({'total':t,'knob':k,'component':c,'signed_quartile_pct_point':float(j*s),'adjusted_step_pct_point':i['signed_step_pct_point']})
   return {'pairs_material_both':pairs,'sign_agree':agree,'mismatches':mismatch}
def one(p,quart):
    d=pd.read_csv(prev.KIT/'data'/f'device_train_{p}.csv',usecols=['design_id','type']+prev.ks+RAW)
    assert len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all()
    x,g,_=prev.masks(d);assert {k:int(v.sum())for k,v in g.items()}==prev.expected[p]
    y0=d[RAW].to_numpy(float);assert np.isfinite(y0).all() and (y0>0).all()
    y,col=matrix(d,g['full'])
    ans={k:run_group(x[b],y[b],d.design_id.to_numpy()[b],col)for k,b in g.items()}
    assert ans['full']['support']['supported']
    return {'groups':ans,'broad_local':{k:cross(ans['full'],ans[k])for k in ('r065','r075','r085')},
            'quartile_signs':with_quartile(ans['full'],quart)}
def main():
    last=json.loads((B/'nominal_parasitic_components_20261226'/'aggregate.json').read_text())['by_pol']
    r={p:one(p,last[p])for p in 'np'}
    out={'scope':'provided reported nominal CP raw-level linear descriptive association; normalized full legal means, all 8 input nuisance, actual signed step; no predictor/simulator/official isolated effect or CP truth',
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
      'by_pol':r}
    p=HERE/'aggregate.json';assert not p.exists()
    p.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for pol,v in r.items():
        print(pol,'support',{k:g['support']for k,g in v['groups'].items()})
        for g,m in v['groups'].items():
            if m['support']['supported']:
                print(pol,g,'max additivity',m['max_same_design_additivity_abs_pp'])
                for t in TOTAL:
                    k=m['effects'][t]
                    print(t,{x:round(k['by_knob'][x]['total']['signed_step_pct_point'],4)for x in ORDER})
        print('quartile comparisons',v['quartile_signs'])
        print('broad-local',v['broad_local'])
if __name__=='__main__':main()
