"""Static independent stress-mask counts, source and aggregate gates; no model fit."""
from pathlib import Path
import csv,hashlib,json,math,numpy as np
import verify_classical as b
P=Path(__file__).resolve().parents[1];H=Path(__file__).resolve().parent;Q=P/'nominal_shared_classical_stress_20261226';K=next((P.parent/'track1_in/extracted').glob('*/data/spec.json')).parent
N=0;END=b.END;MODE=b.MODE
def need(ok,k):
    global N
    if not ok:raise AssertionError(k)
    N+=1
def view_counts(pol):
    with (K/f'device_train_{pol}.csv').open(newline='')as f:
        r=csv.reader(f);h=next(r);ix=[h.index(k)for k in ('design_id','type','Lg','Tsh','W','Vth0')]
        ids=[];g=[]
        for v in r:
            i,t,*z=[v[k]for k in ix];need(t==pol,'polarity input');ids.append(i);g.append([float(x)for x in z])
    a=np.array(g);need(a.shape==(1200,4) and np.isfinite(a).all() and len(set(ids))==1200,'input rows')
    random=np.zeros(1200,bool);order=sorted(range(len(ids)),key=lambda i:hashlib.sha256(('ASK2027-full-pilot-v1:'+ids[i]).encode()).hexdigest());random[order[:240]]=True
    masks={'lowW':a[:,2]<=np.quantile(a[:,2],.2),'joint':(a[:,0]<=np.quantile(a[:,0],.3))&(a[:,1]>=np.quantile(a[:,1],.7)),
           'random':random,'lowVth':a[:,3]<=np.quantile(a[:,3],.2),'highVth':a[:,3]>=np.quantile(a[:,3],.8)}
    return {k:int(v.sum())for k,v in masks.items()},int(np.logical_or.reduce(list(masks.values())).sum())
def main():
    a=b.read(Q/'aggregate.json');part=b.read(Q/'partial_private.json');old=b.read(P.parent/'public_recovered/task1_vt_offset/public_summary.json')['aggregate']['offset_RBF']
    for k,v in part['private_bindings'].items():need(b.sha(k)==v,'immutable upstream binding')
    need(a['complete'] and a['paired_views']==part['completed_paired_views']==5 and a['held_memberships']==2137 and a['cross_polarity_exact_geometry_overlap_count']==0,'complete stress contract')
    need((a['rho'],a['alpha'],a['lambda'])==(.5,.1,.001),'fixed same prior model')
    b.compare(part['cells'],a['cells'])
    ct={ref:0 for ref in MODE[:2]};strict={ref:{k:0 for k in END}for ref in MODE[:2]};nrows=0
    for pol in 'np':
        vv,n=view_counts(pol);need(n==a['unique_held_per_polarity'][pol],'independent unique held membership')
        for v,n in vv.items():
            z=a['cells'][pol+'_'+v];need(z['held']==n and z['train']==1200-n,'independent view size');nrows+=n
            mm=z['metrics'];need(set(mm)==set(MODE),'three arms')
            for m in mm.values():b.vals(m,n)
            for ref in MODE[:2]:
                g=b.gates(mm['joint_shared'],mm[ref]);need(g==z['joint_gates'][ref],'recompute per-cell gate')
                ct[ref]+=sum(g.values())
                for k in END:strict[ref][k]+=mm['joint_shared'][k]<mm[ref][k]
    need(nrows==2137 and len(a['cells'])==10 and ct==a['per_cell_gate_pass_counts']==dict.fromkeys(MODE[:2],80),'80/80 vs both')
    need(all(all(x==10 for x in v.values())for v in strict.values()),'all 40 strict endpoint reductions vs both')
    for gr,pols in [('all2137','np'),('n','n'),('p','p')]:
        ref=[v for k,v in a['cells'].items()if k[0]in pols];total=sum(z['held']for z in ref)
        for arm in MODE:
            m=a['groups'][gr][arm];eq=a['equal_views'][gr][arm];b.vals(m,total)
            for k in END[:3]:need(b.near(m[k],sum(z['metrics'][arm][k]*z['held']for z in ref)/total),'membership-weighted mean pooling')
            for k in (*END,'p95_Ioff_optimism'):
                xs=[z['metrics'][arm][k]for z in ref];need(b.near(eq[k],sum(xs)/len(xs)),'equal view mean pooling')
            for th,q in m['thresholds'].items():
                for k,x in q.items():need(x==sum(z['metrics'][arm]['thresholds'][th][k]for z in ref),'membership count pooling')
    def legacy(m):
        t=m['IdVg_decade']+m['IdVd_relative']
        return dict(IV=t/.2,CV=m['Cgg_relative'],composite=(t+m['Cgg_relative'])/.3,p95_Ioff=m['p95_Ioff'],p95_Ioff_optimism=m['p95_Ioff_optimism'])
    g=a['groups']['all2137'];e=a['equal_views']['all2137']
    x=legacy(g['original_separate']);y=legacy(e['original_separate'])
    parity=max(max(abs(x[k]-v)for k,v in old['pooled_memberships_curve'].items()),max(abs(y[k]-v)for k,v in old['equal_view_curve'].items()))
    need(abs(parity-a['original_public_stress_curve_parity_max_abs_delta'])<=1e-14 and parity<=1e-10,'historical legacy metric parity')
    gg={k:{q:g['joint_shared'][q]<=.95*g[k][q]for q in END}for k in MODE[:2]}
    need(gg==a['material_pooled_gates'] and all(all(v.values())for v in gg.values()) and a['research_gate'] is True and a['adopted'] is False,'material stress research PASS not adopted')
    out={'scope':'Independent static masks derived from authorized feature columns, stress aggregate gate arithmetic and prior public metric parity, reused overlapping held memberships; no new model fit or independent hidden validation',
         'checks':N+b.N,'all_pass':True,'memberships':nrows,'unique_held_per_polarity':a['unique_held_per_polarity'],'old_stress_public_parity_max_abs_delta':parity,
         'gate_counts':ct,'strict_reduction_counts':strict,
         'relative_reduction_vs_matched_pct':{q:100*(1-g['joint_shared'][q]/g['matched_separate'][q])for q in END},'research_gate':True,'adopted':False}
    (H/'stress_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
