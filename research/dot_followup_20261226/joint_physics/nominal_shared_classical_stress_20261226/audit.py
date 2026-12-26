"""Prelocked unchanged classical shared task covariance on prior ten stress views."""
import os,sys,json,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import importlib.util
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;P=HERE.parent/'nominal_shared_classical_20261226';ROOT=Path.cwd()/'public_recovered'
sys.path.insert(0,str(P))
from baseline import r,c,need,curve_cols,exact_offset,metrics,errors
spec=importlib.util.spec_from_file_location('fixed_joint',P/'audit.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
VIEWS=('lowW','joint','random','lowVth','highVth')
MODELS=a.MODELS;END=a.END
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gitsha(p):
    d=Path(p).read_bytes();return hashlib.sha1(b'blob '+str(len(d)).encode()+b'\0'+d).hexdigest()
def atomic(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def masks(d):
    m={v:r.split(d,v) for v in VIEWS[:3]};m.update(lowVth=(d.Vth0<=d.Vth0.quantile(.2)).to_numpy(),highVth=(d.Vth0>=d.Vth0.quantile(.8)).to_numpy())
    return m
def curve_legacy(m):
    q=m['IdVg_decade']+m['IdVd_relative']
    return {'IV':q/.2,'CV':m['Cgg_relative'],'composite':(q+m['Cgg_relative'])/.3,'p95_Ioff':m['p95_Ioff'],'p95_Ioff_optimism':m['p95_Ioff_optimism']}
def main():
    pub={ROOT/'pilot'/'root_pilot.py':'d6b1dffc7b90a29a7c9c468ac32fe81d0b6ebf32',ROOT/'recovered'/'cubic_pilot.py':'16115719012e6768816accb9d94b5f538d7950a3',
       ROOT/'latent_kernel'/'latent_kernel.py':'7acc2ed0ecc40c76e52cac8f7077bdd786704528',
       ROOT/'task1_vt_offset'/'vt_offset.py':'6e3db03ffe3f69748ce67cce5f7c5bb85d4fde3a',
       ROOT/'task1_vt_offset'/'public_summary.json':'04ce71bb4ac5ee4e3be8a2e733e43117dffb3420'}
    need(all(gitsha(k)==v for k,v in pub.items()),'public source mismatch')
    old=json.loads((ROOT/'task1_vt_offset'/'public_summary.json').read_text())['aggregate']['offset_RBF']
    old_joint=json.loads((P/'aggregate.json').read_text())
    need(old_joint['research_gate'] and old_joint['rho']==.5 and old_joint['alpha']==a.ALPHA==.1 and old_joint['lambda']==a.LAMBDA==.001,'fixed prior joint mismatch')
    allowed={p:(r.KIT/'data'/f'device_train_{p}.csv').resolve() for p in 'np'}
    paths=[*pub,*allowed.values(),P/'audit.py',P/'baseline.py',P/'aggregate.json',P/'LOCK.md',HERE/'LOCK.md',Path(__file__).resolve(),r.KIT/'mbcfet_kit'/'compact.py',r.KIT/'data'/'spec.json']
    before={str(q):sha(q) for q in paths}
    rd=pd.read_csv;reads=[]
    def guarded(path,*aa,**kw):
        q=Path(path).resolve();need(q in set(allowed.values()),'unexpected CSV read');reads.append(q);return rd(path,*aa,**kw)
    pd.read_csv=guarded
    try:
        ds=[pd.read_csv(allowed[p]) for p in 'np'];ms=[];cs=[]
        for p,d in zip('np',ds):
            need(len(d)==1200 and d.design_id.is_unique and not d[r.GEO].duplicated().any() and set(d.type)=={p},'TRAIN contract')
            ms.append(masks(d));cs.append(curve_cols(d))
        need(cs[0]==cs[1],'curve ordering')
        cross=len(set(map(tuple,ds[0][r.GEO].to_numpy()))&set(map(tuple,ds[1][r.GEO].to_numpy())))
        cells={};pool={m:{p:[] for p in 'np'} for m in MODELS};Ys={p:[] for p in 'np'}
        for view in VIEWS:
            start=time.monotonic()
            tr=[d.loc[~m[view]] for d,m in zip(ds,ms)];te=[d.loc[m[view]].sort_values('design_id') for d,m in zip(ds,ms)];hx=[q[r.GEO].copy() for q in te]
            for i,p in enumerate('np'):
                need(len(tr[i])+len(te[i])==1200 and set(tr[i].design_id).isdisjoint(te[i].design_id) and set(map(tuple,tr[i][r.GEO].to_numpy())).isdisjoint(map(tuple,hx[i].to_numpy())),'stress leakage')
            zr=[c.recover(q,col)[0] for q,col in zip(tr,cs)];sh=[r.shares(q) for q in tr]
            ex=[exact_offset(q,g,col,z)[1] for q,g,col,z in zip(tr,hx,cs,zr)]
            ctx=a.data_preparation(tr,hx,zr);sp,sd=a.fit_task(ctx,hx,sh,0.);jt,jd=a.fit_task(ctx,hx,sh,.5)
            for i,p in enumerate('np'):
                y=te[i][cs[i]].to_numpy(float);Ys[p].append(y);name=p+'_'+view
                ff=dict(zip(MODELS,(ex[i],sp[i],jt[i])));mm={}
                for k,f in ff.items():
                    q=errors(y,f);mm[k]=metrics(y,f,q);pool[k][p].append((f,q))
                cells[name]={'train':len(tr[i]),'held':len(te[i]),'metrics':mm,'joint_gates':{ref:a.gate(mm['joint_shared'],mm[ref]) for ref in MODELS[:2]}}
                print(name,'held',len(te[i]),{k:[mm[k][v] for v in END] for k in MODELS},flush=True)
            need(before=={str(q):sha(q) for q in paths},'source/input mutation')
            atomic(HERE/'partial_private.json',{'completed_paired_views':len(cells)//2,'cells':cells,'private_bindings':before,'latest_diagnostics':{'matched_separate':sd,'joint_shared':jd}})
            print('PAIRED_VIEW',view,'seconds',time.monotonic()-start,flush=True)
        memberships=sum(len(x) for p in 'np' for x in Ys[p]);need(memberships==old['memberships']==2137 and len(cells)==10,'historical membership mismatch')
        groups={};equal={}
        for gr,ps in [('all2137','np'),('n','n'),('p','p')]:
            y=np.concatenate([x for p in ps for x in Ys[p]])
            groups[gr]={};equal[gr]={}
            for k in MODELS:
                a0=[v for p in ps for v in pool[k][p]];groups[gr][k]=metrics(y,np.concatenate([v[0] for v in a0]),np.concatenate([v[1] for v in a0]))
                vv=[v['metrics'][k] for name,v in cells.items() if name[0] in ps];equal[gr][k]={q:float(np.mean([z[q] for z in vv])) for q in END+('p95_Ioff_optimism',)}
        cur=curve_legacy(groups['all2137']['original_separate']);eq=curve_legacy(equal['all2137']['original_separate'])
        parity=max(max(abs(cur[k]-old['pooled_memberships_curve'][k]) for k in old['pooled_memberships_curve']),max(abs(eq[k]-old['equal_view_curve'][k]) for k in old['equal_view_curve']))
        need(parity<=1e-10,'old stress curve parity')
        need(set(reads)==set(allowed.values()) and len(reads)==2,'read guard')
        need(before=={str(q):sha(q) for q in paths},'source/input mutation')
        gpool={ref:{k:bool(groups['all2137']['joint_shared'][k]<=.95*groups['all2137'][ref][k]) for k in END} for ref in MODELS[:2]}
        counts={ref:sum(sum(v['joint_gates'][ref].values()) for v in cells.values()) for ref in MODELS[:2]}
        out={'scope':'Unchanged rho=.5 joint classical on ten historical reused nominal TRAIN views, not independent circuit evaluation or score.',
             'complete':True,'held_memberships':memberships,'paired_views':5,'cross_polarity_exact_geometry_overlap_count':cross,
             'unique_held_per_polarity':{p:int(np.logical_or.reduce(list(m.values())).sum()) for p,m in zip('np',ms)},
             'original_public_stress_curve_parity_max_abs_delta':parity,'rho':.5,'alpha':a.ALPHA,'lambda':a.LAMBDA,
             'groups':groups,'equal_views':equal,'cells':cells,'material_pooled_gates':gpool,'per_cell_gate_pass_counts':counts,'per_cell_gate_total_per_comparator':80,
             'research_gate':bool(all(all(x.values()) for x in gpool.values()) and all(v==80 for v in counts.values())),'adopted':False}
        atomic(HERE/'aggregate.json',out);print('COMPLETE',json.dumps({k:v for k,v in out.items() if k!='cells'},allow_nan=False),flush=True)
    finally:pd.read_csv=rd
if __name__=='__main__':main()
