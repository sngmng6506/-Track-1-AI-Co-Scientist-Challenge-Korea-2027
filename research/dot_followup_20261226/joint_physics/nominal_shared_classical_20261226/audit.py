"""Matched shared vs separate n/p classical 7-latent nominal device audit."""
import os,sys,json,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from baseline import r,c,need,folds,curve_cols,exact_offset,metrics,errors
HERE=Path(__file__).resolve().parent;ROOT=Path.cwd()/'public_recovered'
ALPHA,LAMBDA=.1,.001
MODELS=('original_separate','matched_separate','joint_shared')
END=('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gitsha(p):
    d=Path(p).read_bytes();return hashlib.sha1(b'blob '+str(len(d)).encode()+b'\0'+d).hexdigest()
def atomic(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def task_features(x,t,rho):
    return np.column_stack([np.sqrt(rho)*x,np.sqrt(1-rho)*x*(t==0)[:,None],np.sqrt(1-rho)*x*(t==1)[:,None]])
def kernel_task(k,i,j,rho):
    return k*np.where(i[:,None]==j[None,:],1.,rho)
def data_preparation(tr,hx,z):
    a=pd.concat(tr,ignore_index=True);b=pd.concat(hx,ignore_index=True)
    t=np.repeat([0,1],[len(q) for q in tr]);h=np.repeat([0,1],[len(q) for q in hx])
    sx=StandardScaler().fit(r.feature_raw(a));x=sx.transform(r.feature_raw(a));xh=sx.transform(r.feature_raw(b))
    poly=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(poly.transform(x))
    F=sp.transform(poly.transform(x));H=sp.transform(poly.transform(xh));sc=[];Y=[]
    for i,q in enumerate(tr):
        v=np.exp(z[i][:,0])-q.Vth0.to_numpy();zz=z[i]-c.offset(q,True);zz[:,0]=v
        sy=StandardScaler().fit(zz);sc.append(sy);Y.append(sy.transform(zz))
        m=F[t==i].mean(axis=0);F[t==i]-=m;H[h==i]-=m
    Y=np.concatenate(Y);need(Y.shape==(len(a),7) and np.isfinite(Y).all(),'target normalization')
    dist=pdist(x);ell=float(np.median(dist[dist>0]));need(np.isfinite(ell) and ell>0,'kernel scale')
    K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell**2));Kh=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell**2))
    return dict(F=F,H=H,Y=Y,t=t,h=h,sc=sc,K=K,Kh=Kh,ell=ell)
def fit_task(ctx,hx,sh,rho):
    F,H,Y,t,h=ctx['F'],ctx['H'],ctx['Y'],ctx['t'],ctx['h']
    ft=task_features(F,t,rho);fh=task_features(H,h,rho)
    mdl=Ridge(alpha=ALPHA,fit_intercept=False).fit(ft,Y)
    pred=mdl.predict(fh);e=Y[:,0]-mdl.predict(ft)[:,0]
    need(np.isfinite(pred).all() and np.isfinite(e).all(),'ridge finite')
    K=kernel_task(ctx['K'],t,t,rho);Kh=kernel_task(ctx['Kh'],h,t,rho)
    K.flat[::len(K)+1]+=LAMBDA;sol=cho_solve(cho_factor(K,lower=True,check_finite=True),e,check_finite=True)
    delta=float(np.max(np.abs(K@sol-e)));need(delta<=1e-8,'kernel normal residual')
    pred[:,0]+=Kh@sol
    out=[]
    for i,q in enumerate(hx):
        zz=ctx['sc'][i].inverse_transform(pred[h==i]);v=q.Vth0.to_numpy()+zz[:,0];need(np.all(np.isfinite(v)&(v>1e-9)&(v<2.)),'threshold domain')
        zz[:,0]=np.log(v);zz+=c.offset(q,True)
        # offset coordinate0 is zero; keep polarity-specific train share.
        cp=r.decode(zz,q.W.to_numpy(),sh[i]);need(all(np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in r.CP_KEYS) and (cp['n']>=1).all(),'physical CP')
        out.append(r.forward(zz,q.W.to_numpy(),sh[i]))
    return out,{'rho':rho,'ell':ctx['ell'],'kernel_normal_eq_max_abs_residual':delta,'target_train_rows':len(t),'ridge_kernel_columns':ft.shape[1]}
def gate(a,b):
    g={k:bool(a[k]<=1.05*b[k]) for k in END}
    g['optimism']=bool(a['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-12)
    for v in b['thresholds']:g['false_safe_'+v]=a['thresholds'][v]['false_safe']<=b['thresholds'][v]['false_safe']
    q=a['compatibility'];g['physical']=not q['invalid'] and not any(q['negative_increment_rows'].values()) and not q['same_bias_endpoint_gt_1e_8_rows']
    return g
def main():
    public={
       ROOT/'pilot'/'root_pilot.py':'d6b1dffc7b90a29a7c9c468ac32fe81d0b6ebf32',
       ROOT/'recovered'/'cubic_pilot.py':'16115719012e6768816accb9d94b5f538d7950a3',
       ROOT/'task1_vt_offset_oof'/'vt_offset_oof.py':'ad64b80198bff8fb041b23da1d0cddd459160aed',
       ROOT/'task1_oof'/'task1_oof.py':'5d0a6ccaf546327a82b85980996f13ed83d59dd8',
       ROOT/'latent_kernel'/'latent_kernel.py':'7acc2ed0ecc40c76e52cac8f7077bdd786704528',
       ROOT/'task1_vt_offset_oof'/'public_summary.json':'82455ea7a8ad571c208c53e8b3bd7c8066f689ea'}
    need(all(gitsha(k)==v for k,v in public.items()),'public source mismatch')
    old=json.loads((ROOT/'task1_vt_offset_oof'/'public_summary.json').read_text())['aggregate']['offset_RBF']
    allowed={p:(r.KIT/'data'/f'device_train_{p}.csv').resolve() for p in 'np'}
    paths=[*allowed.values(),*public,HERE/'LOCK.md',HERE/'baseline.py',Path(__file__).resolve(),r.KIT/'mbcfet_kit'/'compact.py',r.KIT/'data'/'spec.json']
    before={str(q):sha(q) for q in paths}
    rd=pd.read_csv;reads=[]
    def guard(path,*a,**kw):
        q=Path(path).resolve();need(q in set(allowed.values()),'unexpected CSV read');reads.append(q);return rd(path,*a,**kw)
    pd.read_csv=guard
    try:
        ds=[pd.read_csv(allowed[p]) for p in 'np'];fs=[];cs=[]
        for p,d in zip('np',ds):
            need(len(d)==1200 and d.design_id.is_unique and not d[r.GEO].duplicated().any() and set(d.type)=={p},'TRAIN contract')
            fs.append(folds(d,p));cs.append(curve_cols(d))
        need(cs[0]==cs[1],'polarity curve order')
        cross=len(set(map(tuple,ds[0][r.GEO].to_numpy()))&set(map(tuple,ds[1][r.GEO].to_numpy())))
        cells={};pool={m:{p:[] for p in 'np'} for m in MODELS};Ys={p:[] for p in 'np'};seen=set()
        for j in range(5):
            start=time.monotonic();tr=[d.loc[ff!=j] for d,ff in zip(ds,fs)];te=[d.loc[ff==j] for d,ff in zip(ds,fs)]
            hx=[d[r.GEO].copy() for d in te]
            for i,p in enumerate('np'):
                need((len(tr[i]),len(te[i]))==(960,240) and set(tr[i].design_id).isdisjoint(te[i].design_id) and set(map(tuple,tr[i][r.GEO].to_numpy())).isdisjoint(map(tuple,hx[i].to_numpy())),'fold leak')
                ids={(p,k) for k in te[i].design_id};need(not seen&ids,'duplicate held');seen|=ids
            zr=[c.recover(q,col)[0] for q,col in zip(tr,cs)];sh=[r.shares(q) for q in tr]
            exact=[exact_offset(q,g,col,z)[1] for q,g,col,z in zip(tr,hx,cs,zr)]
            ctx=data_preparation(tr,hx,zr)
            sep,sd=fit_task(ctx,hx,sh,0.);joint,jd=fit_task(ctx,hx,sh,.5)
            di={'matched_separate':sd,'joint_shared':jd}
            for i,p in enumerate('np'):
                # Only here open outer labels after all arms fit.
                Y=te[i][cs[i]].to_numpy(float);Ys[p].append(Y);name=p+'_'+str(j)
                ff=dict(zip(MODELS,(exact[i],sep[i],joint[i])));mm={}
                for k,f in ff.items():
                    q=errors(Y,f);mm[k]=metrics(Y,f,q);pool[k][p].append((f,q))
                go={k:gate(mm['joint_shared'],mm[k]) for k in MODELS[:2]}
                cells[name]={'train':960,'held':240,'metrics':mm,'joint_gates':go}
                print(name,{k:[mm[k][v] for v in END] for k in MODELS},flush=True)
            need(before=={str(q):sha(q) for q in paths},'input/source mutation')
            atomic(HERE/'partial_private.json',{'completed_paired_folds':j+1,'cells':cells,'private_bindings':before,'latest_diagnostics':di})
            print('PAIRED_FOLD',j,'seconds',time.monotonic()-start,flush=True)
        need(len(seen)==2400 and len(cells)==10,'incomplete')
        groups={}
        for gr,ps in [('all2400','np'),('n1200','n'),('p1200','p')]:
            Y=np.concatenate([x for p in ps for x in Ys[p]])
            groups[gr]={}
            for k in MODELS:
                a=[v for p in ps for v in pool[k][p]]
                groups[gr][k]=metrics(Y,np.concatenate([v[0] for v in a]),np.concatenate([v[1] for v in a]))
        orig=groups['all2400']['original_separate']
        oldkeys=END+('p95_Ioff_optimism','illustrative_linear_score')
        parity=max(abs(orig[k]-old[k]) for k in oldkeys)
        need(parity<=1e-10 and orig['thresholds']==old['thresholds'],'published aggregate parity')
        need(orig['compatibility']==old['compatibility'],'published compatibility parity')
        need(set(reads)==set(allowed.values()) and len(reads)==2,'CSV read guard')
        mg={ref:{k:bool(groups['all2400']['joint_shared'][k]<=.95*groups['all2400'][ref][k]) for k in END} for ref in MODELS[:2]}
        passcounts={ref:sum(sum(v['joint_gates'][ref].values()) for v in cells.values()) for ref in MODELS[:2]}
        out={'scope':'Actual supplied nominal TRAIN every row once historical paired fivefold; matched common geometry scaling shared task covariance vs separate; not hidden score, fresh independent data or circuit decision.',
             'complete':True,'held_rows':2400,'paired_folds':5,'cross_polarity_exact_geometry_overlap_count':cross,'models':MODELS,'rho':.5,'alpha':ALPHA,'lambda':LAMBDA,
             'published_original_aggregate_max_abs_delta':parity,'original_compatibility_thresholds_exact':True,
             'groups':groups,'cells':cells,'material_pooled_gates':mg,'per_cell_gate_pass_counts':passcounts,'per_cell_gate_total_per_comparator':80,
             'research_gate':bool(all(all(q.values()) for q in mg.values()) and all(v==80 for v in passcounts.values())),'adopted':False}
        atomic(HERE/'aggregate.json',out);print('COMPLETE',json.dumps({k:v for k,v in out.items() if k not in ('cells',)},allow_nan=False),flush=True)
    finally:pd.read_csv=rd
if __name__=='__main__':main()
