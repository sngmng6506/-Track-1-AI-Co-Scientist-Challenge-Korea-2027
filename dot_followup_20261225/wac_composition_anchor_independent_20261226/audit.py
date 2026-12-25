"""Independent fixed A/B nominal composition anchor WAC observed-label transfer."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path[:0]=[str(P/k)for k in ('task1_vt_offset','latent_kernel','delivery','pilot')]
import offset_checkpoint_export as ock
from root_pilot import KIT,GEO
from mbcfet_kit import compact as c
KEYS=list(c.CP_KEYS)
R=['Rc','Rv','Rx'];C=['Cgc','Cfr','Cis']
FROZEN=[KEYS.index(k)for k in ('Vt0','dibl','n','K')]
CI=KEYS.index('Cint')
NI=KEYS.index('n')
VIEWS=('low','high','random','random_new')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def req(z,m='requirement failure'):
    if not bool(z):raise ValueError(m)
def geom(d):
    z=d[GEO].to_numpy(float).copy()
    ii=[0,1,2,3,4,7];req(np.isfinite(z).all() and (z[:,ii]>0).all(),'invalid positive geometry')
    z[:,ii]=np.log(z[:,ii]);return z
def encode(cp):
    a=np.column_stack([cp[k]for k in KEYS]);a[:,NI]-=1
    req(np.isfinite(a).all() and (a>0).all(),'invalid CP target');return np.log(a)
def decode(z,w):
    q=np.exp(z);q[:,NI]+=1
    req(np.isfinite(q).all() and (q>0).all() and (q[:,NI]>1).all(),'invalid CP prediction')
    d=c.finalize(dict(zip(KEYS,q.T)),w)
    req(np.all((d['Vt0']>1e-9)&(d['Vt0']<2.)),'invalid strict threshold')
    return d
def read_subset(path,cols,mask=None):
    # Input rows frozen first. WAC response reads restricted to the exact fold membership.
    if mask is None:return pd.read_csv(path,usecols=cols)
    skip=np.flatnonzero(~mask)+1
    return pd.read_csv(path,usecols=cols,skiprows=skip.tolist())
def panel(d,label,p):
    if label=='low':return d.wac.to_numpy()<=d.wac.quantile(.2)
    if label=='high':return d.wac.to_numpy()>=d.wac.quantile(.8)
    tag='ASK-WAC-RESTRICT-v1'if label=='random_new'else 'ASK-WAC-ANCHOR-v1'
    order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f'{tag}:{p}:{d.design_id.iloc[i]}'.encode()).digest())
    h=np.zeros(len(d),bool);h[order[:160]]=True;return h
def head(x,xh,cp):
    f=cp/cp.sum(1,keepdims=True)
    sx=StandardScaler().fit(x);u=sx.transform(x);v=sx.transform(xh)
    poly=PolynomialFeatures(2,include_bias=False).fit(u)
    a=poly.transform(u);b=poly.transform(v)
    sp=StandardScaler().fit(a)
    y=np.log(f[:,:2]/f[:,2,None])
    z=Ridge(alpha=1.,fit_intercept=True).fit(sp.transform(a),y).predict(sp.transform(b))
    z=np.column_stack([z,np.zeros(len(xh))]);e=np.exp(z-z.max(1,keepdims=True));out=e/e.sum(1,keepdims=True)
    req(np.isfinite(out).all() and (out>0).all() and np.allclose(out.sum(1),1,rtol=0,atol=1e-14),'invalid share')
    return out
def nominal_B(a,r,w,W):
    b={k:v.copy()for k,v in a.items()};diag={}
    for names,total,F in ((R,'Rs',r),(C,'Cside',w)):
        x=a[total]
        u=x[:,None]*F[:,:2]
        z=np.column_stack([u,x-(u[:,0]+u[:,1])])
        req(np.isfinite(z).all() and (z>0).all(),'invalid reallocation')
        for j,k in enumerate(names):b[k]=z[:,j].copy()
        q=(z[:,0]+z[:,1])+z[:,2];err=float(np.max(abs(q/x-1)))
        req(err<=1e-15,'rounding tolerance')
        diag[total]={'exact_resum_count':int((q==x).sum()),'max_rel':err}
    req(all(np.array_equal(a[k],b[k])for k in a if k not in R+C),'nonshare or stored total changed')
    fin=c.finalize({k:b[k]for k in KEYS},W)
    for total in ('Rs','Cside'):req(np.max(abs(fin[total]/a[total]-1))<=1e-15,'re-finalize differs')
    return b,diag
def depth_features(x,w):
    x1=np.column_stack([np.ones(len(x)),x])
    return np.column_stack([x1*w[:,None],x1*(w[:,None]**2),x1*(w[:,None]**3)])
def transfer(base,zt,X,w,h):
    t=~h
    sx=StandardScaler().fit(X[t]);x=sx.transform(X[t]);xh=sx.transform(X[h])
    y=zt-base[t];scale=y.std(0)
    req(np.isfinite(scale).all()and(scale>0).all(),'invalid WAC residual scale')
    md=Ridge(alpha=.1,fit_intercept=False).fit(depth_features(x,w[t]),y/scale)
    correction=md.predict(depth_features(xh,w[h]))*scale
    zero=md.predict(depth_features(xh,np.zeros(h.sum())))*scale
    req(np.array_equal(zero,np.zeros_like(zero)),'nonzero zero-depth residual')
    pred=base[h]+correction
    pred[:,FROZEN]=base[h][:,FROZEN]
    zz=base[h]+zero
    req(np.array_equal(zz,base[h]),'zero-depth encoded closure')
    req(np.array_equal(pred[:,FROZEN],base[h][:,FROZEN]),'frozen core changed')
    return pred,correction,zz
def scores(cp,truth,d):
    pr=c.extract(cp);obs=c.extract(truth)
    y=d[['Ion','Ioff']].to_numpy(float);z=np.column_stack([pr['Ion'],pr['Ioff']])
    req(np.isfinite(y).all() and (y>0).all() and np.isfinite(z).all() and (z>0).all(),'invalid observed/pred endpoint')
    req(np.isfinite(pr['Ieff']).all() and (pr['Ieff']>0).all(),'invalid drive proxy')
    rel=lambda a,b:float(np.mean(np.abs(a-b)/b))
    e=np.log10(z)-np.log10(y)
    legacy={'ion_mare':rel(z[:,0],y[:,0]),'ioff_log_mae':float(np.mean(abs(e[:,1]))),
       'Rs_mare':rel(cp['Rs'],truth['Rs']),'Cside_mare':rel(cp['Cside'],truth['Cside']),'Cint_mare':rel(cp['Cint'],truth['Cint']),
       'Ieff_cp_proxy_mare':rel(pr['Ieff'],obs['Ieff']),
       'self_polarity_delay_cp_proxy_mare':rel(c.logic_metrics(cp,cp)['tpd'],c.logic_metrics(truth,truth)['tpd'])}
    direct={'rows':len(y),'invalid_currents':0}
    for j,k in enumerate(('Ion','Ioff')):
        direct[k+'_log_MAE']=float(abs(e[:,j]).mean())
        direct[k+'_p95_abs_log']=float(np.quantile(abs(e[:,j]),.95))
        direct[k+'_MARE']=float(abs(z[:,j]/y[:,j]-1).mean())
        direct[k+'_mean_signed_log_error']=float(e[:,j].mean())
    direct['Ioff_p95_optimistic_log']=float(np.quantile(np.maximum(-e[:,1],0),.95))
    return legacy,direct
def main():
    # Verify archive source/lock hashes before data label parsing.
    base=P/'task1_vt_offset'/'checkpoint_private'
    pa=P/'wac_offset_transfer';pb=P/'wac_restricted';pc=P/'wac_stage_reuse_20261226'
    old=json.loads((pa/'aggregate.json').read_text());oo=json.loads((P/'nominal_composition_head_20261226/aggregate.json').read_text())
    req(sha(pa/'wac_offset_transfer.py')==old['source_sha256'],'old WAC source hash')
    req(sha(pb/'wac_restricted.py')==old['prior_wac_restricted_source_sha256'],'old WAC restricted source hash')
    req(sha(P/'task1_vt_offset/offset_circuit_model.py')==old['offset_circuit_model_sha256'],'old nominal offset source hash')
    req(sha(P/'nominal_composition_head_20261226/head.py')==oo['source_sha256'] and sha(P/'nominal_composition_head_20261226/LOCK.md')==oo['lock_sha256'],'composition lock/source hash')
    req(oo['quad_primary_cells_passing']==4 and oo['quad_primary_folds_noninferior']==20,'nominal OOF gate')
    reuse=json.loads((pc/'aggregate.json').read_text());req(reuse['aggregate']['metric_max_abs_delta']<=1e-13,'prior replay parity')
    prior_manifest=json.loads((pc/'PRIVATE_INPUT_SHA.json').read_text())
    for name,digest in prior_manifest.items():
        path=(P/name)if (P/name).is_file() else (KIT/name)
        req(path.is_file() and sha(path)==digest,'prior stage-reuse manifest mismatch')
    paths={p:{'nom':KIT/'data'/f'device_train_{p}.csv','wac':KIT/'data'/f'wac_train_{p}.csv'}for p in 'np'}
    source_files=[P/'wac_composition_anchor_transfer_20261226/LOCK.md',pa/'wac_offset_transfer.py',pa/'aggregate.json',pb/'wac_restricted.py',pb/'aggregate.json',pc/'aggregate.json',pc/'PRIVATE_INPUT_SHA.json',P/'nominal_composition_head_20261226/head.py',P/'nominal_composition_head_20261226/LOCK.md',P/'nominal_composition_head_20261226/aggregate.json',base/ock.BASE_NAME,base/ock.OFFSET_NAME,*[z for vv in paths.values()for z in vv.values()]]
    initial={x:sha(x)for x in source_files}
    # Independent geometry-only all-fold preparse and lock.
    geometry={};private={};members={}
    for p,pp in paths.items():
        nt=read_subset(pp['nom'],['design_id',*GEO]);wg=read_subset(pp['wac'],['design_id',*GEO,'wac'])
        req(len(nt)==1200 and nt.design_id.is_unique and len(wg)==800 and wg.design_id.is_unique,'row/id contract')
        N=set(map(tuple,nt[GEO].to_numpy()));W=set(map(tuple,wg[GEO].to_numpy()))
        req(len(N)==1200 and len(W)==800 and not N&W and not set(nt.design_id)&set(wg.design_id),'overlapping geometry or IDs')
        req(wg.wac.between(0,1).all(),'bad wac')
        f={lab:panel(wg,lab,p)for lab in VIEWS}
        for lab,h in f.items():
            req(h.sum()==160 and not set(map(tuple,wg.loc[h,GEO].to_numpy()))&set(map(tuple,wg.loc[~h,GEO].to_numpy())),'held split changed')
            members[p+'_'+lab]={'train':int((~h).sum()),'held':int(h.sum()),'geometry_id_disjoint':True}
            private[p+'_'+lab]=hashlib.sha256('\n'.join(map(str,wg.loc[h,'design_id'].tolist())).encode()).hexdigest()
        x=geom(nt);wx=geom(wg);sc=StandardScaler().fit(x);xx=sc.transform(x);ww=sc.transform(wx)
        di=cdist(xx,xx);np.fill_diagonal(di,np.inf);q90=float(np.quantile(di.min(1),.9))
        near=cdist(ww,xx).min(1)<=q90
        geometry[p]={'nom':nt,'wac':wg,'x':x,'wx':wx,'folds':f,'support_near_q90':int(near.sum()),'nominal_wac_exact_overlap':0,'nominal_WAC_id_overlap':0}
    (HERE/'PRIVATE_GEOMETRY_MASK_SHA.json').write_text(json.dumps(private,indent=2)+'\n')
    (HERE/'PRIVATE_INPUT_SHA.json').write_text(json.dumps({str(k):v for k,v in initial.items()},indent=2)+'\n')
    # Existing nominal carrier strictly loaded with CSV guard during load/calls.
    rd=pd.read_csv;pd.read_csv=lambda *a,**kw: (_ for _ in ()).throw(AssertionError('unexpected model CSV read/refit'))
    try:
        model,meta,_=ock.load(base)
        bases={p:model({k:gg['wac'][k].to_numpy()for k in GEO},p)for p,gg in geometry.items()}
    finally:
        pd.read_csv=rd
    results={};lineages={}
    for p,pp in paths.items():
        gg=geometry[p];nt=gg['nom'];wg=gg['wac'];X=gg['wx'];w=wg.wac.to_numpy()
        nl=read_subset(pp['nom'],['design_id',*R,*C])
        req(nl.design_id.equals(nt.design_id),'nominal label order')
        z1=nl[R].to_numpy(float);z2=nl[C].to_numpy(float)
        req(np.isfinite(z1).all() and (z1>0).all() and np.isfinite(z2).all() and (z2>0).all(),'invalid nominal CP')
        rr=head(gg['x'],X,z1);cc=head(gg['x'],X,z2)
        a=bases[p];b,diag=nominal_B(a,rr,cc,wg.W.to_numpy())
        zA,zB=encode(a),encode(b)
        req(np.array_equal(zA[:,FROZEN],zB[:,FROZEN]),'anchor freeze mismatch')
        lineages[p]={'rows_nominal':len(nt),'rows_WAC':len(wg),'nominal_WAC_geometry_overlap':0,'nominal_WAC_id_overlap':0,
          'nominal_support_NN_q90_count':gg['support_near_q90'],'anchor_sums':diag}
        for lab,h in gg['folds'].items():
            t=~h;name=p+'_'+lab
            tr=read_subset(pp['wac'],['design_id',*KEYS],t)
            req(tr.design_id.tolist()==wg.loc[t,'design_id'].tolist(),'train label subset mismatch')
            zt=encode({k:tr[k].to_numpy()for k in KEYS})
            hA,cA,zzA=transfer(zA,zt,X,w,h);hB,cB,zzB=transfer(zB,zt,X,w,h)
            req(np.array_equal(hA[:,FROZEN],hB[:,FROZEN]),'post-depth frozen core mismatch')
            cin_err=float(np.max(abs(hA[:,CI]-hB[:,CI])));req(cin_err<=1e-13,'post-depth Cint mismatch')
            A0,B0=decode(zzA,wg.loc[h,'W'].to_numpy()),decode(zzB,wg.loc[h,'W'].to_numpy())
            zero={}
            for total in ('Rs','Cside'):
                zerr=[float(np.max(abs(A0[total]/a[total][h]-1))),float(np.max(abs(B0[total]/b[total][h]-1))),float(np.max(abs(A0[total]/B0[total]-1)))]
                req(max(zerr)<=1e-13,'zero-depth aggregate closure fail');zero[total]=max(zerr)
            A,B1=decode(hA,wg.loc[h,'W'].to_numpy()),decode(hB,wg.loc[h,'W'].to_numpy())
            # Held response parsing deliberately after both predictions are frozen.
            te=read_subset(pp['wac'],['design_id',*KEYS,'Ion','Ioff'],h)
            req(te.design_id.tolist()==wg.loc[h,'design_id'].tolist(),'held label subset mismatch')
            truth=c.finalize({k:te[k].to_numpy()for k in KEYS},wg.loc[h,'W'].to_numpy())
            req(all(np.isfinite(truth[k]).all() and (truth[k]>0).all()for k in KEYS),'invalid held CP target')
            mA,dA=scores(A,truth,te);mB,dB=scores(B1,truth,te)
            ref=old['cells'][name]['metrics']['restricted_offset']
            e=max(abs(mA[k]-ref[k])for k in ref);req(e<=1e-13,f'legacy A parity fail {name} max {e}')
            unequal={key:int((np.ptp(cA[:,[KEYS.index(k)for k in names]],axis=1)>np.log1p(1e-12)).sum())for key,names in (('Rs',R),('Cside',C))}
            post={k:float(np.mean(abs(B1[k]/A[k]-1)))for k in ('Rs','Cside')}
            results[name]={'train':len(tr),'held':len(te),'A_legacy_metric_max_abs':float(e),'zero_depth_max_rel':zero,'Cint_post_encoded_max_abs':cin_err,
              'nonuniform_A_depth_correction_counts':unequal,'B_A_postdepth_aggregate_mean_abs_rel':post,'metrics':{'A':mA,'B':mB},'endpoints':{'A':dA,'B':dB}}
    req(all(sha(x)==d for x,d in initial.items()),'private source changed')
    groups={'depth4':[k for k in results if k.endswith(('_low','_high'))],'hash4':[k for k in results if k.endswith(('_random','_random_new'))]}
    out={'scope':'independent A/B core WAC held transfer, no nominal refit, no hidden solver or candidate/depth search; direct supplied endpoints + noisy CP proxies only',
      'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),
      'preoutput_input_masks':members,'lineages':lineages,'cells':results,
      'A_archive_parity_max':float(max(x['A_legacy_metric_max_abs']for x in results.values())),
      'group_means':{g:{arm:{k:float(np.mean([results[r]['metrics'][arm][k]for r in ids]))for k in results[ids[0]]['metrics'][arm]}for arm in ('A','B')}for g,ids in groups.items()}}
    q=HERE/'aggregate.json';req(not q.exists(),'refuse overwrite');q.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('A parity',out['A_archive_parity_max'])
    for k,v in results.items():
        a,b=v['metrics']['A'],v['metrics']['B'];print(k,'Ion A/B',a['ion_mare'],b['ion_mare'],'off A/B',a['ioff_log_mae'],b['ioff_log_mae'])
    print(json.dumps(out['group_means'],indent=2))
if __name__=='__main__':main()
