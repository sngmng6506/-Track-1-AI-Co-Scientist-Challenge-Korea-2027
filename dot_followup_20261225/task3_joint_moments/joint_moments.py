"""Exact held-group local joint moment diagnostic, no new MC or changes to variation law."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,hashlib,json,itertools,math
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'vt_offset_task3'))
import vt_offset_task3 as q
METHODS=('Vtsat_only','logIon_only','cross_only','joint')
SCALE=np.array([[1e6,1000.],[1000.,1.]])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def moment(y):
    n=y.shape[1]
    z=y-y.mean(axis=1,keepdims=True)
    return np.einsum('gni,gnj->gij',z,z)/(n-1)
def sq_u(y):
    n=y.shape[1];assert n>=4
    i,j=np.triu_indices(n,1);m=len(i)
    d=y[:,i,:]-y[:,j,:]
    H=.5*d[:,:,:,None]*d[:,:,None,:]
    sumh=H.sum(1);sumh2=(H*H).sum(1)
    vert=np.zeros((len(y),n,2,2))
    for k,(a,b) in enumerate(zip(i,j)):
        vert[:,a]+=H[:,k];vert[:,b]+=H[:,k]
    U=(sumh*sumh+sumh2-(vert*vert).sum(1))/(m*math.comb(n-2,2))
    assert np.allclose(sumh/m,moment(y),atol=1e-13,rtol=0)
    return U
def verify_u():
    x=np.array([[[-1.,1.],[2.,-3.],[1.,4.],[0.,2.],[-3.,0.]]])
    es=list(itertools.combinations(range(5),2));products=[]
    for a,b in es:
        d=x[0,a]-x[0,b];h=.5*np.outer(d,d)
        for c,e in es:
            if len({a,b,c,e})!=4:continue
            d=x[0,c]-x[0,e];j=.5*np.outer(d,d);products.append(h*j)
    exact=np.mean(products,axis=0);assert np.allclose(sq_u(x)[0],exact,atol=1e-13,rtol=0)
    assert np.array_equal(sq_u(x),sq_u(x+np.array([[[7.,-5.]]])))
def coeff(H,R):
    H=np.asarray(H);R=np.asarray(R);den=float(np.sum(H*H));assert den>0
    return max(0.,float(np.sum(H*R)/den))
def stats(z):
    z=np.asarray(z,float);assert np.isfinite(z).all() and len(z)
    return {'min':float(z.min()),'mean':float(z.mean()),'median':float(np.median(z)),'max':float(z.max()),'RMS':float(np.sqrt(np.mean(z*z)))}
def shape_cov(h,G,a):
    C=G+a*h
    assert np.min(np.linalg.eigvalsh(C))>0 and np.isfinite(C).all()
    return C
def metric(r):
    S,U,C,W=r['S'],r['U'],r['C'],r['W']
    err=C-S
    sd=np.sqrt(np.diagonal(C,axis1=1,axis2=2));sdo=np.sqrt(np.diagonal(S,axis1=1,axis2=2))
    corr=C[:,0,1]/(sd[:,0]*sd[:,1]);obs=S[:,0,1]/(sdo[:,0]*sdo[:,1])
    noise=S*S-U
    corrM=U-2*C*S+C*C
    assert np.allclose(err*err-noise,corrM,rtol=0,atol=1e-15)
    # W entry here is product of 1/SD scale on each axis; Frobenius squares include two cross terms.
    score=((err*W)**2).sum(axis=(1,2))
    corrscore=(corrM*W*W).sum(axis=(1,2))
    return dict(V_SD_MARE=float(np.mean(abs(sd[:,0]/sdo[:,0]-1))),
                V_SD_RMSE_mV=float(1000*np.sqrt(np.mean((sd[:,0]-sdo[:,0])**2))),
                Ion_SD_MARE=float(np.mean(abs(sd[:,1]/sdo[:,1]-1))),
                Ion_SD_RMSE_dec=float(np.sqrt(np.mean((sd[:,1]-sdo[:,1])**2))),
                observed_cov_V_I_mV_dec=float(1000*S[:,0,1].mean()),
                predicted_cov_V_I_mV_dec=float(1000*C[:,0,1].mean()),
                cross_bias_pred_minus_observed_mV_dec=float(1000*err[:,0,1].mean()),
                cross_cov_MAE_mV_dec=float(1000*np.mean(abs(err[:,0,1]))),
                cross_cov_MSE_mV2_dec2=float(1e6*np.mean(err[:,0,1]**2)),
                cross_cov_RMSE_mV_dec=float(1000*np.sqrt(np.mean(err[:,0,1]**2))),
                cross_cov_noise_corrected_MSE_mV2_dec2=float(1e6*np.mean(corrM[:,0,1])),
                cross_cov_estimated_sampling_noise_mV2_dec2=float(1e6*np.mean(noise[:,0,1])),
                cross_cov_std_error=stats(err[:,0,1]/(sd[:,0]*sd[:,1])),
                observed_sample_rho_mean=float(obs.mean()),predicted_rho_mean=float(corr.mean()),
                rho_MAE=float(np.mean(abs(corr-obs))),rho_RMSE=float(np.sqrt(np.mean((corr-obs)**2))),
                observed_negative_cov_count=int((S[:,0,1]<0).sum()),predicted_negative_cov_count=int((C[:,0,1]<0).sum()),
                sign_agreement_count=int((np.sign(S[:,0,1])==np.sign(C[:,0,1])).sum()),
                standardized_Frobenius_MSE=float(score.mean()), standardized_Frobenius_noise_corrected_MSE=float(corrscore.mean()),
                standardized_Frobenius_estimated_sampling_noise=float((score-corrscore).mean()))
def compat(r):
    S,G,v=r['S'],r['G'],r['v'][:,1]
    R=S-G
    u=np.column_stack([-v,np.ones(len(v))])
    contrast=np.einsum('ni,nij,nj->n',u,R,u)
    C12=R[:,0,1]-v*R[:,0,0];C22=R[:,1,1]-v*v*R[:,0,0]
    assert np.allclose(contrast,C22-2*v*C12,rtol=0,atol=1e-15)
    return np.column_stack([1000*C12,C22,contrast,1000*(S[:,0,1]-r['C'][:,0,1])])
def parities(ref,mt):
    fields={'V_SD_MARE':ref['variance_SD_pooled']['offset_RBF']['MARE'],
            'V_SD_RMSE_mV':ref['variance_SD_pooled']['offset_RBF']['RMSE_mV'],
            'Ion_SD_MARE':ref['variance_logIon_SD_pooled']['offset_RBF']['MARE'],
            'Ion_SD_RMSE_dec':ref['variance_logIon_SD_pooled']['offset_RBF']['RMSE_decade'],
            'predicted_rho_mean':ref['pooled']['offset_RBF']['rho']}
    dif={k:abs(mt[k]-v) for k,v in fields.items()};assert max(dif.values())<1e-9,dif
    return dif
def merge(rows,method,p=None,k=None):
    r=[v for v in rows if (p is None or v['pol']==p) and (k is None or v['fold']==k)]
    return {key:np.concatenate([v['C'][method] if key=='C' else v[key] for v in r]) for key in ('S','U','C','W','G','v')}
def main():
    verify_u();prior=json.loads((HERE.parent/'vt_offset_task3/aggregate.json').read_text());rows=[]
    # Reuse exact nominal fit/FD recipe and group splitting; never save group-level observations.
    for typ in 'np':
        d=pd.read_csv(q.KIT/'data'/f'device_train_{typ}.csv')
        g=pd.read_csv(q.KIT/'data'/f'mc_train_{typ}_inputs.csv')
        sm=pd.read_csv(q.KIT/'data'/f'mc_samples_train_{typ}.csv').sort_values(['design_id','sample'])
        assert len(g)==80 and len(sm)==3200 and not sm.duplicated(['design_id','sample']).any() and set(sm.design_id)==set(g.design_id)
        assert sm.groupby('design_id').size().eq(40).all()
        y=np.stack([sm.loc[sm.design_id.eq(m),q.OUT].to_numpy() for m in g.design_id])
        assert y.shape==(80,40,2) and np.isfinite(y).all()
        S=moment(y);U=sq_u(y)
        # Match original single-variable variance calculation exactly.
        Y=y[:,:,0].var(axis=1,ddof=1)
        h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest())
        fold=np.empty(80,int);fold[np.argsort(h.to_numpy())]=np.arange(80)%4
        inv=1/(2*q.NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
        cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
        for k in range(4):
            held=fold==k;train=~held;sid=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,q.GEO].to_numpy()))
            tr=d.loc[~d.design_id.isin(sid)&~pd.Series([tuple(x) in hk for x in d[q.GEO].to_numpy()],index=d.index)].copy()
            assert len(tr)==1180 and not set(map(tuple,tr[q.GEO].to_numpy())).intersection(hk) and held.sum()==20
            pred,_=q.fit(tr,cols);cps=pred(g);cp=cps[2]
            jac=np.empty((80,2,5))
            for j,key in enumerate(q.KEYS):
                plus=g.copy();minus=g.copy();sd=q.local[key+'_nm'];plus[key]+=.1*sd;minus[key]-=.1*sd
                jac[:,:,j]=(q.values(pred(plus)[2])-q.values(pred(minus)[2]))/.2
            geom=np.sum(jac[:,0,:4]**2,axis=-1)
            a=max(0.,float(np.dot(inv[train],(Y-geom)[train])/np.dot(inv[train],inv[train])))
            assert a>0
            p=next(r for r in prior['fold_diag'] if r['pol']==typ and r['fold']==k)
            assert abs(np.sqrt(a)*1000-p['avt_mV_um']['offset_RBF'])<1e-10
            s=np.sqrt(a*inv)
            jac[:,:,4]=(q.values(dict(cp,Vt0=cp['Vt0']+.1*s))-q.values(dict(cp,Vt0=cp['Vt0']-.1*s)))/.2
            assert np.allclose(jac[:,0,4],s,rtol=1e-12,atol=1e-14)
            jac[:,0,4]=s
            G=jac[:,:,:4]@np.swapaxes(jac[:,:,:4],1,2)
            C0=jac@np.swapaxes(jac,1,2)
            v=jac[:,:,4]/s[:,None];assert (v[:,0]==1).all()
            H=inv[:,None,None]*v[:,:,None]*v[:,None,:]
            R=S-G
            t=np.sqrt(S[train].diagonal(axis1=1,axis2=2).mean(0));W=1/(t[:,None]*t[None,:]);assert np.isfinite(W).all()
            ai=coeff(H[train,1,1],R[train,1,1]);ac=coeff(H[train,0,1],R[train,0,1]);aj=coeff(H[train]*W,R[train]*W)
            As=dict(zip(METHODS,(a,ai,ac,aj)))
            C={name:shape_cov(H,G,b)[held] for name,b in As.items()}
            assert np.allclose(C['Vtsat_only'],C0[held],rtol=1e-13,atol=1e-15)
            C['Vtsat_only']=C0[held]
            row=dict(pol=typ,fold=k,S=S[held],U=U[held],C=C,G=G[held],v=v[held],W=np.broadcast_to(W,(20,2,2)).copy())
            rows.append(row)
            print('fold',typ,k,'held',int(held.sum()),'train-only a anchors + moments valid',flush=True)
    assert len(rows)==8
    pool={name:metric(merge(rows,name)) for name in METHODS}
    pol={p:{name:metric(merge(rows,name,p)) for name in METHODS} for p in 'np'}
    fp=parities(prior,pool['Vtsat_only'])
    root=merge(rows,'Vtsat_only');z=compat(root);cols=('R12_minus_slope_R11_mV_dec','R22_minus_squared_slope_R11_dec2','orthogonal_contrast_residual_var_dec2','observed_cross_minus_model_mV_dec')
    def compatibility(R,p):
        Z=compat(R);rng=np.random.default_rng(20261226)
        if p is None:
            aa=compat(merge(rows,'Vtsat_only','n'));bb=compat(merge(rows,'Vtsat_only','p'))
            b=(aa[rng.integers(80,size=(5000,80))].mean(1)+bb[rng.integers(80,size=(5000,80))].mean(1))/2
        else:b=Z[rng.integers(80,size=(5000,80))].mean(1)
        out={k:{**stats(Z[:,i]),'fixed_group_bootstrap_mean_p025_p975':[float(x) for x in np.quantile(b[:,i],[.025,.975])]} for i,k in enumerate(cols)}
        out['sample_residual_covariance_negative_eigenvalue_count']=int(np.sum(np.linalg.eigvalsh(R['S']-R['G']).min(axis=1)<0))
        return out
    compa={'pooled':compatibility(root,None),**{p:compatibility(merge(rows,'Vtsat_only',p),p) for p in 'np'}}
    foldmetric={str(p)+str(k):{name:metric(merge(rows,name,p,k)) for name in METHODS} for p in 'np' for k in range(4)}
    base='Vtsat_only';cand='joint'
    gates={'pooled_joint_MSE_reduction_5pct':pool[cand]['standardized_Frobenius_MSE']<=.95*pool[base]['standardized_Frobenius_MSE'],
           'pooled_cross_cov_MSE_reduction_5pct':pool[cand]['cross_cov_MSE_mV2_dec2']<=.95*pool[base]['cross_cov_MSE_mV2_dec2']}
    for scope,r in [('pooled',pool),*pol.items()]:
        for key in ('V_SD_MARE','V_SD_RMSE_mV','Ion_SD_MARE','Ion_SD_RMSE_dec'):
            gates[scope+'_'+key+'_noninferior_1pct']=r[cand][key]<=1.01*r[base][key]
    # No point estimates of fold-specific fitted parameters or group labels emitted.
    fold_wins={name:{k:int(sum(m[name][k]<m[base][k] for m in foldmetric.values())) for k in ('standardized_Frobenius_MSE','cross_cov_MSE_mV2_dec2','V_SD_MARE','Ion_SD_MARE')} for name in METHODS[1:]}
    out={'scope':'Held-group paired joint moments under existing offset_RBF FD independent-variation rank-one AVT law; auxiliary scalar fits train-only and fixed linearization, diagnostic only; no new MC/actual safety/adoption.',
         'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'held_groups':160,'observed_paired_draws':6400,
         'prior_fingerprint_abs_diff':fp,'pooled':pool,'polarity':pol,'rank_one_compatibility':compa,'fold_wins_of_8_vs_Vtsat_only':fold_wins,
         'joint_auxiliary_gate':{**gates,'all_pass':all(gates.values())},'u_statistic_test':'PASS exhaustive disjoint pairs, translation invariance'}
    (HERE/'public_compact.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    print('DONE',json.dumps({'pooled':pool,'compatibility':compa['pooled'],'gate':out['joint_auxiliary_gate']},allow_nan=False),flush=True)
if __name__=='__main__':main()
