"""Fixed shared relative morphology correction to constant AVT; held Task3 groups only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,hashlib,json,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import lsq_linear
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sram_avt_contract'),str(HERE.parent/'vt_offset_task3')]
from avt_contract import summarize
import vt_offset_task3 as q
from mbcfet_kit.compact import BOUNDS
RIDGE=.25
BETA_BOUND=.2
NAMES=('constant','shared_shape')
def feature(g):
    lo1,hi1=np.log(BOUNDS['Tsh'])
    lo2=np.log(BOUNDS['Lg'][0]/(BOUNDS['W'][1]+BOUNDS['Tsh'][1]))
    hi2=np.log(BOUNDS['Lg'][1]/(BOUNDS['W'][0]+BOUNDS['Tsh'][0]))
    a=np.log(g.Tsh.to_numpy(float))
    b=np.log(g.Lg.to_numpy(float)/(g.W.to_numpy(float)+g.Tsh.to_numpy(float)))
    z=np.column_stack([2*(a-lo1)/(hi1-lo1)-1,2*(b-lo2)/(hi2-lo2)-1])
    assert np.all(np.isfinite(z)) and np.all(np.abs(z)<=1+1e-12)
    return z
def collect(p,k):
    d=pd.read_csv(q.KIT/'data'/f'device_train_{p}.csv');g=pd.read_csv(q.KIT/'data'/f'mc_train_{p}_inputs.csv');sm=pd.read_csv(q.KIT/'data'/f'mc_samples_train_{p}.csv').sort_values(['design_id','sample'])
    assert len(g)==80 and len(sm)==3200 and not sm.duplicated(['design_id','sample']).any() and set(sm.design_id)==set(g.design_id)
    assert sm.groupby('design_id').size().eq(40).all()
    y=np.stack([sm.loc[sm.design_id.eq(m),'Vtsat'].to_numpy() for m in g.design_id]);assert y.shape==(80,40) and np.isfinite(y).all()
    Y=y.var(axis=1,ddof=1);assert (Y>0).all()
    h=g.design_id.map(lambda m:hashlib.sha256(('ASK2027-task3-variance-v1:'+str(m)).encode()).hexdigest());fold=np.empty(80,int);fold[np.argsort(h.to_numpy())]=np.arange(80)%4
    inv=1/(2*q.NSH*(g.W.to_numpy()+g.Tsh.to_numpy())*g.Lg.to_numpy()*1e-6)
    cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(cols)==58 and cols[14]=='logId_vd0.65_vg0.00'
    held=fold==k;train=~held;sid=set(g.loc[held].design_id);hk=set(map(tuple,g.loc[held,q.GEO].to_numpy()))
    tr=d.loc[~d.design_id.isin(sid)&~pd.Series([tuple(x) in hk for x in d[q.GEO].to_numpy()],index=d.index)].copy();assert len(tr)==1180 and not set(map(tuple,tr[q.GEO].to_numpy())).intersection(hk)
    pred,_=q.fit(tr,cols);cp=pred(g)[2];mu=q.values(cp)[:,0];jac=[]
    for key in q.KEYS:
        plus=g.copy();minus=g.copy();s=q.local[key+'_nm'];plus[key]+=.1*s;minus[key]-=.1*s
        jac.append((q.values(pred(plus)[2])[:,0]-q.values(pred(minus)[2])[:,0])/.2)
    geom=np.sum(np.column_stack(jac)**2,axis=1);assert np.isfinite(geom).all() and (geom>=0).all()
    den=np.dot(inv[train],inv[train]);a=max(0.,float(np.dot(inv[train],(Y-geom)[train])/den));assert a>0
    z=feature(g);w=inv[train]**2/den;center=np.sum(w[:,None]*z[train],axis=0);relative=z-center
    assert np.max(abs(np.dot(w,relative[train])))<1e-14
    return {'train':train,'held':held,'inv':inv,'a':a,'geom':geom,'relative':relative,'center':center,'w':w/2,'target':(Y[train]-geom[train])/(a*inv[train])-1,'Y':Y,'y':y,'mu':mu,'truth':np.sqrt(Y)}
def score(v,y,mu,truth):
    assert np.isfinite(v).all() and (v>0).all()
    out=summarize(np.sqrt(v),y,mu,truth);out['centered_variance_score']=float(.5*np.mean(np.log(v)+truth**2/v))
    return out
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    prior=json.loads((HERE.parent/'sram_avt_contract'/'aggregate.json').read_text())
    folds=[];allrows={p:{k:[] for k in NAMES} for p in 'np'};max_fp=0.;max_kkt=0.
    corners=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
    for k in range(4):
        d={p:collect(p,k) for p in 'np'}
        A=np.vstack([np.sqrt(v['w'])[:,None]*v['relative'][v['train']] for v in d.values()]+[np.sqrt(RIDGE)*np.eye(2)])
        t=np.r_[np.concatenate([np.sqrt(v['w'])*v['target'] for v in d.values()]),np.zeros(2)]
        assert A.shape==(122,2) and t.shape==(122,)
        sol=lsq_linear(A,t,bounds=(-BETA_BOUND,BETA_BOUND),tol=1e-13,lsmr_tol=1e-14)
        beta=sol.x;assert sol.success and np.all(np.isfinite(beta)) and np.all(np.abs(beta)<=BETA_BOUND+1e-12)
        gr=A.T@(A@beta-t);kkt=max(abs(np.where(beta<=-BETA_BOUND+1e-10,np.minimum(gr,0),np.where(beta>=BETA_BOUND-1e-10,np.maximum(gr,0),gr))))
        assert kkt<1e-9;max_kkt=max(max_kkt,float(kkt))
        assert np.linalg.norm(A@beta-t)<=np.linalg.norm(t)+1e-12
        for p,v in d.items():
            fac=1+v['relative']@beta;cf=1+(corners-v['center'])@beta
            assert np.min(cf)>=.2-1e-12 and np.max(cf)<=1.8+1e-12 and np.all((fac>=.2-1e-12)&(fac<=1.8+1e-12))
            assert abs(np.dot(2*v['w'],fac[v['train']])-1)<1e-13
            h=v['held'];preds={'constant':v['geom']+v['a']*v['inv'],'shared_shape':v['geom']+v['a']*v['inv']*fac}
            rr={'polarity':p,'fold':k,'train_groups':int(v['train'].sum()),'held_groups':int(h.sum()),'held_factor_min':float(fac[h].min()),'held_factor_max':float(fac[h].max()),'box_corner_factor_min':float(cf.min()),'box_corner_factor_max':float(cf.max()),'negative_training_residual_count':int((v['target']<-1).sum()),'metrics':{}}
            old=next(z for z in prior['folds'] if z['polarity']==p and z['fold']==k)
            assert abs(np.sqrt(v['a'])*1000-old['AVT_mV_um_residual'])<1e-10
            for m,z in preds.items():
                sub=(z[h],v['y'][h],v['mu'][h],v['truth'][h]);row=score(*sub);rr['metrics'][m]=row;allrows[p][m].append(sub)
            fp=max(abs(rr['metrics']['constant'][m]-i) for m,i in old['metrics']['residual_plus_geometry'].items());assert fp<1e-9;max_fp=max(max_fp,fp)
            folds.append(rr);print(p,k,'base/new MARE',*[rr['metrics'][m]['SD_MARE'] for m in NAMES],flush=True)
    def pool(ps,m):
        z=[r for p in ps for r in allrows[p][m]]
        return score(*[np.concatenate([v[j] for v in z],axis=0) for j in range(4)])
    pooled={m:pool('np',m) for m in NAMES};polarities={p:{m:pool(p,m) for m in NAMES} for p in 'np'}
    fp=max(abs(pooled['constant'][m]-i) for m,i in prior['pooled']['residual_plus_geometry'].items());assert fp<1e-9;max_fp=max(max_fp,fp)
    gates={'pooled_MARE_ge5pct_gain':pooled['shared_shape']['SD_MARE']<=.95*pooled['constant']['SD_MARE'],'pooled_RMSE_nonloss':pooled['shared_shape']['SD_RMSE_mV']<=pooled['constant']['SD_RMSE_mV']}
    for p in 'np':
        for m in ('SD_MARE','SD_RMSE_mV'):gates[p+'_'+m+'_within1pct']=polarities[p]['shared_shape'][m]<=1.01*polarities[p]['constant'][m]
    rng=np.random.default_rng(271280);boot=[];delta=[]
    for p in 'np':
        d={}
        for m in NAMES:
            sub=allrows[p][m];sd=np.sqrt(np.concatenate([v[0] for v in sub]));truth=np.concatenate([v[3] for v in sub]);d[m]=abs(sd/truth-1)
        w=d['shared_shape']-d['constant'];assert w.shape==(80,);delta.append(w);boot.append(w[rng.integers(80,size=(5000,80))].mean(1))
    b=(boot[0]+boot[1])/2
    out={'scope':'one prelocked shared shape correction; eight held development folds, no new MC/physical inference/submission or fitted parameters released',
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
         'prior_constant_max_abs_fingerprint':max_fp,'optimality_max_kkt':max_kkt,'folds':folds,'pooled':pooled,'per_polarity':polarities,'gates':gates,'all_gate_pass':all(gates.values()),
         'MARE_delta_bootstrap_descriptive':{'delta_mean':float(np.concatenate(delta).mean()),'paired_win_count':int((np.concatenate(delta)<0).sum()),'p025_p975':[float(i) for i in np.quantile(b,[.025,.975])]}}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('POOLED',pooled,'GATES',gates,flush=True)
if __name__=='__main__':main()
