import os,sys,json,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
P=Path('track1_private').resolve()
sys.path.insert(0,str(P/'task3_shared_shape'))
import shared_shape as q
RIDGE=.25;BETA_BOUND=.14
corners=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
names=('constant','logvar_QLIKE')
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def factors(z,train,w,beta):
    e=np.exp(train@beta);norm=np.dot(w,e);fac=np.exp(z@beta)/norm
    mean=np.dot(w*e,train)/norm
    return fac,mean
def opt_train(a,beta_grad_only=False):
    def obj(beta):
        l=0.;gr=np.zeros(2)
        for z,G,ax,w,Y in a:
            f,mean=factors(z,z,w,beta);r=ax*f;v=G+r
            need(np.isfinite(v).all() and np.all(v>0),'positive variance')
            l+=.25*np.mean(np.log(v)+Y/v)
            gr+=.25*np.mean(((v-Y)*r/v**2)[:,None]*(z-mean),axis=0)
        return float(l+RIDGE*np.dot(beta,beta)),gr+2*RIDGE*beta
    gerr=[]
    for beta in (np.zeros(2),np.array([.06,-.06])):
        val,grad=obj(beta);fd=[]
        for j in range(2):
            e=np.zeros(2);e[j]=1e-6;fd.append((obj(beta+e)[0]-obj(beta-e)[0])/2e-6)
        er=float(np.max(abs(grad-fd)));need(er<1e-8,'train-only gradient FD')
        gerr.append(er)
    res=minimize(obj,np.zeros(2),method='L-BFGS-B',jac=True,bounds=[(-BETA_BOUND,BETA_BOUND)]*2,
                 options={'ftol':1e-15,'gtol':1e-10,'maxiter':200})
    beta=res.x;val,grad=obj(beta);z=obj(np.zeros(2))[0]
    kkt=float(np.max(abs(np.where(beta<=-BETA_BOUND+1e-9,np.minimum(grad,0),np.where(beta>=BETA_BOUND-1e-9,np.maximum(grad,0),grad)))))
    need(res.success and kkt<1e-7 and val<=z+1e-12,'bounded train optimization')
    return beta,dict(max_fd_abs=max(gerr),kkt=kkt,train_penalized_loss_gain=z-val,iterations=res.nit)
def main():
    start=time.monotonic()
    old=json.loads((P/'sram_avt_contract'/'aggregate.json').read_text())
    stronger=json.loads((P/'vt_offset_task3'/'aggregate.json').read_text())
    allrows={p:{m:[]for m in names}for p in 'np'};folds=[];parity=[]
    for k in range(4):
        need(time.monotonic()-start<175,'runtime cap before next fold')
        D={p:q.collect(p,k) for p in 'np'}
        arr=[]
        for v in D.values():
            t=v['train'];need(t.sum()==60 and v['held'].sum()==20 and np.all(v['Y'][t]>0),'group split contract')
            zm=v['relative'][t].copy();G=v['geom'][t].copy();ax=(v['a']*v['inv'][t]).copy();w=2*v['w'].copy();Y=v['Y'][t].copy()
            need(abs(w.sum()-1)<1e-14,'normalization weights')
            arr.append((zm,G,ax,w,Y))
        beta,diag=opt_train(arr)
        for p,v in D.items():
            t,h=v['train'],v['held'];z=v['relative'];w=2*v['w']
            fac,_=factors(z,z[t],w,beta);cf,_=factors(corners-v['center'],z[t],w,beta)
            need(abs(np.dot(w,fac[t])-1)<1e-12,'train weighted mean preserved')
            need(np.min(cf)>=np.exp(-.56)-1e-12 and np.max(cf)<=np.exp(.56)+1e-12,'full-box positive bounds')
            need(np.min(fac)>=np.exp(-.56)-1e-12 and np.max(fac)<=np.exp(.56)+1e-12,'observed positive bounds')
            preds={'constant':v['geom']+v['a']*v['inv'],'logvar_QLIKE':v['geom']+v['a']*v['inv']*fac}
            rec=dict(polarity=p,fold=k,train_groups=60,held_groups=20,train_weighted_multiplier=float(np.dot(w,fac[t])),
                     fullbox_multiplier_range=[float(cf.min()),float(cf.max())],held_multiplier_range=[float(fac[h].min()),float(fac[h].max())],
                     negative_signed_training_residual_groups=int((v['Y'][t]-v['geom'][t]<0).sum()),fit_diag=diag,metrics={})
            archive=next(z for z in old['folds'] if z['polarity']==p and z['fold']==k)
            need(abs(np.sqrt(v['a'])*1000-archive['AVT_mV_um_residual'])<1e-10,'constant AVT fingerprint')
            for m,vv in preds.items():
                val=(vv[h],v['y'][h],v['mu'][h],v['truth'][h]);rec['metrics'][m]=q.score(*val);allrows[p][m].append(val)
            fp=max(abs(rec['metrics']['constant'][key]-val) for key,val in archive['metrics']['residual_plus_geometry'].items())
            need(fp<1e-9,'constant metrics fingerprint');parity.append(fp);folds.append(rec)
            print('FOLD',p,k,json.dumps(rec,allow_nan=False),flush=True)
    def pool(ps,m):
        subs=[a for p in ps for a in allrows[p][m]]
        return q.score(*[np.concatenate([a[j] for a in subs],axis=0)for j in range(4)])
    pooled={m:pool("np",m)for m in names};pol={p:{m:pool(p,m)for m in names}for p in "np"}
    cand='logvar_QLIKE';base='constant'
    strong=stronger['variance_SD_pooled']['B_RBF']
    strong_pol={v['pol']:v for v in stronger['variance_SD_per_polarity']if v['method']=='B_RBF'}
    check=lambda x,y:dict(pooled_MARE_ge5pct_gain=x['SD_MARE']<=.95*y['SD_MARE'],pooled_RMSE_nonloss=x['SD_RMSE_mV']<=y['SD_RMSE_mV'])
    gates=check(pooled[cand],pooled[base])
    gates_strong=check(pooled[cand],dict(SD_MARE=strong['MARE'],SD_RMSE_mV=strong['RMSE_mV']))
    for p in 'np':
        for m in ('SD_MARE','SD_RMSE_mV'):
            gates[p+'_'+m+'_within1pct']=pol[p][cand][m]<=1.01*pol[p][base][m]
            strong_key='MARE' if m=='SD_MARE' else 'RMSE_mV'
            gates_strong[p+'_'+m+'_within1pct']=pol[p][cand][m]<=1.01*strong_pol[p][strong_key]
    qg={p+'_proper_score_ge_0.02_gain':pol[p][cand]['centered_variance_score']<=pol[p][base]['centered_variance_score']-.02 for p in 'np'}
    deltas=[]
    for p in 'np':
        er={}
        for m in names:
            sub=allrows[p][m];sd=np.sqrt(np.concatenate([a[0]for a in sub]));y=np.concatenate([a[3]for a in sub]);er[m]=abs(sd/y-1)
        deltas.extend(er[cand]-er[base])
    out=dict(scope='Task3 observed TRAIN reused groups only, positive logvariance QLIKE geometry residual shrinkage; no simulator labels, hidden score, physical or circuit claims.',
             fixed_config=dict(ridge=RIDGE,beta_bound=BETA_BOUND,features=['prior bounded morphology log thickness','prior bounded morphology log aspect'],weighted_mean='train inverse-area-squared centered',n_draws=40),
             folds=folds,pooled=pooled,per_polarity=pol,parity_max=max(parity+[fp]),gates=gates,gates_strong_B_RBF=gates_strong,proper_score_gates=qg,
             paired_group_win_count=int(np.sum(np.array(deltas)<0)),all_gate_pass=bool(all(gates.values()) and all(gates_strong.values()) and all(qg.values())),adopted=False)
    print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
