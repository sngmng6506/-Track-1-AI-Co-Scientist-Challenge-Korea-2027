import json,hashlib,sys,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtr
BASE=Path.cwd();KIT=next((BASE/'track1_in'/'extracted').iterdir());sys.path.insert(0,str(KIT))
from mbcfet_kit.compact import DEV_KEYS,BOUNDS,process_ok,SPEC
S=[k for k in DEV_KEYS if k!='Vth0'];G=S+['W'];KEYS=S+['Wn','Wp']
def transform(a,keys):
 q=np.asarray(a,float).copy()
 for j,k in enumerate(keys):
  if k!='logN':
   assert np.all(q[:,j]>0);q[:,j]=np.log(q[:,j])
 return q
def hashing_u8(q):return hashlib.sha256(b'ASK2027-support-pool-v1'+np.asarray(q,dtype='<f8').tobytes()).hexdigest()
def support(x):
 sig=SPEC['variation']['global_die_to_die_sigma'];p=np.ones(len(x))
 for k in ('Lg','Tsh','Tis'):
  lo,hi=BOUNDS[k];v=x[:,KEYS.index(k)];s=sig[k+'_nm'];p*=ndtr((hi-v)/s)-ndtr((lo-v)/s)
 lo,hi=BOUNDS['W'];u=x[:,-2];v=x[:,-1];s=sig['W_nm'];p*=ndtr((hi-np.maximum(u,v))/s)-ndtr((lo-np.minimum(u,v))/s)
 return 1-p
def pool():
 raw={t:pd.read_csv(KIT/'data'/f'device_train_{t}.csv',usecols=G)[G].to_numpy(float) for t in 'np'}
 assert all(a.shape==(1200,7) and np.isfinite(a).all() for a in raw.values())
 rows=np.concatenate(list(raw.values()));x=np.unique(np.concatenate([np.c_[rows[:,:-1],wn,wp] for wn,wp in [(rows[:,-1],rows[:,-1]),(rows[:,-1],np.full(len(rows),20.)),(np.full(len(rows),20.),rows[:,-1]),(np.full(len(rows),20.),np.full(len(rows),20.))]]),axis=0)
 counts={'train_rows_n':len(raw['n']),'train_rows_p':len(raw['p']),'unique_seed_pool':len(x)}
 box=np.array([BOUNDS.get(k,BOUNDS['W']) for k in KEYS]);legal=((x>=box[:,0])&(x<=box[:,1])).all(1)&process_ok({k:x[:,j]for j,k in enumerate(S)})
 x=x[legal];counts['legal_process_box']=len(x);sup=support(x);normnn=[];loo={}
 for t in 'np':
  f=transform(raw[t],G);mu=f.mean(0);sd=f.std(0);assert (sd>0).all();A=(f-mu)/sd;dist=cdist(A,A);np.fill_diagonal(dist,np.inf);thr=float(np.quantile(np.min(dist,axis=1),.9));loo[t]=thr
  col=KEYS.index('W'+t);z=(transform(np.c_[x[:,:len(S)],x[:,col]],G)-mu)/sd
  d=np.concatenate([cdist(z[i:i+512],A).min(1)for i in range(0,len(z),512)]);normnn.append(d/thr)
 nn=np.column_stack(normnn);near=(nn<=1+1e-12).all(1);counts['both_nn_q90']=int(near.sum());good=near&(sup<=.75);x=x[good];sup=sup[good];nn=nn[good]
 counts['eligible_B_support_035']=int((sup<=.35).sum());counts['eligible_A_only_035_075']=int((sup>.35).sum())
 h=np.array([hashing_u8(row) for row in x]);idx=np.argsort(h);x=x[idx];sup=sup[idx];nn=nn[idx]
 f=transform(x,KEYS);sd=f.std(0);assert (sd>0).all();A=(f-f.mean(0))/sd
 picked=[];md=np.full(len(x),np.inf);unused=np.ones(len(x),bool)
 def take(mask,n):
  for _ in range(min(n,int((mask&unused).sum()))):
   j=int(np.argmax(np.where(mask&unused,md,-np.inf)));assert unused[j] and mask[j];picked.append(j);unused[j]=False;md[:]=np.minimum(md,np.linalg.norm(A-A[j],axis=1))
 take(sup<=.35,192);take(sup>.35,64);take(np.ones(len(x),bool),256-len(picked));assert len(picked)==min(256,len(x))
 X=x[picked];ss=sup[picked];nns=nn[picked];counts['selected_total']=len(X);counts['selected_B']=int((ss<=.35).sum());counts['selected_A_only']=int((ss>.35).sum())
 D=cdist(A[picked],A[picked]);np.fill_diagonal(D,np.inf)
 out={'scope':'No labels read; not model/p99/actual safety','counts':counts,'keys':KEYS,'loo_q90_standardized_7d':loo,'selected_support_min_median_max':[float(z)for z in np.quantile(ss,[0,.5,1])],'selected_max_NN_ratio_n_p':nns.max(0).tolist(),'selected_pairwise_nearest_dist_min_median':[float(z)for z in np.quantile(D.min(1),[0,.5])],'pool_sha256_numeric_bytes':hashlib.sha256(np.ascontiguousarray(X,dtype='<f8').tobytes()).hexdigest()}
 return X,out
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--write',action='store_true');args=a.parse_args();x,out=pool();print(json.dumps(out,indent=2,allow_nan=False))
 if args.write:
  here=Path(__file__).resolve().parent;np.savez(here/'private_pool.npz',x=x,keys=np.asarray(KEYS));(here/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
