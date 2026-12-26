"""Authentic matched-capacity joint/separate direct CP TabM; actual data only."""
import os,sys,json,time,hashlib,importlib.metadata
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd,torch,tabm
from sklearn.preprocessing import StandardScaler
H=Path(__file__).resolve().parent;P=H.parent
sys.path.insert(0,str(P/'nominal_shared_classical_20261226'))
import baseline as b
r=b.r;c=b.c
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
EPOCH=256;BATCH=64;MET=('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff')
def check(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,o):q=p.with_suffix('.tmp');q.write_text(json.dumps(o,allow_nan=False,indent=2));q.replace(p)
def carrier(d):
    o=c.offset(d,True);v=d.Vth0.to_numpy();check(np.all(v>0),'positive input Vth0 required');o[:,0]=np.log(v);return o
def make(w):
    return tabm.TabM.make(n_num_features=9,d_out=7,arch_type='tabm',k=8,n_blocks=2,d_block=w,dropout=0.)
def fit(x,y,xh,w,seed):
    tx=torch.tensor(x,dtype=torch.float32);ty=torch.tensor(y,dtype=torch.float32);th=torch.tensor(xh,dtype=torch.float32)
    torch.manual_seed(seed);m=make(w);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0003)
    rng=torch.Generator().manual_seed(seed+100);t=time.monotonic();steps=0
    for epoch in range(EPOCH):
        m.train()
        for ix in torch.randperm(len(tx),generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True);out=m(tx[ix]);check(out.shape==(len(ix),8,7),'official TabM output shape')
            e=ty[ix,None,:].expand_as(out);loss=torch.nn.functional.smooth_l1_loss(out,e,beta=.5)
            check(torch.isfinite(loss),'invalid loss');loss.backward();opt.step();steps+=1
    m.eval()
    with torch.no_grad():pred=m(th).mean(1).numpy().astype(float)
    check(pred.shape==(len(th),7) and np.isfinite(pred).all(),'invalid prediction')
    return pred,dict(parameters=sum(v.numel()for v in m.parameters()),steps=steps,examples_per_epoch=len(x),seed=seed,wall_s=time.monotonic()-t)
def decode_and_check(z,d,sh):
    check(z.shape==(len(d),7) and np.isfinite(z).all(),'invalid encoded output')
    cp=r.decode(z,d.W.to_numpy(),sh)
    check(all(np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in r.CP_KEYS),'invalid positive CP decoder')
    check(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2.)&(cp['n']>=1.)),'physical threshold domain')
    return r.forward(z,d.W.to_numpy(),sh)
def gates(m,q,p95_reduction=True):
    z={k:m[k]<=1.05*q[k]for k in MET[:3]}
    z['p95_gate']=m['p95_Ioff']<=(.95 if p95_reduction else 1.05)*q['p95_Ioff']
    z['optimism']=m['p95_Ioff_optimism']<=q['p95_Ioff_optimism']+1e-12
    z.update({'false_safe_'+k:m['thresholds'][k]['false_safe']<=q['thresholds'][k]['false_safe']for k in q['thresholds']})
    pp=m['compatibility'];z['physical']=not pp['invalid'] and not any(pp['negative_increment_rows'].values()) and not pp['same_bias_endpoint_gt_1e_8_rows']
    return {k:bool(v)for k,v in z.items()}
def main():
    check(importlib.metadata.version('tabm')=='0.0.3','wrong model release')
    torch.manual_seed(0);check(sum(p.numel()for p in make(32).parameters())==4512 and sum(p.numel()for p in make(55).parameters())==8928,'parameter count changed')
    paths={p:(r.KIT/'data'/f'device_train_{p}.csv').resolve() for p in 'np'}
    support=[Path(__file__),H/'LOCK.md',P/'nominal_shared_classical_20261226/baseline.py',Path(r.__file__),Path(c.__file__)]
    support.extend([r.KIT/'mbcfet_kit/compact.py',Path.cwd()/'public_recovered/task1_vt_offset_oof/vt_offset_oof.py',Path.cwd()/'public_recovered/task1_oof/task1_oof.py'])
    before={str(p):sha(p)for p in [*paths.values(),*support]}
    rawread=pd.read_csv;seen=[]
    def guarded(p,*a,**k):
        q=Path(p).resolve();check(q in set(paths.values()),'unexpected csv read');seen.append(q);return rawread(p,*a,**k)
    pd.read_csv=guarded
    try:
        D={p:pd.read_csv(q)for p,q in paths.items()}
        for p,d in D.items():check(len(d)==1200 and d.design_id.is_unique and not d[r.GEO].duplicated().any(),'schema or groups')
        folds={p:b.folds(D[p],p)for p in 'np'};cells={};pool={k:[]for k in ('separate','joint','offset_RBF')};ypool=[];plabel=[]
        for fold in (0,1):
            stuff=[]
            for i,p in enumerate('np'):
                d=D[p];cols=b.curve_cols(d);h=folds[p]==fold;tr=d.loc[~h].copy();te=d.loc[h].copy();hx=te[r.GEO].copy()
                check(len(tr)==960 and len(te)==240 and set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(map(tuple,hx.to_numpy())),'split leak')
                z,_=c.recover(tr,cols);rawcp=np.exp(z);check(np.isfinite(rawcp).all() and (rawcp>0).all(),'train recovery')
                sh=r.shares(tr);xsc=StandardScaler().fit(r.feature_raw(tr))
                pf=-1. if p=='n' else 1.
                xt=np.column_stack([xsc.transform(r.feature_raw(tr)),np.full(len(tr),pf)])
                xv=np.column_stack([xsc.transform(r.feature_raw(hx)),np.full(len(te),pf)])
                sy=StandardScaler().fit(z-carrier(tr));yt=sy.transform(z-carrier(tr))
                base_cp,base_f,base_sh=b.exact_offset(tr,hx,cols,z=z)
                check(all(np.array_equal(a,q)for a,q in zip(sh,base_sh)),'share parity')
                pred,diag=fit(xt,yt,xv,32,202612261600+100*fold+i)
                sep=sy.inverse_transform(pred)+carrier(hx)
                stuff.append(dict(p=p,xt=xt,xv=xv,yt=yt,hx=hx,te=te,cols=cols,sy=sy,sh=sh,sep=sep,base_cp=base_cp,base_f=base_f,diag=diag))
            joint_pred,jdiag=fit(np.concatenate([o['xt']for o in stuff]),np.concatenate([o['yt']for o in stuff]),np.concatenate([o['xv']for o in stuff]),55,202612261600+100*fold+10)
            check(jdiag['steps']==sum(o['diag']['steps']for o in stuff),'total update count unmatched')
            for i,o in enumerate(stuff):
                p=o['p'];n=p+'_'+str(fold);y=o['te'][o['cols']].to_numpy(float);k=slice(240*i,240*(i+1));joint=o['sy'].inverse_transform(joint_pred[k])+carrier(o['hx'])
                arms={'offset_RBF':(o['base_cp'],o['base_f']),'separate':(o['sep'],decode_and_check(o['sep'],o['hx'],o['sh'])),'joint':(joint,decode_and_check(joint,o['hx'],o['sh']))}
                ms={a:b.metrics(y,f)for a,(z,f)in arms.items()}
                # No fitted held recovery: CP label ratio is diagnostic vs provided noisy extracted held labels, not identifiable sub-components.
                rawcp=np.exp(r.rawz(o['te']));cpdiag={a:dict(zip(r.KEYS,np.mean(np.abs(np.exp(z)/rawcp-1.),axis=0).tolist()))for a,(z,f)in arms.items()}
                gs={'joint_vs_separate':gates(ms['joint'],ms['separate']),'joint_vs_offset':gates(ms['joint'],ms['offset_RBF']),'separate_vs_offset':gates(ms['separate'],ms['offset_RBF'])}
                nh={'joint_vs_separate':gates(ms['joint'],ms['separate'],False),'joint_vs_offset':gates(ms['joint'],ms['offset_RBF'],False)}
                cells[n]=dict(train=960,held=240,metrics=ms,CP_raw_extracted_relative_diagnostic=cpdiag,historical_gates=gs,noharm_gates=nh,separate_training=o['diag'],joint_training=jdiag)
                ypool.append(y);plabel.append(p)
                for a,(z,f)in arms.items():pool[a].append(f)
                check(before=={str(p):sha(p)for p in [*paths.values(),*support]},'inputs changed')
                atomic(H/'partial_private.json',dict(cells=cells,complete=len(cells)==4,private_bindings=before))
                print(n,{a:{k:ms[a][k]for k in MET}for a in ms},flush=True)
        check(len(cells)==4 and seen==list(paths.values()),'complete/data reads')
        groups={'all4':list(range(4)),'n2':[i for i,p in enumerate(plabel)if p=='n'],'p2':[i for i,p in enumerate(plabel)if p=='p']}
        ag={};material={}
        for g,ix in groups.items():
            y=np.concatenate([ypool[i]for i in ix]);ag[g]={a:b.metrics(y,np.concatenate([fs[i]for i in ix]))for a,fs in pool.items()}
            material[g]={a:{k:bool(ag[g]['joint'][k]<=.95*ag[g][a][k])for k in MET}for a in ('separate','offset_RBF')}
        gate_sum={k:sum(sum(v['historical_gates'][k].values())for v in cells.values())for k in cells['n_0']['historical_gates']}
        nh_sum={k:sum(sum(v['noharm_gates'][k].values())for v in cells.values())for k in cells['n_0']['noharm_gates']}
        ok=all(all(z.values())for z in material['all4'].values()) and gate_sum['joint_vs_separate']==32 and gate_sum['joint_vs_offset']==32
        out=dict(scope='Two historical nominal TRAIN folds, actual provided curves, fold-only recovered CP labels; no official score, independent circuit labels or old per-fold parity available.',
            tabm_version=importlib.metadata.version('tabm'),torch_version=torch.__version__,folds=[0,1],training_rows_per_polarity_fold=960,held_memberships=960,
            separate_total_params=9024,joint_params=8928,epochs=EPOCH,batch=BATCH,lr=.002,weight_decay=.0003,huber_beta=.5,
            cells=cells,groups=ag,material_pooled=material,historical_gates_pass=gate_sum,historical_gate_total_per_comparison=32,
            nonharm_pass=nh_sum,nonharm_total_per_comparison=32,research_gate=ok,adopted=False)
        atomic(H/'aggregate_public_safe.json',out);print('COMPLETE',json.dumps({k:v for k,v in out.items()if k!='cells'},allow_nan=False),flush=True)
    finally:pd.read_csv=rawread
if __name__=='__main__':main()
