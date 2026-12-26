import os,sys,json,hashlib,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import pdist,cdist
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
ROOT=Path.cwd()
sys.path[:0]=[str(ROOT/'public_recovered'/'pilot'),str(ROOT/'public_recovered'/'recovered')]
import root_pilot as r
import cubic_pilot as rec
from mbcfet_kit import compact as c
GEO=r.GEO;IVD=r.IVD
FOLDS=(0,1);INNER=4;EPOCHS=64;BATCH_PER=32;LR=.002;WD=.0003;SEED=20261227
ARMS=('S_CP','S_PHYS','J_CP','J_PHYS')
AF=(slice(0,28),slice(28,42),slice(42,56))
DSEQ=(np.arange(0,14),np.arange(14,28),np.arange(28,35),np.arange(35,42),np.arange(42,56))
DV=np.r_[np.diff(c.VG_GRID),np.diff(c.VG_GRID),np.diff(c.VD_GRID[1:]),np.diff(c.VD_GRID[1:]),np.diff(c.VG_GRID)]
LEFT=np.concatenate([a[:-1] for a in DSEQ]);RIGHT=np.concatenate([a[1:] for a in DSEQ])
DF=(slice(0,26),slice(26,38),slice(38,51))
VG=np.r_[c.VG_GRID,c.VG_GRID,np.repeat(c.VDD/2,7),np.repeat(c.VDD,7)]
VD=np.r_[np.repeat(.05,14),np.repeat(c.VDD,14),c.VD_GRID[1:],c.VD_GRID[1:]]
TSTART=time.monotonic()
def need(q,msg):
    if not bool(q):raise ValueError(msg)
def checktime():
    need(time.monotonic()-TSTART<175,'wall cap, incomplete')
def foldid(text,n):
    order=np.argsort(np.array([hashlib.sha256(x.encode()).hexdigest() for x in text]))
    out=np.empty(len(order),int);out[order]=np.arange(len(order))%n
    return out
def physz(z):
    a=np.exp(z);a[:,2]+=1.
    need(np.all(np.isfinite(a)) and np.all(a>0) and np.all(a[:,2]>1) and np.all((a[:,0]>1e-9)&(a[:,0]<2.)),'strict positive compact')
    return a
def log_decoder(z,grad=True,iters=24):
    a=physz(z)
    vt,di,n,K,Rs,Cint,Cside=[a[:,i,None] for i in range(7)]
    cp={'Vt0':vt,'dibl':di,'n':n,'K':K,'Rs':Rs}
    I=c.ids(cp,VG,VD,iters=iters)
    need(np.all(np.isfinite(I)) and np.all(I>0),'positive current root')
    uc=(c.VG_GRID[None,:]-vt)/(n*c.PHIT);fc=.15+.85*expit(uc);C=Cint*fc+2*Cside
    val=np.column_stack([np.log10(I),np.log10(C)])
    if not grad:return val
    g=VG-I*Rs;d=VD-2*I*Rs
    need(np.all(d>0),'nonpositive effective drain')
    phi=n*c.PHIT;u=(g-vt+di*d)/phi;s=expit(u);sp=np.logaddexp(0.,u);q=phi*sp
    vs=.06+.25*q;r0=d/vs;rpow=r0**1.8;shp=r0/(1+rpow)**(1/1.8);dshp=(1+rpow)**(-1-1/1.8)
    Fq=K*(shp-.25*q*dshp*d/vs**2);Fg=Fq*s;Fd=Fq*s*di+K*q*dshp/vs;S=Fg+2*Fd;den=1+Rs*S
    need(np.all(np.isfinite(den)) and np.all(den>0),'implicit denominator')
    J=np.zeros((len(z),56,7));norm=den*I*np.log(10.)
    J[:,:42,0]=-Fg*vt/norm
    J[:,:42,1]=Fg*di*d/norm
    J[:,:42,2]=Fq*c.PHIT*(n-1)*(sp-u*s)/norm
    J[:,:42,3]=K*q*shp/norm
    J[:,:42,4]=-I*Rs*S/norm
    sc=expit(uc);fc0=.85*sc*(1-sc);normC=C*np.log(10.)
    J[:,42:,0]=-Cint*fc0*vt/(n*c.PHIT*normC)
    J[:,42:,2]=-Cint*fc0*uc*(n-1)/(n*normC)
    J[:,42:,5]=Cint*fc/normC
    J[:,42:,6]=2*Cside/normC
    need(np.isfinite(J).all(),'finite Jacobian')
    return val,J
def observed(df,cols):
    y=df[cols].to_numpy(float)
    need(np.all(np.isfinite(y)) and np.all(y[:,IVD]>0) and np.all(y[:,44:]>0) and np.all(y[:,[28,36]]==0),'observed curve schema')
    return np.column_stack([y[:,:28],np.log10(y[:,IVD]),np.log10(y[:,44:])])
def derivatives(y):return (y[:,RIGHT]-y[:,LEFT])/DV
def check_decoder(z,w,share):
    z=z[:16];w=w[:16]
    y,j=log_decoder(z)
    f=r.forward(z,w,share);native=np.column_stack([f[:,:28],np.log10(f[:,IVD]),np.log10(f[:,44:])])
    parity=float(np.max(abs(y-native)));need(parity<2e-12,'native forward parity')
    maxerr=0.;maxrel=0.
    for k in range(7):
        e=np.zeros(7);e[k]=.001
        fd=(log_decoder(z+e,False,48)-log_decoder(z-e,False,48))/.002
        er=abs(fd-j[:,:,k]);mag=np.maximum(abs(fd),abs(j[:,:,k]))
        need(np.all((er<=3e-6)|(er<=.03*mag)),'continuous gradient train FD')
        maxerr=max(maxerr,float(er.max()));maxrel=max(maxrel,float(np.max(np.divide(er,mag,out=np.zeros_like(er),where=mag>1e-5))))
    return dict(parity_max_abs_log10=parity,fd_abs_max=maxerr,fd_rel_max_where_slope_gt_1e_5=maxrel,train_rows=len(z),decoder_gradient_entries=int(j.size))
def basefit(tr,z,te):
    sx=StandardScaler().fit(r.feature_raw(tr));x=sx.transform(r.feature_raw(tr));xh=sx.transform(r.feature_raw(te))
    p=PolynomialFeatures(3,include_bias=False).fit(x);sp=StandardScaler().fit(p.transform(x));X=sp.transform(p.transform(x));Xh=sp.transform(p.transform(xh))
    rz=z-rec.offset(tr,True);s=StandardScaler().fit(rz)
    m=Ridge(alpha=.1).fit(X,s.transform(rz));base=s.inverse_transform(m.predict(Xh))+rec.offset(te,True)
    v=np.exp(z[:,0])-tr.Vth0.to_numpy();sy=StandardScaler().fit(v[:,None]);t=sy.transform(v[:,None]);ridge=Ridge(alpha=.1).fit(X,t)
    trend=ridge.predict(Xh).reshape(-1,1);e=t-ridge.predict(X).reshape(-1,1)
    dist=pdist(x);ell=np.median(dist[dist>0]);K=np.exp(-cdist(x,x,'sqeuclidean')/(2*ell*ell));K.flat[::len(K)+1]+=.001
    sol=cho_solve(cho_factor(K),e);cor=np.exp(-cdist(xh,x,'sqeuclidean')/(2*ell*ell))@sol
    vt=te.Vth0.to_numpy()+sy.inverse_transform(trend+cor).ravel();need(np.all((vt>1e-9)&(vt<2.)) and np.isfinite(vt).all(),'frozen offset Vt0 domain')
    base[:,0]=np.log(vt);physz(base);return base
def geom_features(df):
    x=r.feature_raw(df);lo=np.array([c.BOUNDS[k][0]for k in GEO],float);hi=np.array([c.BOUNDS[k][1]for k in GEO],float)
    ix=[0,1,2,3,4,7];lo[ix]=np.log(lo[ix]);hi[ix]=np.log(hi[ix]);v=2*(x-lo)/(hi-lo)-1
    need(np.isfinite(v).all() and np.all(np.abs(v)<=1+1e-12),'geometry box')
    return v
def bounds(z,sc):
    b=np.broadcast_to(np.minimum(3*sc,.25),z.shape).copy()
    b[:,0]=np.minimum(b[:,0],.5*np.minimum(z[:,0]-np.log(1e-9),np.log(2.)-z[:,0]))
    need(np.all(b>0),'strict bounded correction')
    return b
def setup(df,mask,cols,fold,p):
    tr=df.loc[~mask].reset_index(drop=True);te=df.loc[mask].reset_index(drop=True)
    z,_=rec.recover(tr,cols);yr=observed(tr,cols);yh=te[cols].to_numpy(float)
    inner=foldid([f'ASK2027-Task1-JOINT-PHYS-v1:{p}:{fold}:{x}'for x in tr.design_id],INNER)
    oof=np.empty_like(z)
    for k in range(INNER):
        checktime();h=inner==k;t=~h;need((t.sum(),h.sum())==(720,240),'inner fold')
        oof[h]=basefit(tr.loc[t],z[t],tr.loc[h,GEO])
    full=basefit(tr,z,te[GEO]);share=r.shares(tr)
    need(all(np.all(v>0) and abs(v.sum()-1)<1e-12 for v in share),'share physics')
    gcheck=check_decoder(oof,tr.W.to_numpy(),share)
    p0=log_decoder(oof,False);err=p0-yr;errd=derivatives(p0)-derivatives(yr)
    sc=np.maximum((z-oof).std(axis=0),1e-6);sobs=np.array([max(1e-5,np.sqrt((err[:,s]**2).mean()))for s in AF]);sder=np.array([max(1e-5,np.sqrt((errd[:,s]**2).mean()))for s in DF])
    return dict(X=geom_features(tr),Xh=geom_features(te),z=oof,zh=full,cp=z,yy=yr,yh=yh,b=bounds(oof,sc),bh=bounds(full,sc),sc=sc,obs_scale=sobs,der_scale=sder,share=share,w=te.W.to_numpy(),gradient_check=gcheck,inner_counts=[int((inner==k).sum())for k in range(INNER)])
def hub(v):
    a=abs(v);return np.where(a<.5,v*v, a-.25),np.clip(v/.5,-1.,1.)
def loss_grad(z,D,ii,physics,correction,iters=24):
    e=(D['z'][ii]-D['cp'][ii])/D['sc']+correction/D['sc'];ls,g=hub(e);l=float(ls.mean());g=g/(e.size*D['sc'])
    if not physics:return l,g
    pred,J=log_decoder(z,True,iters);obs=D['yy'][ii];e=pred-obs;dp=derivatives(pred)-derivatives(obs)
    gpred=np.zeros_like(pred);gradD=np.zeros_like(dp)
    for k,s in enumerate(AF):
        scale=D['obs_scale'][k];a,b=hub(e[:,s]/scale);l+=float(a.mean())/3;gpred[:,s]+=b/(a.size*scale*3)
    for k,s in enumerate(DF):
        scale=D['der_scale'][k];a,b=hub(dp[:,s]/scale);l+=.25*float(a.mean())/3;gradD[:,s]+=.25*b/(a.size*scale*3)
    for k,(a,b) in enumerate(zip(LEFT,RIGHT)):
        q=gradD[:,k]/DV[k];gpred[:,b]+=q;gpred[:,a]-=q
    g+=np.einsum('bo,boj->bj',gpred,J)
    need(np.isfinite(l) and np.isfinite(g).all(),'train loss/grad finite')
    return l,g
def init(joint,seed):
    rg=np.random.default_rng(seed);H=24 if joint else 17;par={}
    def layer(tag,a,b):
        lim=np.sqrt(6/(a+b));par[tag+'W']=rg.uniform(-lim,lim,(a,b));par[tag+'b']=np.zeros(b)
    for prefix in (['shared']if joint else ['n','p']):
        layer(prefix+'1',8,H);layer(prefix+'2',H,H)
    for p in 'np':layer(p+'out',H,7)
    need(sum(x.size for x in par.values())==(1166 if joint else 1170),'matched params')
    return par
def net(par,p,joint,x):
    q='shared' if joint else p
    a=np.tanh(x@par[q+'1W']+par[q+'1b']);b=np.tanh(a@par[q+'2W']+par[q+'2b'])
    raw=b@par[p+'outW']+par[p+'outb'];out=np.tanh(raw)
    return out,(x,a,b,q,out)
def back(par,gout,cache,p,gg):
    x,a,b,q,out=cache;dr=gout*(1-out*out)
    gg[p+'outW']+=b.T@dr;gg[p+'outb']+=dr.sum(0)
    db=(dr@par[p+'outW'].T)*(1-b*b);gg[q+'2W']+=a.T@db;gg[q+'2b']+=db.sum(0)
    da=(db@par[q+'2W'].T)*(1-a*a);gg[q+'1W']+=x.T@da;gg[q+'1b']+=da.sum(0)
def batch(par,D,inds,joint,physics,iters=24):
    gg={k:np.zeros_like(a)for k,a in par.items()};total=0.
    for p in 'np':
        d=D[p];ii=inds[p];u,ch=net(par,p,joint,d['X'][ii])
        correction=u*d['b'][ii];z=d['z'][ii]+correction;l,g=loss_grad(z,d,ii,physics,correction,iters);total+=.5*l
        back(par,.5*g*d['b'][ii],ch,p,gg)
    return total,gg
def train(D,arm,fold):
    joint=arm.startswith('J');physics=arm.endswith('PHYS')
    par=init(joint,SEED+fold*10+(0 if joint else 1))
    rng=np.random.default_rng(SEED+100+fold);m={k:np.zeros_like(a)for k,a in par.items()};v={k:np.zeros_like(a)for k,a in par.items()}
    first={p:np.arange(8)for p in 'np'};l0,g=batch(par,D,first,joint,physics);er=[];rel=[]
    itr=48 if physics else 24;eps=1e-4 if physics else 1e-6
    _,gcheck=batch(par,D,first,joint,physics,itr)
    for k in par:
        j=np.unravel_index(np.argmax(abs(gcheck[k])),gcheck[k].shape);orig=par[k][j]
        par[k][j]=orig+eps;vp=batch(par,D,first,joint,physics,itr)[0];par[k][j]=orig-eps;vm=batch(par,D,first,joint,physics,itr)[0];par[k][j]=orig
        fd=(vp-vm)/(2*eps);true=gcheck[k][j];ae=abs(true-fd);mag=max(abs(true),abs(fd));er.append(ae);rel.append(ae/max(mag,1e-12))
        need((ae<=1e-5 or ae<=.03*mag) if physics else ae<1e-6,'full head loss gradient FD')
    t=0;last=0.
    for e in range(EPOCHS):
        checktime();order={p:rng.permutation(len(D[p]['X']))for p in 'np'}
        for a in range(0,len(order['n']),BATCH_PER):
            ii={p:order[p][a:a+BATCH_PER]for p in 'np'};t+=1
            l,gg=batch(par,D,ii,joint,physics);last=l
            for k in par:
                g=gg[k];m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
                par[k]*=(1-LR*WD)
                par[k]-=LR*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
    res={}
    for p in 'np':
        d=D[p];pred,_=net(par,p,joint,d['Xh']);z=d['zh']+pred*d['bh'];physz(z);res[p]=z
    return res,dict(params=sum(x.size for x in par.values()),updates=t,first_batch_loss=l0,last_batch_loss=last,head_FULL_LOSS_FD_abs_max=max(er),head_FULL_LOSS_FD_rel_max=max(rel),head_FD_root_iters=itr,head_FD_step=eps)
def measure(z,D):
    physz(z);f=r.forward(z,D['w'],D['share']);y=D['yh'];need(np.isfinite(f).all() and np.all(f[:,[28,36]]==0) and np.all(f[:,np.r_[IVD,44:58]]>0),'curve validity')
    logd0=np.log10(f[:,29:36]);logd1=np.log10(f[:,37:44]);cv=np.log10(f[:,44:])
    inc=[np.diff(f[:,:14],axis=1),np.diff(f[:,14:28],axis=1),np.diff(logd0,axis=1),np.diff(logd1,axis=1),np.diff(cv,axis=1),f[:,14:28]-f[:,:14],logd1-logd0]
    bad=sum(np.any(v<-1e-10,axis=1).sum()for v in inc);closure=float(abs(np.log10(f[:,43])-f[:,27]).max())
    de=np.abs(f[:,:28]-y[:,:28]).mean(1);dr=np.abs(f[:,IVD]/y[:,IVD]-1).mean(1);cr=np.abs(f[:,44:]/y[:,44:]-1).mean(1);io=y[:,14]-f[:,14]
    conf={}
    for t in (3e-9,6e-9):
        pred=10**f[:,14]<=t;true=10**y[:,14]<=t;conf[str(t)]={'false_safe':int((pred&~true).sum()),'false_abstain':int((~pred&true).sum())}
    return dict(IdVg_decade=float(de.mean()),IdVd_relative=float(dr.mean()),Cgg_relative=float(cr.mean()),composite=float((de+dr+cr).mean()/.3),p95_Ioff=float(np.quantile(abs(io),.95)),p95_Ioff_optimism=float(np.quantile(np.maximum(io,0),.95)),thresholds=conf,physical_increment_violations=int(bad),same_bias_endpoint_max_abs_decades=closure)
def gates(x,b):
    g={k:x[k]<=1.05*b[k] for k in ('IdVg_decade','IdVd_relative','Cgg_relative')}
    g.update(p95_reduction=x['p95_Ioff']<=.95*b['p95_Ioff'],optimism=x['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-12,physical=x['physical_increment_violations']==0 and x['same_bias_endpoint_max_abs_decades']<=1e-8)
    for k in b['thresholds']:g['false_safe_'+k]=x['thresholds'][k]['false_safe']<=b['thresholds'][k]['false_safe']
    return g
def main():
    allowed={p:(r.KIT/'data'/f'device_train_{p}.csv').resolve()for p in 'np'};reader=pd.read_csv;reads=[]
    def guarded(path,*a,**kw):
        f=Path(path).resolve();need(f in set(allowed.values()),'unauthorized CSV read');reads.append(f);return reader(path,*a,**kw)
    pd.read_csv=guarded
    try:
        dfs={p:pd.read_csv(allowed[p]) for p in 'np'}
        cols={p:[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]for p,d in dfs.items()}
        need(all(len(d)==1200 and d.design_id.is_unique and not d[GEO].duplicated().any() and len(cols[p])==58 for p,d in dfs.items()),'nominal contract')
        fold={p:foldid([f'ASK2027-Task1-OOF-v1:{p}:{i}'for i in d.design_id],5)for p,d in dfs.items()}
        need(len(reads)==2,'data scope')
        cells={}
        for k in FOLDS:
            checktime();D={}
            unionh=set().union(*(set(map(tuple,dfs[p].loc[fold[p]==k,GEO].to_numpy()))for p in 'np'))
            for p,d in dfs.items():
                h=fold[p]==k;need((h.sum(),(~h).sum())==(240,960) and not (unionh&set(map(tuple,d.loc[~h,GEO].to_numpy()))),'cross-polarity held geometry leak')
                D[p]=setup(d,h,cols[p],k,p)
            cur={p:{'train':960,'held':240,'gradient_check':D[p]['gradient_check'],'inner_counts':D[p]['inner_counts'],'offset_RBF':measure(D[p]['zh'],D[p])}for p in 'np'}
            print('BASE',k,json.dumps(cur,allow_nan=False),flush=True)
            for arm in ARMS:
                pred,diag=train(D,arm,k)
                for p in 'np':
                    m=measure(pred[p],D[p]);cur[p][arm]=m
                    cur[p][arm+'_diagnostics']=diag
                    cur[p][arm+'_gates_vs_offset']=gates(m,cur[p]['offset_RBF'])
                print('ARM',k,arm,json.dumps({p:cur[p][arm]for p in 'np'},allow_nan=False),flush=True)
            for p in 'np':
                cells[p+'_'+str(k)]=cur[p]
            print('PAIR',k,json.dumps({p:cur[p]for p in 'np'},allow_nan=False),flush=True)
        groups={'all4':list(cells),'n':[n for n in cells if n.startswith('n_')],'p':[n for n in cells if n.startswith('p_')]}
        mk=('IdVg_decade','IdVd_relative','Cgg_relative','composite','p95_Ioff','p95_Ioff_optimism')
        means={g:{a:{m:float(np.mean([cells[n][a][m]for n in names]))for m in mk}for a in ('offset_RBF',*ARMS)}for g,names in groups.items()}
        passes={a:sum(sum(v[a+'_gates_vs_offset'].values())for v in cells.values()) for a in ARMS}
        con={'joint_CP':('J_CP','S_CP'),'joint_PHYS':('J_PHYS','S_PHYS'),'physics_separate':('S_PHYS','S_CP'),'physics_joint':('J_PHYS','J_CP'),'joint_physics_vs_offset':('J_PHYS','offset_RBF')}
        contrast={k:{'pooled_composite_relative_gain':float(1-means['all4'][a]['composite']/means['all4'][b]['composite']),'polarity_composite_nonharm':{p:bool(means[p][a]['composite']<=1.05*means[p][b]['composite'])for p in 'np'}}for k,(a,b)in con.items()}
        out=dict(scope='First two prelocked paired prior Task1 OOF folds, actual supplied TRAIN-only compact hard-constraint shared vs separate head and observable derivative loss; no claim full5/official score/adoption.',completed_cells=len(cells),cells=cells,groups=means,contrast=contrast,noharm_count_vs_offset=passes,noharm_total_per_arm=32,wall_s=time.monotonic()-TSTART,adopted=False)
        print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
    finally:pd.read_csv=reader
if __name__=='__main__':main()
