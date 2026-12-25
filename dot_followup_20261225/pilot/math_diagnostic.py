"""Actual kit controlled K/R perturbation diagnostic: no fit, aggregate output only."""
import sys, pathlib, numpy as np, pandas as pd
from scipy.special import expit
kit=next((pathlib.Path(__file__).resolve().parent.parent.parent/'track1_in'/'extracted').iterdir())
sys.path.insert(0,str(kit))
from mbcfet_kit import compact as c
def rescale(cp,k=1.,r=1.):
    t=dict(cp);t['K']=t['K']*k
    for key in ('Rs','Rc','Rv','Rx'):t[key]=t[key]*r
    return t
def curves(cp,iters=24):
    vg=np.r_[c.VG_GRID,c.VG_GRID,np.repeat(c.VDD/2,7),np.repeat(c.VDD,7)][None,:]
    vd=np.r_[np.repeat(.05,14),np.repeat(c.VDD,14),c.VD_GRID[1:],c.VD_GRID[1:]][None,:]
    z={k:v[:,None] for k,v in cp.items() if np.ndim(v)==1}
    I=c.ids(z,vg,vd,iters=iters);return np.c_[np.log10(I[:,:28]),I[:,28:]]
def score(a,y):
    delta=np.abs(a-y);lg=delta[:,:28].mean(1);rel=(delta[:,28:]/np.abs(y[:,28:])).mean(1)
    return (lg+rel)/.2,lg,rel,delta[:,14],delta[:,27]
def deriv(cp,I,vg,vd):
    ir=I*cp['Rs'];u,w=vg-ir,vd-2*ir;nphi=cp['n']*c.PHIT
    z=(u-cp['Vt0']+cp['dibl']*w)/nphi;t=nphi*np.logaddexp(0,z);a=.06+.25*t
    b=1/(1+(w/a)**1.8);A=expit(z)*(1/t-.25*b/a)
    h=ir*(A+2*(cp['dibl']*A+b/w));return 1/(1+h),-h/(1+h),h
for p in 'np':
    d=pd.read_csv(kit/f'data/device_train_{p}.csv');cp=c.finalize({k:d[k].to_numpy() for k in c.CP_KEYS},d.W.to_numpy())
    obs=d[[k for k in d if k.startswith('logId_')]+[k for k in d if k.startswith('Id_') and not k.endswith('0.000')]].to_numpy()
    raw=curves(cp);assert raw.shape==obs.shape==(1200,42) and (obs[:,28:]>0).all()
    ion=c.ids(cp,c.VDD,c.VDD,iters=64);rp=1.05*cp['Rs'];w=c.VDD-2*ion*rp;assert (w>0).all()
    comp_k=ion/(c.id_int(dict(cp,K=np.ones(len(d))),c.VDD-ion*rp,w));ratio=comp_k/cp['K'];comp=rescale(cp,ratio,1.05);r5=rescale(cp,1,1.05)
    print(p,'K compensation ratio min/mean/max',ratio.min(),ratio.mean(),ratio.max())
    for i in (24,64):
        v=c.ids(comp,c.VDD,c.VDD,iters=i)/c.ids(cp,c.VDD,c.VDD,iters=i)-1
        print('comp exact max relative',i,np.abs(v).max())
    restore=c.ids(r5,c.VDD,c.VDD,iters=64)/ion-1;print('restoration mean/on all lower',restore.mean(),(restore<0).all())
    for bias,vg,vd in [('on',c.VDD,c.VDD),('off',0,c.VDD),('mid',c.VDD/2,c.VDD)]:
        dK,dR,h=deriv(cp,c.ids(cp,vg,vd,iters=64),vg,vd);eps=1e-5
        def logI(k,r):return np.log(c.ids(rescale(cp,np.exp(k),np.exp(r)),vg,vd,iters=64))
        print(bias,'h median,p95,max',np.median(h),np.percentile(h,95),h.max(),'maxFDerr',np.abs(dK-(logI(eps,0)-logI(-eps,0))/(2*eps)).max(),np.abs(dR-(logI(0,eps)-logI(0,-eps))/(2*eps)).max())
    methods={'raw':cp,'Kplus5':rescale(cp,1.05,1),'Rplus5':r5,'bothplus5':rescale(cp,1.05,1.05),'Rplus5_compK_on':comp}
    pred={k:curves(v) for k,v in methods.items()};assert all(np.isfinite(a).all() for a in pred.values())
    print('zero drain max',max(np.max(np.abs(c.ids(v,vg,0))) for v in methods.values() for vg in (c.VDD/2,c.VDD)))
    print('Cgg exact unchanged max',np.abs(c.cvg(cp)-c.cvg(comp)).max())
    for name,mask in [('all',np.ones(len(d),dtype=bool)),('lowW',d.W<=d.W.quantile(.2)),('joint',(d.Lg<=d.Lg.quantile(.3))&(d.Tsh>=d.Tsh.quantile(.7)))]:
        mask=np.asarray(mask);print(name,'n',mask.sum())
        for label,target in [('obs',obs),('self',raw)]:
            s={m:score(a,target) for m,a in pred.items()};a,b=s['Rplus5'],s['Rplus5_compK_on']
            print(label,'restore worse full IV/on count',((a[0]>b[0])&mask).sum(),((a[4]>b[4])&mask).sum())
            for m,x in s.items():print(m,'IV/logMAE/MARE mean,p95Ioff',*(q[mask].mean() for q in x[:3]),np.percentile(x[3][mask],95))
