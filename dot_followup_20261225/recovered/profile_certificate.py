"""Profile localization/curvature diagnostic; numerical margins, no directed rounding."""
import sys,pathlib,numpy as np,pandas as pd
from scipy.special import expit
kit=next((pathlib.Path(__file__).resolve().parent.parent.parent/'track1_in'/'extracted').iterdir());sys.path.insert(0,str(kit))
from mbcfet_kit import compact as c
VG=np.r_[c.VG_GRID,c.VG_GRID,np.repeat(c.VDD/2,7),np.repeat(c.VDD,7)][None,:]
VD=np.r_[np.repeat(.05,14),np.repeat(c.VDD,14),c.VD_GRID[1:],c.VD_GRID[1:]][None,:]
for p in ('n','p'):
 d=pd.read_csv(kit/f'data/device_train_{p}.csv');obs=d[[k for k in d if k.startswith('logId_')]+[k for k in d if k.startswith('Id_') and not k.endswith('0.000')]].to_numpy(); I=np.c_[10**obs[:,:28],obs[:,28:]]
 N,q=I.shape;D=((d.Vtlin-d.Vtsat).to_numpy()/.6)[:,None];vt=d.Vtlin.to_numpy()[:,None]+.05*D;n=d.SS.to_numpy()[:,None]/(1000*c.PHIT*np.log(10));ph=n*c.PHIT
 cp={'n':n,'Vt0':vt,'dibl':D,'K':np.ones((N,1))};Rlim=.999*np.min(VD/(2*I),axis=1);IR=I*Rlim[:,None];alpha=(1+2*D)*IR;beta=2*IR;logI=np.log(I)
 def obj(t, details=False):
    u=VG-IR*t[:,None];w=VD-beta*t[:,None];ell=logI-np.log(c.id_int(cp,u,w));m=ell.mean(1);a=ell-m[:,None];f=(a*a).mean(1)
    if not details:return f
    z=(u-vt+D*w)/ph;T=ph*np.logaddexp(0,z);b=1/(1+(w/(.06+.25*T))**1.8);A=expit(z)*(1/T-.25*b/(.06+.25*T));ep=IR*((1+2*D)*A+2*b/w);grad=2*np.mean(a*(ep-ep.mean(1)[:,None]),axis=1)
    return f,grad,m,ell
 lo=np.zeros(N);hi=np.ones(N);phi=(np.sqrt(5)-1)/2
 a=hi-phi*(hi-lo);b=lo+phi*(hi-lo);fa=obj(a);fb=obj(b)
 for _ in range(64):
    left=fa<=fb; hi2=np.where(left,b,hi);lo2=np.where(left,lo,a)
    a2=np.where(left,hi2-phi*(hi2-lo2),b);b2=np.where(left,a,lo2+phi*(hi2-lo2));lo,hi,a,b=lo2,hi2,a2,b2;fa,fb=obj(a),obj(b)
 t0=(lo+hi)/2;f0,grad,k,ell=obj(t0,True)
 def encl(l,h):
    l=l[:,None];h=h[:,None];u1=VG-IR*l;u0=VG-IR*h;w1=VD-beta*l;w0=VD-beta*h;assert (w0>0).all()
    z1=(u1-vt+D*w1)/ph;z0=(u0-vt+D*w0)/ph;T1=ph*np.logaddexp(0,z1);T0=ph*np.logaddexp(0,z0);a1=.06+.25*T1;a0=.06+.25*T0
    b0=1/(1+(w1/a0)**1.8);b1=1/(1+(w0/a1)**1.8);s1=expit(z1);s0=expit(z0);P0=s1/T1;P1=s0/T0
    A0=P0*(1-.25*b1*T1/a1);A1=P1*(1-.25*b0*T0/a0);L=IR*((1+2*D)*A0+2*b0/w1);U=IR*((1+2*D)*A1+2*b1/w0)
    BT=np.maximum(alpha**2*P1*(1-s0)/ph,(alpha*P1)**2);Br1=np.maximum(beta/w0,.25*alpha*s1/a0);Br2=np.maximum((beta/w0)**2+.25*alpha**2*s1*(1-s0)/(ph*a0),(.25*alpha*s1/a0)**2)
    E=BT+b1*Br2+.45*Br1**2
    return L,U,E,logI-np.log(c.id_int(cp,u1,w1)),logI-np.log(c.id_int(cp,u0,w0))
 L,U,_,_,_=encl(np.zeros(N),np.ones(N));m=L[:,27]-U[:,14];assert (m>0).all();rho=(np.sqrt(2*q*f0)+np.abs(ell[:,27]-ell[:,14]))/m;l=np.maximum(0,t0-rho);h=np.minimum(1,t0+rho)
 LL,UU,E,EL,EU=encl(l,h); A=np.maximum(np.maximum(LL[:,:,None]-UU[:,None,:],LL[:,None,:]-UU[:,:,None]),0.)
 VL=np.sum(A**2,axis=(1,2))/(2*q*q);VU=np.mean(np.maximum(np.abs(EL-k[:,None]),np.abs(EU-k[:,None]))**2,axis=1);WU=np.mean(E**2,axis=1);B=2*(VL-np.sqrt(VU*WU))
 print(p,N,'profile mean/max',f0.mean(),f0.max(),'maxAbsGrad',np.abs(grad).max(),'min on-off global slope gap',m.min(),'rho median/max',np.median(rho),rho.max(),'min/median lower curvature',B.min(),np.median(B),'positive curvature',sum(B>0),'max candidate distance',np.max(np.abs(grad)/B))
 assert (B>0).all() and (l>0).all() and (h<1).all()
