"""Independent tiny exact KRR adjoint reference: synthetic math fixture, not training data."""
import numpy as np
from scipy.linalg import solve
rng=np.random.default_rng(20261227)
x=rng.normal(size=(11,8)); q=rng.normal(size=(7,8));e=rng.normal(size=11)
g=rng.normal(size=7);rho=np.where(np.arange(11)[:,None]%2==np.arange(11)[None,:]%2,1,.5);rhoq=np.where(np.arange(7)[:,None]%2==np.arange(11)[None,:]%2,1,.5)
D=(x[:,None,:]-x[None,:,:])**2;Q=(q[:,None,:]-x[None,:,:])**2
def f(z,needgrad=True):
 t=z[0];a=z[1:]-z[1:].mean();w=np.exp(-2*(t+a));d=D@w;dq=Q@w
 k=rho*np.exp(-d/2);kq=rhoq*np.exp(-dq/2);A=k+.001*np.eye(len(x));alpha=solve(A,e,assume_a='pos')
 val=float(g@kq@alpha)
 if not needgrad:return val
 v=solve(A,kq.T@g,assume_a='pos')
 train=-v[:,None]*alpha[None,:]*k;query=g[:,None]*alpha[None,:]*kq
 ga=np.sum(train[:,:,None]*D*w,axis=(0,1))+np.sum(query[:,:,None]*Q*w,axis=(0,1))
 return val,np.r_[ga.sum(),ga-ga.mean()]
z=np.r_[.1,rng.uniform(-.2,.2,8)];loss,G=f(z);hs=np.eye(9)*1e-5
FD=np.array([(f(z+h,False)-f(z-h,False))/(2e-5)for h in hs])
assert np.max(abs(G-FD))<1e-8
assert abs(G[1:].sum())<1e-12
assert abs(f(z+np.r_[0,np.ones(8)*.13],False)-loss)<1e-12
print("synthetic adjoint max abs FD",float(np.max(abs(G-FD))),"centered gradient sum",float(G[1:].sum()))
