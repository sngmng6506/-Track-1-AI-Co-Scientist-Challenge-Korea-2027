"""Synthetic deterministic Gaussian moment comparison. No device inputs or evaluations."""
import math
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_hermitenorm, eval_hermitenorm

# One known active standard normal coordinate; this is NOT a high-dimensional circuit model.
scale=np.linalg.norm([.2,.3,-.1,.15,-.05,.1,.04,-.02,.06,-.08])
def affine(z):
    return .7+scale*z
def smooth(z):
    return 2/np.sqrt(.9)*np.sinh(np.arcsinh(3*np.sqrt(.9)*(.7+scale*z)/2)/3)
def rational(z):
    return 1/(1+2*scale**2*z**2)
def cubic_coeff():
    c=np.zeros(5); c[0]=smooth(0.)
    A=1+.9*c[0]**2
    for k in range(1,5):
        cubic=np.convolve(np.convolve(c,c),c)[k]
        c[k]=((scale if k==1 else 0)-.3*cubic)/A
    return c
def gh(n):
    z,w=roots_hermitenorm(n)
    return z,w/np.sqrt(2*np.pi)
def moments(values,w):
    m=float(np.dot(values,w));s=float(np.sqrt(max(0,np.dot((values-m)**2,w))))
    return m,s,m-6*s
def ref(f):
    phi=lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi)
    m=quad(lambda z:f(z)*phi(z),-12,12,epsabs=2e-13,epsrel=2e-13)[0]
    s=np.sqrt(quad(lambda z:(f(z)-m)**2*phi(z),-12,12,epsabs=2e-13,epsrel=2e-13)[0])
    return m,s,m-6*s
def run():
    z,w=gh(32)
    for name,f,c in [('affine',affine,[.7,scale,0,0,0]),('smooth',smooth,cubic_coeff()),('rational',rational,[1,0,-2*scale**2,0,4*scale**4])]:
        truth=np.array(ref(f))
        for n in (256,512):
            zz,ww=gh(n)
            np.testing.assert_allclose(moments(f(zz),ww),truth,atol=1e-11,rtol=0)
        a=[]
        for p in range(1,5):
            a.append(abs(moments(np.polynomial.polynomial.polyval(z,c[:p+1]),w)[2]-truth[2]))
        zz,ww=gh(17)
        y=f(zz); B=np.stack([eval_hermitenorm(k,zz)/math.sqrt(math.factorial(k)) for k in range(5)],axis=1)
        beta=B.T@(ww*y); m=beta[0];s=np.linalg.norm(beta[1:])
        pce=abs(m-6*s-truth[2])
        ds=[]
        for n in (17,33):
            zz,ww=gh(n);ds.append(abs(moments(f(zz),ww)[2]-truth[2]))
        print(name,"Taylor",a,"PCE4 GH17",pce,"direct GH17/GH33",ds)
        if name!='affine':
            assert ds[1]<pce<a[3]
    print("reference agreement and synthetic comparison PASS")
if __name__=='__main__': run()
