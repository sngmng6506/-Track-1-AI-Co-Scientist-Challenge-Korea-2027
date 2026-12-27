"""Generic guarded Padé endpoint evaluator from a truncated power series.

Only denominator degree 1 or 2 is supported. The interval guard is exact
for a real quadratic on [0,1]; it does NOT certify Gaussian moments or
accuracy outside this segment. A rejected approximation returns the equal-
information Taylor value. No device model, data, or candidate geometry.
"""
import math
import numpy as np

def need(condition, message):
    if not condition:
        raise ValueError(message)

def rational(c,m,n):
    c=np.asarray(c,dtype=float)
    need(m>=0 and n in (1,2) and c.shape==(m+n+1,) and np.isfinite(c).all(), "valid finite series and denominator degree")
    t=float(np.sum(c));K=m+n;meta={'status':'valid','cond':None,'scaled_min_singular':None,'normalized_solve_error':None,'normalized_series_error':None,'den_min':None,'den_margin':None}
    def reject(s):
        meta['status']=s;return t,meta
    # c includes exactly m+n+1 coefficients; no unseen higher term.
    A=np.array([[c[k-j]if k-j>=0 else 0. for j in range(1,n+1)]for k in range(m+1,K+1)],float);b=-c[m+1:K+1]
    scale=max(float(np.max(abs(A))),float(np.max(abs(b))),np.finfo(float).tiny);as_=A/scale;bs=b/scale
    sv=np.linalg.svd(as_,compute_uv=False)
    meta['scaled_min_singular']=float(sv[-1])
    if sv[-1]<=0:return reject('singular_or_nonfinite')
    cond=float(sv[0]/sv[-1]);meta['cond']=cond if math.isfinite(cond)else None
    if sv[-1]<1e-12 or not math.isfinite(cond)or cond>1e12:return reject('conditioning')
    try:u=np.linalg.solve(as_,bs)
    except np.linalg.LinAlgError:return reject('singular_or_nonfinite')
    if not np.isfinite(u).all():return reject('singular_or_nonfinite')
    err=float(abs(as_@u-bs).max());meta['normalized_solve_error']=err
    if err>1e-10:return reject('coefficient_mismatch')
    q=np.r_[1.,u];cq=np.convolve(c,q)[:K+1];p=cq[:m+1]
    if not np.isfinite(cq).all():return reject('nonfinite_coefficients')
    err=float(abs(cq[m+1:]).max()/scale);meta['normalized_series_error']=err
    if err>1e-10:return reject('coefficient_mismatch')
    # Q(0)=1, Q(1)=sum(q). For quadratic convex Q, interior vertex is the only additional minimum candidate.
    end=float(np.sum(q));v=[1.,end]
    if n==2 and q[2]>0:
        x=-q[1]/(2*q[2])
        if 0<x<1:v.append(float(1+x*(q[1]+x*q[2])))
    mi=min(v);marg=mi/np.sum(abs(q));meta['den_min']=mi if math.isfinite(mi)else None;meta['den_margin']=float(marg)if math.isfinite(marg)else None
    if not math.isfinite(mi)or not math.isfinite(marg)or mi<=0:return reject('pole_in_segment_or_nonfinite')
    if marg<1e-6:return reject('near_pole_guard')
    pred=float(np.sum(p)/end)
    if not math.isfinite(pred)or abs(pred-c[0])>100:return reject('numeric_endpoint_guard')
    return pred,meta
def series(p,q,K):
    c=np.zeros(K+1)
    for k in range(K+1):c[k]=(p[k]if k<len(p)else 0.)-sum(q[j]*c[k-j]for j in range(1,min(k,len(q)-1)+1))
    return c
def synthetic():
    for m,n,p,q in [(1,1,[1.,2.],[1.,-.25]),(2,1,[1.,-.2,.5],[1.,-.2]),(1,2,[1.,.2],[1.,.2,.1]),(2,2,[1.,.3,.7],[1.,.2,.1])]:
        c=series(p,q,m+n);y,r=rational(c,m,n);need(r['status']=='valid'and abs(y-sum(p)/sum(q))<1e-12,'exact rational Taylor fixture')
    for u,why in ((-2.,'pole_in_segment_or_nonfinite'),(-.9999999,'near_pole_guard')):
        c=series([1.,.1],[1.,u],2);y,r=rational(c,1,1);need(r['status']==why and y==np.sum(c),'exact segment pole/fallback fixture')
    c=np.array([1.,0.,1.]);y,r=rational(c,1,1);need(r['status']=='singular_or_nonfinite'and y==np.sum(c),'singular fallback fixture')

if __name__=="__main__":
    synthetic()
    print("7 synthetic rational recovery and rejection fixtures passed")
