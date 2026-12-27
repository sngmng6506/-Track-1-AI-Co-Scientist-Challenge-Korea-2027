"""Synthetic numerical-analysis test; NO circuit records, variation draws or official scorer.
Run: OPENBLAS_NUM_THREADS=1 python soft_hard_route.py > soft_hard_route_results.json
Frozen test: regions of mathematical input space, not a competition surrogate or an actual latency test.
"""
import json, time
import numpy as np
from math import factorial
start=time.perf_counter()
rng=np.random.default_rng(60401)
C=np.array([1.,2.,3.]) # incremental coefficient units (not measured milliseconds)
DELTA=.018; FP=.30
def data(n,families):
    XX=[]; DD=[]; FF=[]; GG=[]; YY=[]
    for i in range(n):
        f=families[i%len(families)]
        a=rng.uniform(.4,1.2)*rng.choice([-1.,1.])
        b=rng.uniform(.4,1.7)*rng.choice([-1.,1.])
        d=rng.uniform(-.45,.45); phase=rng.uniform(-1.2,1.2)
        if f=="exp":
            p=np.array([a*b**k/factorial(k) for k in range(5)]); fun=lambda z:a*np.exp(b*z)
        elif f=="sin":
            p=np.array([a*b**k*np.sin(phase+k*np.pi/2)/factorial(k) for k in range(5)]);fun=lambda z:a*np.sin(phase+b*z)
        elif f=="rat":
            b=b*.5;p=np.array([a*b**k for k in range(5)]);fun=lambda z:a/(1.-b*z)
        elif f=="poly":
            q=rng.uniform(-.8,.8,6);p=q[:5].copy();fun=lambda z:np.polynomial.polynomial.polyval(z,q)
        else:
            v=[np.tanh(phase)]
            for k in range(4):v.append(b*((k==0)-sum(v[h]*v[k-h] for h in range(k+1)))/(k+1))
            p=a*np.array(v);fun=lambda z:a*np.tanh(phase+b*z)
        c0=p[0];p[0]=d
        for z in rng.uniform(-.95,.95,4):
            y=fun(z)-c0+d
            comp=p*(z**np.arange(5)); pred=np.cumsum(comp)[2:]
            e=np.abs(pred-y);fs=((pred<=0)&(y>0)).astype(float)
            x=[z,abs(z),p[0],p[1],p[2],comp[1],comp[2],abs(comp[2]),sum(comp[:3]),abs(sum(comp[:3]))]
            XX.append(x);DD.append(e);FF.append(fs);GG.append(i);YY.append(float(y))
    return tuple(map(np.array,(XX,DD,FF,GG,YY)))
fams=["exp","sin","rat","poly"]
train=data(2600,fams); test=data(1000,fams); ood=data(1000,["tanh"])
mu=train[0].mean(0);sd=train[0].std(0);L=train[1]+FP*train[2]+DELTA*C
def X(d):return (d[0]-mu)/sd
def soft(t): 
    ex=np.exp(t-t.max(1,keepdims=True));return ex/ex.sum(1,keepdims=True)
def fit(nhidden,seed):
    rs=np.random.default_rng(seed);x=X(train);d=x.shape[1]
    if nhidden: params=[rs.normal(0,.2,(d,nhidden)),np.zeros(nhidden),rs.normal(0,.04,(nhidden,3)),np.zeros(3)]
    else: params=[np.zeros((d,3)),np.zeros(3)]
    m=[np.zeros_like(par) for par in params];v=[t.copy() for t in m]
    for t in range(1,1401):
        ix=rs.integers(len(x),size=384); xb=x[ix]; lb=L[ix]
        if nhidden:
            h=np.tanh(xb@params[0]+params[1]);z=h@params[2]+params[3]
        else:z=xb@params[0]+params[1]
        w=soft(z); dz=w*(lb-(lb*w).sum(1,keepdims=True))/len(xb)
        if nhidden:
            dh=(dz@params[2].T)*(1-h*h);gr=[xb.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]
        else:gr=[xb.T@dz,dz.sum(0)]
        for k,g in enumerate(gr):
            g=g+1e-5*params[k];m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
            params[k]-=.012*m[k]/(1-.9**t)/(np.sqrt(v[k]/(1-.999**t))+1e-8)
    def route(dat):
        x=X(dat); z=np.tanh(x@params[0]+params[1])@params[2]+params[3] if nhidden else x@params[0]+params[1]
        return z.argmax(1)
    return route
nn=fit(8,121);linear=fit(0,121)
def fixed_mix(r,c):
    best=None
    for l in range(3):
        for h in range(l,3):
            if C[l]<=c<=C[h]:
                w=(c-C[l])/(C[h]-C[l]) if h!=l else 0
                v=(1-w)*r[:,l]+w*r[:,h]
                if best is None or v.mean()<best[0].mean():best=(v,[l+2,h+2,w])
    return best
def evaluate(dat):
    x,e,fs,g,y=dat;cost=e+FP*fs;ind=np.arange(len(g));N=len(g);D={}
    policy={"t2":np.zeros(N,int),"t3":np.ones(N,int),"t4":np.full(N,2),"rule":np.digitize(np.abs(x[:,6]),[.04,.16]),"linear":linear(dat),"neural":nn(dat)}
    for tag,j in policy.items():
        er=e[ind,j];fp=fs[ind,j];cu=C[j];r=cost[ind,j]; tot=r+DELTA*cu; group_diff=None
        mix,pars=fixed_mix(cost,cu.mean())
        gd=(r-mix).reshape(-1,4).mean(1);br=np.random.default_rng(602).integers(0,len(gd),(1500,len(gd)));ci=np.quantile(gd[br].mean(1),[.025,.975]).tolist()
        D[tag]=dict(mae=float(er.mean()),false_pass_pct=float(fp.mean()*100),false_pass_count=int(fp.sum()),cost_units=float(cu.mean()),combined=float(tot.mean()),selection_pct=(100*np.bincount(j,minlength=3)/N).tolist(),equal_cost_static_oracle_diff=float(gd.mean()),paired_bootstrap_conditional_ci=ci,matched_static_mix=pars)
    D["groups"]=int(len(g)//4); D["rows"]=len(g);D["true_unsafe_count"]=int(sum(y>0));return D
print(json.dumps(dict(metadata=dict(seed=60401,train_groups=2600,group_rows=4,hardware_timing_claim=False,registration="see source constants",unit="dimensionless"),iid=evaluate(test),family_holdout=evaluate(ood),whole_experiment_seconds=time.perf_counter()-start),indent=2))

