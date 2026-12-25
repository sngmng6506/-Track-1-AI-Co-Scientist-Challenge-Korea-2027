"""Known reference model-conditional p99 diagnostic, not hidden score or safety."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,time,types
import numpy as np
from scipy.special import ndtr
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical'
sys.path[:0]=[str(P),str(HERE.parent/'latent_kernel'),str(HERE.parent/'task1_vt_offset')]
import smooth_leakage_circuit_model as sm
import hybrid_circuit_model as hm
import offset_circuit_model as om
def calculate(n,p,cap,c,sig):
    ni=c.ids(n,0,c.VDD);y=2*cap-ni;w=c.VDD-2*y*p['Rs'];u=-y*p['Rs']
    result=np.zeros_like(y);result[y<=0]=1;active=(y>0)&(w>0)
    if active.any():
        zz=y[active];uu=u[active];ww=w[active];base={k:p[k][active]for k in ('Vt0','dibl','n','K')}
        def fn(shift):return c.id_int({**base,'Vt0':base['Vt0']+shift},uu,ww)-zz
        lo=np.full(len(zz),-.2);hi=np.full(len(zz),.2);flo=fn(lo);fhi=fn(hi);upper=np.ones(len(zz))
        low=flo<=0;upper[low]=ndtr(-.2/sig)
        both=(flo>0)&(fhi<=0)
        for _ in range(24):
            mid=(lo+hi)/2;positive=fn(mid)>0;lo=np.where(both&positive,mid,lo);hi=np.where(both&~positive,mid,hi)
        upper[both]=ndtr(hi[both]/sig);result[active]=upper
    assert np.isfinite(result).all() and ((result>=0)&(result<=1)).all()
    return result
def main():
    models={'B':sm.fit_model('kit_area'),'B_RBF':hm.fit_model('kit_area'),'offset':om.fit_model('kit_area')}
    src=P/'conditional_logic.py';assert hashlib.sha256(src.read_bytes()).hexdigest()=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286'
    old=sys.modules.get('circuit_model');shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:models['B'];sys.modules['circuit_model']=shim
    ns={'__file__':str(src),'__name__':'reference_diagnostic'}
    try:exec(compile(src.read_bytes(),str(src),'exec'),ns)
    finally:
        if old is None:sys.modules.pop('circuit_model',None)
        else:sys.modules['circuit_model']=old
    c=ns['c'];S=c.SPEC;ref={**S['reference_device'],**{k:S['reference_logic'][k]for k in ('Wn','Wp','Vth0')}}
    keys=ns['keys'];x=np.array([[ref[k]for k in keys]],float);v=np.array([ref['Vth0']]);sig=ns['sig'][4]
    seeds=list(range(271230,271238));Z=[ns['norm_sob'](12,i)for i in seeds]
    res={}
    for name,model in models.items():
        start=time.monotonic();ns['model']=model
        caches=[];qpair=[];ds=ns['delay'](x,v)
        for j,z in enumerate(Z):
            shifts={k:z[:,i][None,:]for i,k in enumerate(['dLg','dTsh','dW','dTis'])}
            n=model(ns['shape_dict'](x,v,'Wn'),'n',{**shifts,'dVt':z[:,4][None,:]});p=model(ns['shape_dict'](x,v,'Wp'),'p',shifts)
            for cp in (n,p):
                assert all(np.isfinite(cp[k]).all()and (cp[k]>0).all()for k in c.CP_KEYS)
            cache=calculate(n,p,3e-9,c,sig).ravel();qpair.append([float(cache[:1024].mean()),float(cache.mean())])
            if j==0:
                ns['leakcap']=3e-9;ref0=float(ns['risk'](x,v,z)[0]);assert abs(ref0-cache.mean())<1e-12
            caches.append((n,p))
        N={k:np.concatenate([a[k].ravel()for a,b in caches])for k in caches[0][0]}
        PP={k:np.concatenate([b[k].ravel()for a,b in caches])for k in caches[0][1]}
        def risk(cap):return float(calculate(N,PP,cap,c,sig).mean())
        lo,hi=0.,30e-9;assert risk(lo)>.01 and risk(hi)<.01
        for _ in range(24):
            mid=(lo+hi)/2
            if risk(mid)>.01:lo=mid
            else:hi=mid
        raw=np.array(qpair)
        res[name]={'raw_exceedance_q1024_mean':float(raw[:,0].mean()),'raw_exceedance_q4096_mean':float(raw[:,1].mean()),'raw_exceedance_q4096_range':[float(raw[:,1].min()),float(raw[:,1].max())],'p99_nA_pooled_q4096':(lo+hi)*.5e9,'q99_bracket_width_nA':(hi-lo)*1e9,'support_box_exit':float(ns['support'](x)[0]),'13node_p99_delay_proxy_ps':float(ds[0]),'seconds':time.monotonic()-start}
    out={'scope':'reference fixed model-conditional integrated p99, not hidden empirical scoring quantile','seeds':seeds,'results':res,'official_known_hidden_empirical_reference_p99_nA':3.}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
