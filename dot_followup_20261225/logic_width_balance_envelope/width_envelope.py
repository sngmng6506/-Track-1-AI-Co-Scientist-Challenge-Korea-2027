"""Fixed nominal load/current width-split algebra, no changed design or MC."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'logic_supported_search'))
from search import O,H,c,KEYS,CLASSES,lock_ns
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stat(x):
    x=np.asarray(x,float);assert x.size>0 and np.isfinite(x).all()
    return {'min':float(x.min()),'mean':float(x.mean()),'median':float(np.median(x)),'max':float(x.max())}
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    z=np.load(HERE.parent/'logic_supported_search/private_shortlist.npz',allow_pickle=False);x=z['x'];vt=z['Vth0']
    assert x.shape==(16,len(KEYS)) and tuple(z['keys'])==tuple(KEYS) and vt.shape==(16,)
    bd=np.array([c.BOUNDS['W' if k in ('Wn','Wp') else k]for k in KEYS])
    assert ((x>=bd[:,0])&(x<=bd[:,1])).all() and ((vt>=c.BOUNDS['Vth0'][0])&(vt<=c.BOUNDS['Vth0'][1])).all()
    assert c.process_ok({k:x[:,i]for i,k in enumerate(KEYS)if k not in ('Wn','Wp')}).all()
    old=json.loads((HERE.parent/'logic_supported_search/aggregate.json').read_text())
    wn=x[:,KEYS.index('Wn')];wp=x[:,KEYS.index('Wp')];t=x[:,KEYS.index('Tsh')];tot=wn+wp
    l,u=c.BOUNDS['W'];lo=np.maximum(l,tot-u);hi=np.minimum(u,tot-l)
    assert (lo<=wn).all() and (wn<=hi).all() and (lo<=hi).all()
    rr={};res={};S=None
    for name,fit in [('offset_RBF',O.fit_model),('B_RBF',H.fit_model)]:
        model=fit('kit_area');ns=lock_ns(model);s=ns['support'](x)
        if S is None:S=s
        else:assert np.array_equal(S,s)
        cp=[model(ns['shape_dict'](x,vt,k,False),p)for k,p in [('Wn','n'),('Wp','p')]]
        ie=lambda q:.5*(c.ids(q,c.VDD,c.VDD/2)+c.ids(q,c.VDD/2,c.VDD))
        i,j=map(ie,cp);assert (i>0).all() and (j>0).all()
        actual=c.logic_metrics(*cp);nom=actual['tpd']*1e12
        a=i/(wn+t);b=j/(wp+t)
        zstar=(tot+2*t)*np.sqrt(b)/(np.sqrt(a)+np.sqrt(b))
        opt=np.minimum(np.maximum(zstar-t,lo),hi);popt=tot-opt
        assert ((opt>=l-1e-12)&(opt<=u+1e-12)&(popt>=l-1e-12)&(popt<=u+1e-12)).all()
        der=lambda w: -1/(a*(w+t)**2)+1/(b*(tot-w+t)**2)
        interior=(opt>lo+1e-10)&(opt<hi-1e-10)
        assert np.allclose(der(opt)[interior],0,atol=1e-10,rtol=0)
        # degenerate feasible set has no free direction
        assert (der(opt)[(opt<=lo+1e-10)&(hi>lo+1e-10)]>=-1e-10).all()
        assert (der(opt)[(opt>=hi-1e-10)&(hi>lo+1e-10)]<=1e-10).all()
        F=lambda w:1/(a*(w+t))+1/(b*(tot-w+t))
        base=F(wn);gain=F(opt)/base
        assert (gain>0).all() and (gain<=1+1e-12).all()
        assert np.allclose(nom,actual['cl']*c.VDD*.25*base*1e12,rtol=1e-13,atol=0)
        d=ns['delay'](x,vt);virtual=d*gain
        rr[name]=(d,virtual)
        res[name]={'all16':{'nominal_delay_ps':stat(nom),'ideal_nominal_delay_ps':stat(nom*gain),'ideal_gain_pct':stat(100*(1-gain)),'original_drive_ratio_n_over_p':stat(i/j),'optimal_width_at_boundary_count':int((~interior).sum())},'classes':{}}
        for k,(cap,guard) in CLASSES.items():
            h=s<=cap;need=100*(1-guard/d[h]);g=100*(1-gain[h])
            res[name]['classes'][k]={'eligible_original_support':int(h.sum()),'original_guard_pass':int((d[h]<=guard).sum()),'ideal_hypothetical_guard_pass':int((virtual[h]<=guard).sum()),'original_proxy_ps':stat(d[h]),'idealized_same_spread_proxy_ps':stat(virtual[h]),'required_reduction_pct':stat(need),'ideal_gain_pct':stat(g),'fraction_of_required_gain':stat(g/need)}
    both=np.maximum(rr['offset_RBF'][0],rr['B_RBF'][0]);virt=np.maximum(rr['offset_RBF'][1],rr['B_RBF'][1]);joint={}
    for k,(cap,guard) in CLASSES.items():
        h=S<=cap;ref=old['classes'][k]
        assert int(h.sum())==ref['independent_eligible_support'] and abs(both[h].min()-ref['best_stress_stable_worst_model_delay_ps'])<1e-9
        joint[k]={'original_support_memberships':int(h.sum()),'old_best_worst_model_delay_ps':float(both[h].min()),'hypothetical_best_optimistic_separate_model_delay_ps':float(virt[h].min()),
                   'original_guard_pass':int((both[h]<=guard).sum()),'hypothetical_optimistic_joint_guard_pass':int((virt[h]<=guard).sum()),'paired_optimistic_relative_gain_pct':stat(100*(1-virt[h]/both[h])),'required_reduction_pct':stat(100*(1-guard/both[h])),
                   'fraction_of_required_gain':stat((1-virt[h]/both[h])/(1-guard/both[h]))}
    o={'scope':'Frozen load and linear perimeter-current algebra under nominal model, hypothetical constant FD spread; not changed geometry, actual MC, risk, physical bound, score or design choice','source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'baseline16':16,'models':res,'joint':joint}
    (HERE/'aggregate.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');print(json.dumps(o,indent=2))
if __name__=='__main__':main()
