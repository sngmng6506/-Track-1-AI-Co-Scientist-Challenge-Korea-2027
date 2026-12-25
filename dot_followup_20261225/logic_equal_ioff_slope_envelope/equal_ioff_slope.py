"""Conditional equal-nominal-Ioff virtual slope intervention; not a design."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'logic_supported_search'))
from search import O,H,c,KEYS,CLASSES,CAPS,lock_ns,sha
ARMS=(.9,.8,0.)
def stats(z):
    z=np.asarray(z,float);assert np.isfinite(z).all() and z.size
    return {k:float(a) for k,a in zip(('min','mean','median','max'),(z.min(),z.mean(),np.median(z),z.max()))}
def rel(a,b):return float(np.max(abs(a/b-1)))
def virtual(cp,scale):
    old64=c.ids(cp,0.,c.VDD,iters=64)
    old24=c.ids(cp,0.,c.VDD)
    assert np.isfinite(old64).all() and (old64>0).all()
    g=-old64*cp['Rs'];d=c.VDD-2*old64*cp['Rs'];assert (d>0).all()
    ph=cp['n']*c.PHIT
    u=(g-(cp['Vt0']-cp['dibl']*d))/ph
    vgt=ph*np.logaddexp(0.,u);assert np.isfinite(vgt).all() and (vgt>0).all()
    n=1+scale*(cp['n']-1);assert (n>=1).all()
    q=vgt/(n*c.PHIT);assert (q>0).all()
    logexp=q+np.log(-np.expm1(-q))
    vnew=g+cp['dibl']*d-n*c.PHIT*logexp
    assert np.isfinite(vnew).all() and (vnew>1e-9).all() and (vnew<2.).all()
    new=dict(cp,Vt0=vnew,n=n)
    p64=c.ids(new,0.,c.VDD,iters=64);p24=c.ids(new,0.,c.VDD)
    assert rel(c.id_int(cp,g,d),old64)<1e-11 and rel(c.id_int(new,g,d),old64)<1e-11
    e64,e24=rel(p64,old64),rel(p24,old24)
    assert e64<1e-11 and e24<2e-7
    assert all(new[k] is cp[k] for k in cp if k not in ('Vt0','n'))
    return new,{'relative_Ioff_error_64':e64,'relative_Ioff_error_24':e24}
def currents(cp):
    f=c.ids(cp,c.VDD/2,c.VDD);h=c.ids(cp,c.VDD,c.VDD/2);eff=(f+h)/2
    assert all(np.isfinite(z).all() and (z>0).all() for z in (f,h,eff))
    return {'low_gate_full_drain':f,'high_gate_half_drain':h,'Ieff':eff}
def main():
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(HERE/p)==h
    with np.load(HERE.parent/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False) as f:
        X=np.array(f['x']);V=np.array(f['Vth0']);assert list(f['keys'])==KEYS and len(X)==len(V)==16
    prior=json.loads((HERE.parent/'logic_supported_search'/'aggregate.json').read_text())
    assert prior['shortlist_union']==16 and all(v['stress_both_seed_pass']==v['raw_both_seed_pass']==v['sensitivity_both_seed_pass']==16 for v in prior['verification'].values())
    priorD=json.loads((HERE.parent/'logic_delay_decomposition'/'public_compact.json').read_text())
    results={};hyp={};baseD={};support=None;error_max={k:0. for k in ('relative_Ioff_error_64','relative_Ioff_error_24','relative_logic_leak_24')}
    for name,m in [('offset_RBF',O.fit_model('kit_area')),('B_RBF',H.fit_model('kit_area'))]:
        ns=lock_ns(m);S=ns['support'](X);D=ns['delay'](X,V);baseD[name]=D
        if support is None:support=S
        else:assert np.array_equal(support,S)
        cp={p:m(ns['shape_dict'](X,V,w,expand=False),p) for p,w in [('n','Wn'),('p','Wp')]}
        ci={p:currents(cp[p]) for p in 'np'}
        nom=c.logic_metrics(cp['n'],cp['p'])
        R=1/ci['n']['Ieff']+1/ci['p']['Ieff']
        assert np.allclose(nom['tpd'],.25*c.VDD*nom['cl']*R,rtol=2e-15,atol=1e-25)
        outputs={};hyp[name]={}
        for s in ARMS:
            vv={}
            for p in 'np':
                vv[p],er=virtual(cp[p],s)
                for k,v in er.items():error_max[k]=max(error_max[k],v)
            vc={p:currents(vv[p]) for p in 'np'}
            vn=c.logic_metrics(vv['n'],vv['p'])
            assert np.array_equal(vn['cl'],nom['cl'])
            e=rel(vn['leak'],nom['leak']);assert e<2e-7;error_max['relative_logic_leak_24']=max(error_max['relative_logic_leak_24'],e)
            RR=1/vc['n']['Ieff']+1/vc['p']['Ieff'];ratio=RR/R
            assert np.allclose(ratio,vn['tpd']/nom['tpd'],rtol=2e-15,atol=1e-15)
            hyp[name][str(s)]=D*ratio
            report={}
            for cl,(su,dl) in CLASSES.items():
                mask=S<=su;old=priorD['models'][name]['classes'][cl];assert mask.sum()==old['count']
                assert abs(np.min(D[mask])-old['actual_delay_proxy_ps']['min'])<1e-10
                report[cl]={'count':int(mask.sum()),
                  'mean_virtual_current_gain_ratio_by_polarity':{p:{k:float((vc[p][k]/ci[p][k])[mask].mean()) for k in ci[p]} for p in 'np'},
                  'nominal_delay_gain_pct':stats((100*(1-ratio))[mask]),
                  'virtual_proxy_delay_ps_assume_same_spread':stats(hyp[name][str(s)][mask]),
                  'original_required_reduction_pct':stats(100*(1-dl/D[mask])),
                  'nominal_gain_fraction_of_required':stats((1-ratio[mask])/(1-dl/D[mask])),
                  'virtual_delay_only_pass':int((hyp[name][str(s)][mask]<=dl).sum())}
            outputs[str(s)]=report
        results[name]=outputs
        print(name,'all arms nominal Ioff parity PASS',flush=True)
    both={};worst=np.maximum(baseD['offset_RBF'],baseD['B_RBF'])
    for s in ARMS:
        arr=np.maximum(hyp['offset_RBF'][str(s)],hyp['B_RBF'][str(s)])
        out={}
        for cl,(su,dl) in CLASSES.items():
            mask=support<=su;assert (worst[mask]>dl).all()
            assert abs(worst[mask].min()-prior['classes'][cl]['best_stress_stable_worst_model_delay_ps'])<1e-10
            req=1-dl/worst[mask];gain=1-arr[mask]/worst[mask]
            out[cl]={'count':int(mask.sum()),'worst_model_original_proxy_ps':stats(worst[mask]),
               'worst_model_virtual_proxy_same_spread_ps':stats(arr[mask]),
               'virtual_worst_model_delay_reduction_pct':stats(100*gain),
               'required_original_delay_reduction_pct':stats(100*req),
               'fraction_of_required_reduction':stats(gain/req),
               'hypothetical_delay_only_pass_both_models':int((arr[mask]<=dl).sum())}
        both[str(s)]=out
    out={'scope':'Fixed 16 nominal same-Ioff virtual CP slope only; no legal design, variation/risk transfer, actual score or adoption. Same-spread proxy multiplication only.',
      'count':16,'lock_sha256':sha(HERE/'LOCK.md'),'code_sha256':sha(Path(__file__)),'old_caps_not_changed_A':dict(CAPS),
      'maximum_relative_off_invariance_error':error_max,'n_minus_one_multipliers':ARMS,
      'model_results':results,'both_models':both}
    payload=json.dumps(out,separators=(',',':'),allow_nan=False)+'\n'
    assert len(payload.encode())<20000,len(payload.encode())
    (HERE/'public_compact.json').write_text(payload)
    print('PUBLIC_COMPACT_BYTES',len(payload.encode()),flush=True)
if __name__=='__main__':main()
