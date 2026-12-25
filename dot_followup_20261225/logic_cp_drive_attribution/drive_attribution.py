"""Nominal fixed-model current CP mixtures; no actual design, risk or scoring claim."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,math,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'logic_supported_search'))
from search import O,H,c,KEYS,CLASSES,CAPS,lock_ns,sha
GROUPS=(('Vt0',),('dibl','n'),('K','Rs'))
NAMES=('Vt0','slope_DIBL','K_Rs')
BIAS={'low_gate_full_drain':(c.VDD/2,c.VDD),'high_gate_half_drain':(c.VDD,c.VDD/2),'off':(0.,c.VDD)}
EMPTY=frozenset();FULL=frozenset(range(3))
def mean(x):
    x=np.asarray(x,float);assert np.isfinite(x).all() and x.size
    return float(x.mean())
def stats(x):
    x=np.asarray(x,float);assert np.isfinite(x).all() and x.size
    return {'min':float(x.min()),'mean':float(x.mean()),'max':float(x.max())}
def cur(cp,v):
    a=c.ids(cp,*v);b=c.id_int(cp,*v)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and (a>0).all() and (b>0).all()
    # The 24-bisection current lies in [0,Iint] by construction.
    assert (a<=b*(1+1e-14)).all()
    return a,b
def subsets():
    return [frozenset(i for i,t in enumerate(flags) if t) for flags in itertools.product((False,True),repeat=3)]
def shapley(f):
    v={s:np.log(z) for s,z in f.items()}
    phi=np.zeros((len(f[FULL]),3))
    for perm in itertools.permutations(range(3)):
        S=EMPTY
        for i in perm:
            T=S|{i};phi[:,i]+=(v[T]-v[S])/6;S=T
    # Two-player grouping electrostatics (0,1) versus K/Rs (2).
    E=frozenset((0,1));D=frozenset((2,))
    grouped=np.column_stack([.5*(v[E]-v[EMPTY]+v[FULL]-v[D]),.5*(v[D]-v[EMPTY]+v[FULL]-v[E])])
    total=v[FULL]-v[EMPTY]
    assert np.max(abs(phi.sum(1)-total))<1e-13 and np.max(abs(grouped.sum(1)-total))<1e-13
    return phi,grouped,total
def compute(m,ns,X,V,rx,rv):
    arrays={};fulls={};refs={};contrib={}
    for p,w in [('n','Wn'),('p','Wp')]:
        a=m(ns['shape_dict'](X,V,w,expand=False),p);b=m(ns['shape_dict'](rx,rv,w,expand=False),p)
        arrays[p]={};fulls[p]=a;refs[p]=b;contrib[p]={}
        for bias,point in BIAS.items():
            f={};g={}
            for S in subsets():
                cp=dict(a)
                for i,ks in enumerate(GROUPS):
                    if i not in S:
                        for k in ks:cp[k]=np.broadcast_to(b[k],a[k].shape)
                f[S],g[S]=cur(cp,point)
            aa,aaa=cur(a,point);bb,bbb=cur(b,point)
            assert np.array_equal(f[FULL],aa) and np.array_equal(g[FULL],aaa)
            assert np.array_equal(f[EMPTY],np.broadcast_to(bb,aa.shape)) and np.array_equal(g[EMPTY],np.broadcast_to(bbb,aa.shape))
            phi,grp,tot=shapley(f);p0,pgrp,tt=shapley(g)
            intrinsic=np.log(g[FULL]/g[EMPTY]);atten=np.log((f[FULL]/g[FULL])/(f[EMPTY]/g[EMPTY]))
            assert np.max(abs(tot-intrinsic-atten))<1e-13
            arrays[p][bias]=f;contrib[p][bias]={'phi':phi,'group':grp,'total':tot,'intrinsic':intrinsic,'atten':atten,
                                              'intrinsic_phi':p0,'intrinsic_group':pgrp}
    return arrays,contrib,fulls,refs
def leak(arr,S):
    return .5*(arr['n']['off'][S]+arr['p']['off'][S])
def report_class(arr,cont,mask,prior):
    phi={};rstats={}
    for p in 'np':
        phi[p]={}
        for bias in BIAS:
            f=arr[p][bias];v=cont[p][bias]
            phi[p][bias]={'candidate_to_reference_current_ratio':stats((f[FULL]/f[EMPTY])[mask]),
                'mean_100ln_current_ratio':100*mean(v['total'][mask]),
                'mean_100ln_shapley':{k:100*mean(v['phi'][mask,i]) for i,k in enumerate(NAMES)},
                'mean_100ln_grouped_shapley':{k:100*mean(v['group'][mask,i]) for i,k in enumerate(('electrostatics','drive'))},
                'mean_100ln_intrinsic_current_ratio':100*mean(v['intrinsic'][mask]),
                'mean_100ln_series_attenuation_ratio':100*mean(v['atten'][mask])}
        for bias,key in [('low_gate_full_drain','half_gate_high_drain'),('high_gate_half_drain','high_gate_half_drain')]:
            diff=abs(phi[p][bias]['candidate_to_reference_current_ratio']['mean']-prior['nominal_bias_current_ratio']['bias_'+p][key])
            assert diff<1e-10
    base=leak(arr,FULL);ref=leak(arr,EMPTY)
    meanlr=mean((base/ref)[mask]);assert abs(meanlr-prior['nominal_leak_ratio']['mean'])<1e-10
    mixes={'restore_Vt0':FULL-{0},'restore_slope_DIBL':FULL-{1},'restore_K_Rs':FULL-{2},'restore_electrostatics':FULL-{0,1},'restore_all_current_groups':EMPTY}
    for name,S in mixes.items():
        virtual=leak(arr,S);both=np.ones(len(base),bool)
        pc={}
        for p in 'np':
            f=arr[p]['low_gate_full_drain'];both &= f[S]>=f[EMPTY]
            pc[p]={bias:mean((f0[S]/f0[FULL])[mask]) for bias,f0 in arr[p].items()}
        rstats[name]={'mean_I_variant_over_candidate_by_polarity_bias':pc,
                    'mean_INV_nominal_off_ratio_to_candidate':mean((virtual/base)[mask]),
                    'mean_INV_nominal_off_ratio_to_reference':mean((virtual/ref)[mask]),
                    'both_low_gate_currents_at_least_reference':int((both&mask).sum()),
                    'both_low_gate_currents_at_least_reference_and_nominal_leak_le_raw_cap':int((both&mask&(virtual<=CAPS['raw'])).sum()),
                    'both_low_gate_currents_at_least_reference_and_nominal_leak_le_stress_cap':int((both&mask&(virtual<=CAPS['stress'])).sum()),
                    'nominal_leak_over_raw_cap':int(((virtual>CAPS['raw'])&mask).sum()),
                    'nominal_leak_over_stress_cap':int(((virtual>CAPS['stress'])&mask).sum())}
    out={'count':int(mask.sum()),'nominal_INV_off_candidate_to_reference_mean':meanlr,'bias_attribution':phi,'restoration_diagnostic_only':rstats,
         'nominal_base_leak_over_raw_cap':int(((base>CAPS['raw'])&mask).sum()),'nominal_base_leak_over_stress_cap':int(((base>CAPS['stress'])&mask).sum())}
    return out
def main():
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(HERE/p)==h
    with np.load(HERE.parent/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False) as f:
        X=np.array(f['x']);V=np.array(f['Vth0']);assert list(f['keys'])==KEYS and len(X)==len(V)==16
    prior=json.loads((HERE.parent/'logic_supported_search'/'aggregate.json').read_text())
    assert prior['shortlist_union']==16 and all(v['stress_both_seed_pass']==v['raw_both_seed_pass']==v['sensitivity_both_seed_pass']==16 for v in prior['verification'].values())
    old=json.loads((HERE.parent/'logic_delay_decomposition'/'public_compact.json').read_text())
    ref={**c.SPEC['reference_device'],**{k:c.SPEC['reference_logic'][k] for k in ('Wn','Wp','Vth0')}}
    rx=np.array([[ref[k] for k in KEYS]]);rv=np.array([ref['Vth0']])
    results={}
    for name,m in [('offset_RBF',O.fit_model('kit_area')),('B_RBF',H.fit_model('kit_area'))]:
        ns=lock_ns(m);S=ns['support'](X)
        arr,con,_,_=compute(m,ns,X,V,rx,rv)
        out={}
        for cl,(support,_) in CLASSES.items():
            mask=S<=support;assert mask.sum()==old['models'][name]['classes'][cl]['count']
            out[cl]=report_class(arr,con,mask,old['models'][name]['classes'][cl])
        results[name]=out
        print(name,'bias ratios and nominal leakage parity PASS',flush=True)
    report={'scope':'Two fixed nominal models, all frozen16 and original reference; exact CP mixture algebra only, no physical realizability or causal identification, no changed cap/geometry/risk or score.',
            'count':16,'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(Path(__file__)),'prior_bias_leak_ratio_parity':'PASS <=1e-10','models':results}
    (HERE/'public_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for names in results.values():
        for z in names.values():
            for pp in z['bias_attribution'].values():
                for bias in pp.values():bias['candidate_to_reference_current_ratio']=bias['candidate_to_reference_current_ratio']['mean']
    # All nominal restoration counts and means remain, no raw arrays or exact CPs.
    payload=json.dumps(report,separators=(',',':'),allow_nan=False)+'\n'
    assert len(payload.encode())<20000,len(payload.encode())
    (HERE/'public_compact.json').write_text(payload)
    print('PUBLIC_COMPACT_BYTES',len(payload.encode()),flush=True)
if __name__=='__main__':main()
