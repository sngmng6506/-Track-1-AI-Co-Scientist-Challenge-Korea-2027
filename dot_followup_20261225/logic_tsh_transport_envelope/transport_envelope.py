"""Fixed nominal virtual transport requirement, independent equal-Ioff threshold compensation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'logic_tsh_exact'))
from tsh_exact import O,H,c,KEYS,CLASSES,lock_ns,sha,solve,legal,harmonic,I
ARMS={'K+5pct':(1.05,1.),'K+10pct':(1.10,1.),'Rs-10pct':(1.,.9),'Rs-20pct':(1.,.8),'K+5pct_Rs-10pct':(1.05,.9)}
def stats(z):
    z=np.asarray(z,float);assert np.isfinite(z).all() and z.size
    return {'min':float(z.min()),'mean':float(z.mean()),'max':float(z.max())}
def rel(a,b):return float(np.max(abs(a/b-1)))
def compensate(cp,kfactor,rfactor):
    old64=c.ids(cp,0.,c.VDD,iters=64);old24=c.ids(cp,0.,c.VDD)
    assert (old64>0).all() and np.isfinite(old64).all()
    new=dict(cp,K=cp['K']*kfactor,Rs=cp['Rs']*rfactor)
    g=-old64*new['Rs'];d=c.VDD-2*old64*new['Rs'];assert (d>0).all()
    def f(v):return c.id_int(dict(new,Vt0=v),g,d)-old64
    lo=np.full_like(old64,1e-9);hi=np.full_like(lo,2.)
    assert (f(lo)>0).all() and (f(hi)<0).all()
    for _ in range(64):
        mid=(lo+hi)*.5;pos=f(mid)>0;lo=np.where(pos,mid,lo);hi=np.where(pos,hi,mid)
    vt=(lo+hi)*.5;assert np.isfinite(vt).all() and (vt>1e-9).all() and (vt<2.).all()
    new['Vt0']=vt
    assert all(new[k] is cp[k] for k in cp if k not in ('Vt0','K','Rs'))
    r64,r24=rel(c.ids(new,0.,c.VDD,iters=64),old64),rel(c.ids(new,0.,c.VDD),old24)
    rint=rel(c.id_int(new,g,d),old64)
    assert max(r64,rint)<1e-11 and r24<2e-7
    return new,[r64,r24,rint]
def currents(cp):
    a=c.ids(cp,c.VDD/2,c.VDD);b=c.ids(cp,c.VDD,c.VDD/2);i=.5*(a+b)
    assert all(np.isfinite(x).all() and (x>0).all() for x in (a,b,i))
    return np.column_stack([a,b,i])
def main():
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(HERE/p)==h
    with np.load(HERE.parent/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False) as f:
        X=np.array(f['x']);V=np.array(f['Vth0']);assert list(f['keys'])==KEYS and len(X)==len(V)==16
    Z=X.copy();Z[:,KEYS.index('Tsh')]-=.5
    old=json.loads((HERE.parent/'logic_tsh_exact'/'public_compact.json').read_text())
    models={'offset_RBF':O.fit_model('kit_area'),'B_RBF':H.fit_model('kit_area')}
    ns={name:lock_ns(m) for name,m in models.items()}
    a={name:solve(v,X,V,Z) for name,v in ns.items()}
    assert all(v['root_status_counts']==old['root_status'][k] for k,v in a.items())
    joint=a['offset_RBF']['valid']&a['B_RBF']['valid'];assert joint.sum()==old['both_model_roots_and_delay_valid']==12
    S=ns['offset_RBF']['support'](X)[joint];SZ=ns['offset_RBF']['support'](Z)[joint]
    assert all(np.sum((S<=sl)&(SZ<=sl))==old['classes'][cl]['new_class_support_joint_valid_count'] for cl,(sl,_) in CLASSES.items())
    result={};vproxy={};effratio_orig={};err=np.zeros(4)
    for name,m in models.items():
        r=a[name];base=r['base'][joint];thin=r['changed'][joint];D=r['d1'][joint]
        for cl,(sl,dl) in CLASSES.items():
            good=(S<=sl)&(SZ<=sl)
            assert abs(D[good].min()-old['classes'][cl]['models'][name]['13node_new_delay_proxy_ps']['min'])<1e-10
            assert abs(np.mean(100*(thin[good,I['Ieff_comb']]/base[good,I['Ieff_comb']]-1))-old['classes'][cl]['models'][name]['relative_change_pct']['Ieff_comb']['mean'])<1e-10
        cp={p:m(ns[name]['shape_dict'](Z[joint],r['root'][joint],w,expand=False),p) for p,w in [('n','Wn'),('p','Wp')]}
        nom=c.logic_metrics(cp['n'],cp['p']);assert np.array_equal(nom['cl'],thin[:,I['CL']]) and np.array_equal(nom['leak'],thin[:,I['leak']])
        cur={p:currents(z) for p,z in cp.items()};orig_h=base[:,[I['low_comb'],I['high_comb'],I['Ieff_comb']]]
        th_h=harmonic(cur['n'],cur['p']);assert np.array_equal(th_h,thin[:,[I['low_comb'],I['high_comb'],I['Ieff_comb']]])
        result[name]={};vproxy[name]={};effratio_orig[name]={}
        for arm,(kf,rf) in ARMS.items():
            zz={}
            for p in 'np':
                zz[p],e=compensate(cp[p],kf,rf);err[:3]=np.maximum(err[:3],e)
            nn=c.logic_metrics(zz['n'],zz['p']);assert np.array_equal(nn['cl'],nom['cl'])
            e=rel(nn['leak'],nom['leak']);assert e<2e-7;err[3]=max(err[3],e)
            cc={p:currents(z) for p,z in zz.items()};hh=harmonic(cc['n'],cc['p']);ratio=th_h[:,2]/hh[:,2]
            assert np.allclose(nn['tpd']/nom['tpd'],ratio,rtol=2e-15,atol=1e-15)
            vproxy[name][arm]=D*ratio;effratio_orig[name][arm]=hh[:,2]/orig_h[:,2]
            result[name][arm]={}
            for cl,(sl,dl) in CLASSES.items():
                mask=(S<=sl)&(SZ<=sl)
                result[name][arm][cl]={'count':int(mask.sum()),
                    'mean_harmonic_gain_pct_vs_thinned_by_bias':[float(np.mean(100*(hh[mask,i]/th_h[mask,i]-1))) for i in range(3)],
                    'mean_harmonic_gain_pct_vs_original_by_bias':[float(np.mean(100*(hh[mask,i]/orig_h[mask,i]-1))) for i in range(3)],
                    'nominal_delay_change_pct_vs_original':stats(100*(nn['tpd'][mask]/base[mask,I['delay']]-1)),
                    'virtual_same_spread_p99_proxy':stats(vproxy[name][arm][mask]),
                    'hypothetical_delay_only_pass':int((vproxy[name][arm][mask]<=dl).sum())}
        print(name,'all five arms parity PASS',flush=True)
    both={};oldworst=np.maximum(a['offset_RBF']['d1'][joint],a['B_RBF']['d1'][joint]);origworst=np.maximum(a['offset_RBF']['d0'][joint],a['B_RBF']['d0'][joint])
    prev_eff=np.minimum(a['offset_RBF']['changed'][joint,I['Ieff_comb']]/a['offset_RBF']['base'][joint,I['Ieff_comb']],
                        a['B_RBF']['changed'][joint,I['Ieff_comb']]/a['B_RBF']['base'][joint,I['Ieff_comb']])
    for cl,(sl,dl) in CLASSES.items():
        mask=(S<=sl)&(SZ<=sl)
        assert abs(oldworst[mask].min()-old['classes'][cl]['worst_model_new_delay_proxy_ps']['min'])<1e-10
        out={'count':int(mask.sum()),'thinned_worst_model_proxy_ps':stats(oldworst[mask]),
            'required_harmonic_gain_pct_vs_thinned_for_guard':stats(100*(oldworst[mask]/dl-1)),
            'required_harmonic_gain_pct_vs_thinned_to_restore_original_drive':stats(100*(1/prev_eff[mask]-1)),
            'arms':{}}
        for arm in ARMS:
            vp=np.maximum(vproxy['offset_RBF'][arm],vproxy['B_RBF'][arm]);e2=np.minimum(effratio_orig['offset_RBF'][arm],effratio_orig['B_RBF'][arm])
            out['arms'][arm]={'both_original_drive_restored_count':int((mask&(e2>=1)).sum()),
               'both_harmonic_gain_over_original_pct':stats(100*(e2[mask]-1)),
               'worst_model_virtual_proxy_same_spread_ps':stats(vp[mask]),
               'virtual_delay_gain_vs_thinned_pct':stats(100*(1-vp[mask]/oldworst[mask])),
               'virtual_delay_gain_vs_original_pct':stats(100*(1-vp[mask]/origworst[mask])),
               'hypothetical_both_speed_pass':int((mask&(vp<=dl)).sum())}
        both[cl]=out
    priorlog=json.loads((HERE.parent/'logic_isoleak_direction'/'public_compact.json').read_text())
    dd=priorlog['results']['logN']['derivative'];step=.2/(c.BOUNDS['logN'][1]-c.BOUNDS['logN'][0])
    lN={name:{k:float(100*np.expm1(step*dd[k][j])) for k in ('low_comb','high_comb','Ieff_comb','CL','delay')} for j,name in [(0,'offset_RBF'),(1,'B_RBF')]}
    out={'scope':'Fixed thinned candidate CP transport changes at exact individual nominal Ioff; no legal geometry or actual variation/risk; unchanged-spread numerical diagnostic.',
        'count_legal_joint_thinning':int(joint.sum()),'bias_order':['low_comb','high_comb','Ieff_comb'],
        'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(Path(__file__)),'exact_thinning_replay_status':'PASS',
        'max_relative_Ioff_invariance':dict(zip(('individual64','kit24','internal_equilibrium','complementary_kit24'),map(float,err))),
        'logN_plus_0p2_prior_derivative_projection_pct_not_evaluated':lN,'model_results':result,'both_models':both}
    payload=json.dumps(out,separators=(',',':'),allow_nan=False)+'\n';assert len(payload.encode())<20000,len(payload.encode())
    (HERE/'public_compact.json').write_text(payload);print('COMPACT',len(payload.encode()),flush=True)
if __name__=='__main__':main()
