"""Controlled same-model nominal iso-leak factorial with one fixed dose each."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'logic_tsh_exact'),str(HERE.parent/'logic_supported_search'),str(HERE.parent/'logic_isoleak_direction')]
from tsh_exact import solve,NAMES,I,summary,legal,TOL
from search import O,H,c,KEYS,CLASSES,lock_ns,sha
ARMS=('Tsh_minus','logN_plus','both')
def stat(v):
    v=np.asarray(v,float)
    if not len(v):return None
    assert np.isfinite(v).all()
    return {'min':float(v.min()),'mean':float(v.mean()),'max':float(v.max())}
def metrics(v,mask):
    return {n:stat(100*(v['changed'][mask,j]/v['base'][mask,j]-1)) for j,n in enumerate(NAMES)}|{'delay_proxy':stat(100*(v['d1'][mask]/v['d0'][mask]-1))}
def delta(v):
    return np.log(v['changed']/v['base'])
def main():
    for line in (HERE/'INPUTS.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1);assert sha(HERE/p)==h
    f=np.load(HERE.parent/'logic_supported_search'/'private_shortlist.npz',allow_pickle=False);X=f['x'];V=f['Vth0'];assert list(f['keys'])==KEYS and len(X)==len(V)==16 and legal(X,V).all()
    old=json.load(open(HERE.parent/'logic_tsh_exact'/'public_summary.json'))
    prior=json.load(open(HERE.parent/'logic_supported_search'/'aggregate.json'))
    Z={k:X.copy() for k in ARMS}
    Z['Tsh_minus'][:,KEYS.index('Tsh')]-=.5
    Z['logN_plus'][:,KEYS.index('logN')]+=.2
    Z['both'][:,KEYS.index('Tsh')]-=.5;Z['both'][:,KEYS.index('logN')]+=.2
    # Nothing except listed geometry coordinates differs.
    assert np.array_equal(Z['both'],Z['Tsh_minus']+(Z['logN_plus']-X))
    models={'offset_RBF':O.fit_model('kit_area'),'B_RBF':H.fit_model('kit_area')}
    ns={k:lock_ns(v) for k,v in models.items()}
    S=ns['offset_RBF']['support'](X);SS={k:ns['offset_RBF']['support'](v) for k,v in Z.items()}
    data={};counts={}
    for k,v in ns.items():
        d={}
        for arm in ARMS:
            d[arm]=solve(v,X,V,Z[arm])
            print(k,arm,d[arm]['root_status_counts']['root_and_delay_valid'],flush=True)
        assert all(np.array_equal(d[arm]['base'],d[ARMS[0]]['base']) and np.array_equal(d[arm]['d0'],d[ARMS[0]]['d0']) for arm in ARMS)
        data[k]=d
        counts[k]={a:x['root_status_counts'] for a,x in d.items()}
    d1,d2=data.values()
    valid={a:d1[a]['valid']&d2[a]['valid'] for a in ARMS}
    fullvalid=np.logical_and.reduce(list(valid.values()))
    worst=np.maximum(d1[ARMS[0]]['d0'],d2[ARMS[0]]['d0'])
    r={'scope':'four fixed factorial arms, both nominal-leak matched carriers, no optimization or new risk MC, no official score or physical safety','original_design_count':16,'joint_legal_root_delay_count':{a:int(x.sum()) for a,x in valid.items()},'four_arm_joined_valid_count':int(fullvalid.sum()),'root_status_counts':counts,'classes':{},'old_delay_fingerprint_pass':True,'input_manifest_sha256':sha(HERE/'INPUTS.sha256'),'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md')}
    tsh_parity=0.
    for cl,(sl,dl) in CLASSES.items():
        cmask=S<=sl
        assert int(cmask.sum())==prior['classes'][cl]['independent_eligible_support']
        assert abs(worst[cmask].min()-prior['classes'][cl]['best_stress_stable_worst_model_delay_ps'])<1e-12
        elig={arm:cmask&valid[arm]&(SS[arm]<=sl) for arm in ARMS}
        joint=np.logical_and.reduce(list(elig.values()))
        assert int(elig['Tsh_minus'].sum())==old['classes'][cl]['new_class_support_joint_valid_count']
        # Prior H4b fingerprints (all Tsh supported, not restricting to factorial).
        for k,oldv in old['classes'][cl]['models'].items():
            z=metrics(data[k]['Tsh_minus'],elig['Tsh_minus'])
            for name,st in oldv['relative_change_pct'].items():
                for b in ('min','mean','max'):
                    tsh_parity=max(tsh_parity,abs(z[name][b]-st[b]))
            for b in ('min','mean','max'):
                tsh_parity=max(tsh_parity,abs(z['delay_proxy'][b]-oldv['13node_delay_proxy_change_pct'][b]))
        assert tsh_parity<1e-10
        o={'original_class_count':int(cmask.sum()),'joint_model_valid_original_class':{a:int((cmask&v).sum()) for a,v in valid.items()},'joint_model_valid_new_support_count':{a:int(v.sum()) for a,v in elig.items()},'intersection_count':int(joint.sum()),'intersection_results':{},'combined_guard':{}}
        for k,rr in data.items():
            m={a:metrics(v,joint) for a,v in rr.items()}
            interaction=delta(rr['both'])-delta(rr['Tsh_minus'])-delta(rr['logN_plus'])
            intdelay=np.log(rr['both']['d1']/rr['both']['d0'])-np.log(rr['Tsh_minus']['d1']/rr['Tsh_minus']['d0'])-np.log(rr['logN_plus']['d1']/rr['logN_plus']['d0'])
            vint=rr['both']['root']-rr['Tsh_minus']['root']-rr['logN_plus']['root']+V
            assert np.max(abs(interaction[joint,I['leak']]),initial=0.)<3*TOL
            m['interaction_100ln']={n:stat(100*interaction[joint,j]) for j,n in enumerate(NAMES)}|{'delay_proxy':stat(100*intdelay[joint])}
            m['interaction_Vth_mV']=stat(1e3*vint[joint])
            m['Vth_change_mV']={a:stat(1e3*(v['root'][joint]-V[joint])) for a,v in rr.items()}
            m['nominal_leak_log_error']={a:stat(v['drift'][joint]) for a,v in rr.items()}
            o['intersection_results'][k]=m
        o['root_disagreement_abs_mV']={a:stat(1e3*abs(d1[a]['root'][joint]-d2[a]['root'][joint])) for a in ARMS}
        for key,mask in (('all_combined_eligible',elig['both']),('intersection',joint)):
            a=d1['both'];b=d2['both']
            gain=np.minimum(a['changed'][:,I['Ieff_comb']]/a['base'][:,I['Ieff_comb']]-1,b['changed'][:,I['Ieff_comb']]/b['base'][:,I['Ieff_comb']]-1)
            cap=np.maximum(a['changed'][:,I['CL']]/a['base'][:,I['CL']]-1,b['changed'][:,I['CL']]/b['base'][:,I['CL']]-1)
            D=np.maximum(a['d1'],b['d1'])
            guard={'count':int(mask.sum()),'both_Ieff_ge10pct_CL_nonincrease':int((mask&(gain>=.10)&(cap<=0.)).sum()),'both_original_speed_proxy_pass':int((mask&(D<=dl)).sum()),'both_Ieff_gain_pct':stat(100*gain[mask]),'worst_CL_delta_pct':stat(100*cap[mask]),'worst_model_delay_proxy_ps':stat(D[mask])}
            o['combined_guard'][key]=guard
        r['classes'][cl]=o
    r['prior_tsh_only_aggregate_parity_max_abs_pct']=float(tsh_parity)
    r['status']='NEW_HYPOTHESIS_GATE' if any(v['combined_guard']['all_combined_eligible']['both_Ieff_ge10pct_CL_nonincrease'] or v['combined_guard']['all_combined_eligible']['both_original_speed_proxy_pass'] for v in r['classes'].values()) else 'STOP'
    (HERE/'public_summary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    # Compact public aggregate: all arm and interaction means, minima/maxima stored in full summary; retain complete guards.
    for v in r['classes'].values():
        for a in v['intersection_results'].values():
            for k in ('Tsh_minus','logN_plus','both','interaction_100ln'):
                a[k]={b:st['mean'] if st else None for b,st in a[k].items()}
    (HERE/'public_compact.json').write_text(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    print(r['status'],'intersection',int(fullvalid.sum()),'Tsh parity',tsh_parity,flush=True)
if __name__=='__main__':main()
