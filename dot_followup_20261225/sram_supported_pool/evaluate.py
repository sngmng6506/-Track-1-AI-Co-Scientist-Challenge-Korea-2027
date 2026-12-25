"""Frozen input-pool model-only SRAM FD. No actual MC, no candidate selection."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys,copy,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sram_area_tsp_combined'),str(HERE.parent/'sram_variance_diagnostics')]
from pool import generate,setup_nn,nn_ratio,valid_geometry,WIDTH_N,AREAS,DEV_KEYS,A0,digest
from combined import pair_stats
from variance_diagnostics import calc,summary,fit_model,R19_REPORTED,ROLES,POL,M,I,METRICS
from sram_locked_reconstruction import support_probability
from mbcfet_kit.compact import BOUNDS,process_ok,sram_area,sram_metrics,NSH
ARMS={'original':(0.,0.,0.),'combined1':(1.,.5,-.75),'combined2':(2.,1.,-1.)}
def setup():
    X=np.load(HERE/'private_pool.npz',allow_pickle=False)['x']; p=json.loads((HERE/'pool_aggregate.json').read_text())
    assert digest(X)==p['pool_sha256_numeric_bytes']
    regen,check=generate();assert np.array_equal(X,regen) and p==check
    X=np.repeat(X,3,axis=0);W=np.tile(np.column_stack([WIDTH_N,WIDTH_N,np.full(3,15.),WIDTH_N,np.full(3,15.)]),(len(X)//3,1));R=np.tile(AREAS,len(X)//3)
    assert np.allclose(1-sram_area(W[:,2],W[:,1],W[:,0])/A0,R,rtol=0,atol=1e-12)
    raw,params=setup_nn();g={};groups={};start=0;geo={}
    for name,(a,b,c) in ARMS.items():
        z=X.copy();z[:,[0,1,3]]+=[a,b,c];bounds,ct=valid_geometry(z);legal=bounds&ct
        ids=np.flatnonzero(legal);v=z[ids];w=W[ids];r=R[ids]
        goodnn=np.column_stack([nn_ratio(v,w[:,0],'n',params),nn_ratio(v,w[:,2],'p',params)])
        nn=(goodnn<=1+1e-12).all(1)
        g={k:v[:,i] for i,k in enumerate(DEV_KEYS)}
        groups[name]={'g':g,'w':w,'r':r,'keep':ids,'newidx':np.arange(start,start+len(ids)),'valid':legal,'support_nn_both':nn}
        geo[name]={'total':len(X),'legal':len(ids),'bounds_excluded':int((~bounds).sum()),'process_excluded':int((~ct).sum()),'legal_both_supported':int(nn.sum()),'legal_nn_ratio_summary':{p:summary(goodnn[:,i]) for i,p in enumerate('np')}}
        start+=len(ids)
    assert len(groups['original']['keep'])==len(X)
    assert groups['original']['support_nn_both'].all()
    G={k:np.concatenate([v['g'][k] for v in groups.values()]) for k in DEV_KEYS}; W=np.concatenate([v['w'] for v in groups.values()]);R=np.concatenate([v['r'] for v in groups.values()])
    return groups,G,W,R,geo
def main():
    groups,G,W,R,geo=setup();N=len(W)
    print('LOCKED_LEGAL',[(k,v['legal'],v['legal_both_supported']) for k,v in geo.items()],flush=True)
    ds=[dict(G,W=W[:,i]) for i in range(5)]
    model=fit_model('kit_area');base=[model(d,p) for d,p in zip(ds,POL)]
    nom=sram_metrics(*base);mu={m:nom[m] for m in METRICS};iread=nom['iread']
    assert np.isfinite(np.column_stack([mu['rm'],mu['wm'],iread])).all()
    support=support_probability(G,W)
    geom=calc(model,ds,base,list(range(4)));print('GEOMETRY_DONE',flush=True)
    f=json.loads((HERE.parent/'sram_avt_contract/full_coefficients.json').read_text())['coefficient']
    u=json.loads((HERE.parent/'sram_avt_uncertainty/aggregate.json').read_text())['polarity']
    avts={'kit_area':model.kit_area.copy(),'r19_reported':R19_REPORTED.copy(),
          'full_geometry_residual':{p:f[p]['AVT_residual_V_um'] for p in 'np'},
          'upper_marginal_nested_bc_p95_scenario':{p:u[p]['bootstrap']['nested_bc_residual']['p05_p50_p95_mV_um'][2]/1000. for p in 'np'}}
    results={};masks={};pairs={}
    nn=np.concatenate([v['support_nn_both'] for v in groups.values()])
    for mode,A in avts.items():
        a=copy.copy(model);a.avt_mode=mode;a.avt=A.copy()
        b=[a(d,p) for d,p in zip(ds,POL)]
        assert all(np.array_equal(base[i][k],b[i][k]) for i in range(5) for k in base[i])
        zvt=calc(a,ds,b,[4]);grads={m:np.concatenate((geom[m],zvt[m]),axis=2) for m in METRICS}
        sd={m:np.linalg.norm(grads[m].reshape(N,25),axis=1) for m in METRICS}
        var={m:np.sum(grads[m]**2,axis=(1,2)) for m in METRICS};vt={m:np.sum(grads[m][:,:,4]**2,axis=1) for m in METRICS};gv={m:np.sum(grads[m][:,:,:4]**2,axis=1) for m in METRICS}
        sigma=np.stack([a.avt[p]/np.sqrt(2*NSH*(W[:,i]+G['Tsh'])*G['Lg']*1e-6) for i,p in enumerate(POL)],axis=1)
        m6={m:mu[m]-6*sd[m] for m in METRICS};bal=np.minimum(m6['rm'],m6['wm']);strict=(m6['rm']>=M)&(m6['wm']>=M)&(iread>=I)
        masks[mode]=strict;out={}
        for name in list(ARMS)[1:]:
            ca,cb='original',name
            if not len(groups[cb]['keep']): continue
            value=pair_stats(groups,ca,cb,mu,sd,var,vt,gv,iread,sigma,support)
            x=groups['original']['newidx'][groups[cb]['keep']]; y=groups[cb]['newidx']
            paired=(bal[y]-bal[x]>=.003)&(m6['rm'][y]>=m6['rm'][x]-1e-12)&(iread[y]>=iread[x]-1e-12)
            pairs[mode,name]=paired
            value['strict_arm_and_both_polarities_nn_supported']=int((strict[y]&nn[y]).sum())
            value['strict_paired_and_both_polarities_nn_supported']=int((strict[y]&paired&nn[y]).sum())
            value['paired_gains_and_both_polarities_nn_supported']=int((paired&nn[y]).sum())
            value['joint_slack_after_min_mV_or_uA_numerically']=summary(np.minimum.reduce([1e3*(m6['rm'][y]-M),1e3*(m6['wm'][y]-M),1e6*(iread[y]-I)]))
            out[name]=value
        armstats={name:{'strict':int(strict[v['newidx']].sum()),'strict_both_nn_supported':int((strict[v['newidx']]&nn[v['newidx']]).sum()),
                        'rm6_mV':summary(m6['rm'][v['newidx']]*1e3),'wm6_mV':summary(m6['wm'][v['newidx']]*1e3),'nominal_iread_uA':summary(iread[v['newidx']]*1e6)} for name,v in groups.items() if len(v['newidx'])}
        results[mode]={'avt_V_um':A,'arms':armstats,'pairs':out}
        print(mode,[(k,v['matched'],v['strict_arm'],v['strict_paired_and_both_polarities_nn_supported'],v['gain3_balanced_rm6_iread_nonloss'],v['raw_arm'],v['balanced_gain_mV']['mean'],v['nominal_iread_delta_uA']['mean']) for k,v in out.items()],flush=True)
    allm=np.logical_and.reduce(list(masks.values()));joint={}
    for name,v in groups.items():
        y=v['newidx'];b=nn[y];x=allm[y];out={'strict_all_four':int(x.sum()),'strict_all_four_both_nn_supported':int((x&b).sum()),'strict_all_four_by_area':{str(float(z)):int((x&np.isclose(R[y],z)).sum()) for z in AREAS}}
        if name!='original' and len(y):
            allpair=np.logical_and.reduce([pairs[mode,name] for mode in avts]);out.update({'paired_all_four':int(allpair.sum()),'strict_and_paired_all_four':int((x&allpair).sum()),'strict_paired_nn_all_four':int((x&allpair&b).sum())})
        joint[name]=out
    report={'scope':'input-only frozen TRAIN support pool, OffsetCircuitModel model-only local FD; no actual MC or promotion; simultaneous marginal upper p95 scenario not joint CI','pool':json.loads((HERE/'pool_aggregate.json').read_text()),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cells_per_mode':N,'scenario_evaluations_per_mode':N*50,'geometry_summary':geo,'results':results,'all_four_joint':joint}
    (HERE/'aggregate.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print('ALL_FOUR',json.dumps(joint),flush=True)
if __name__=='__main__':main()
