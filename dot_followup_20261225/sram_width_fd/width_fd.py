"""Fixed prior 282-cell FD experiment, no selection/promotion, aggregate only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,copy,json,hashlib,subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_supported_pool'))
from evaluate import setup
from pool import setup_nn,nn_ratio,AREAS,DEV_KEYS,A0
from variance_diagnostics import calc,summary,fit_model,R19_REPORTED,ROLES,POL,M,I,METRICS
from sram_locked_reconstruction import support_probability
from mbcfet_kit.compact import BOUNDS,process_ok,sram_area,sram_metrics,NSH

def run():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    groups,G0,W0,R0,_=setup(); N=len(W0); assert N==282
    x=np.column_stack([G0[k] for k in DEV_KEYS])
    _,p=setup_nn()
    width_groups={};wbank=[];geom_bank=[];areas=[];idx=0
    for delta in (0,1,2):
        w=W0+np.array([-delta,-delta,delta,-delta,delta])
        assert np.allclose(1-sram_area(w[:,2],w[:,1],w[:,0])/A0,R0,rtol=0,atol=1e-12)
        assert np.all(w[:,0]==w[:,1]) and np.all(w[:,1]==w[:,3]) and np.all(w[:,2]==w[:,4])
        legal=((w>=BOUNDS['W'][0])&(w<=BOUNDS['W'][1])).all(1)
        legal&=process_ok(G0)
        assert legal.all(), 'unexpected illegal arm, HOLD'
        nn=(np.column_stack([nn_ratio(x,w[:,0],'n',p),nn_ratio(x,w[:,2],'p',p)])<=1+1e-12).all(1)
        width_groups[delta]={'pos':np.arange(idx,idx+len(w)), 'nn':nn}
        wbank.append(w);geom_bank.append(x);areas.append(R0);idx+=len(w)
    W=np.concatenate(wbank);X=np.concatenate(geom_bank);R=np.concatenate(areas);G={k:X[:,i] for i,k in enumerate(DEV_KEYS)}
    ds=[dict(G,W=W[:,i]) for i in range(5)]
    model=fit_model('kit_area');base=[model(d,p) for d,p in zip(ds,POL)]
    nom=sram_metrics(*base);mu={m:nom[m] for m in METRICS};iread=nom['iread']
    assert np.isfinite(np.column_stack([mu['rm'],mu['wm'],iread])).all()
    support=support_probability(G,W);geo=calc(model,ds,base,range(4));print('GEOMETRY_DONE',flush=True)
    f=json.loads((HERE.parent/'sram_avt_contract/full_coefficients.json').read_text())['coefficient']
    u=json.loads((HERE.parent/'sram_avt_uncertainty/aggregate.json').read_text())['polarity']
    modes={'kit_area':model.kit_area.copy(),'r19_reported':R19_REPORTED.copy(),
           'full_geometry_residual':{p:f[p]['AVT_residual_V_um'] for p in 'np'},
           'upper_marginal_nested_bc_p95_scenario':{p:u[p]['bootstrap']['nested_bc_residual']['p05_p50_p95_mV_um'][2]/1000. for p in 'np'}}
    prior=json.loads((HERE.parent/'sram_supported_pool/aggregate.json').read_text())['results']
    bygroup={'all':np.arange(N),**{k:v['newidx'] for k,v in groups.items()}}
    results={};masks={};pairs={}
    for mode,A in modes.items():
        a=copy.copy(model);a.avt_mode=mode;a.avt=A.copy()
        b=[a(d,p) for d,p in zip(ds,POL)];assert all(np.array_equal(base[i][k],b[i][k]) for i in range(5) for k in base[i])
        zvt=calc(a,ds,b,[4]);grad={m:np.concatenate((geo[m],zvt[m]),axis=2) for m in METRICS}
        sd={m:np.linalg.norm(grad[m].reshape(len(W),25),axis=1) for m in METRICS}
        m6={m:mu[m]-6*sd[m] for m in METRICS};bal=np.minimum(m6['rm'],m6['wm'])
        strict=(m6['rm']>=M)&(m6['wm']>=M)&(iread>=I)
        raw=(m6['rm']>=0)&(m6['wm']>=0)&(iread>=30e-6)
        masks[mode]=strict
        for name,ids in bygroup.items():
            if name=='all':continue
            p=prior[mode]['arms'][name]
            assert int(strict[ids].sum())==p['strict']
            for metric,v in [('rm6_mV',m6['rm'][ids]*1000),('wm6_mV',m6['wm'][ids]*1000),('nominal_iread_uA',iread[ids]*1e6)]:
                assert abs(float(np.mean(v))-p[metric]['mean'])<1e-8,(mode,name,metric)
            if name!='original':
                assert int(raw[ids].sum())==prior[mode]['pairs'][name]['raw_arm']
        rows={}
        for d in (1,2):
            ox=width_groups[0]['pos']; oy=width_groups[d]['pos']
            gain=(bal[oy]-bal[ox]>=.003)&(m6['rm'][oy]>=m6['rm'][ox]-1e-12)&(iread[oy]>=iread[ox]-1e-12)
            pairs[mode,d]=gain
            by={}
            for name,j in bygroup.items():
                xx=ox[j]; yy=oy[j]; bnn=width_groups[d]['nn'][j]
                by[name]={'matched':len(j),'nominal_both_polarities_q90_supported_control':int(width_groups[0]['nn'][j].sum()),
                           'nominal_both_polarities_q90_supported_arm':int(bnn.sum()),
                           'strict_control':int(strict[xx].sum()),'strict_arm':int(strict[yy].sum()),
                           'strict_new':int((strict[yy]&~strict[xx]).sum()),'strict_lost':int((~strict[yy]&strict[xx]).sum()),
                           'strict_arm_supported':int((strict[yy]&bnn).sum()),
                           'raw_control':int(raw[xx].sum()),'raw_arm':int(raw[yy].sum()),
                           'gain3_balanced_rm6_iread_nonloss':int(gain[j].sum()),
                           'strict_and_gain3':int((strict[yy]&gain[j]).sum()),
                           'rm6_nonloss':int((m6['rm'][yy]>=m6['rm'][xx]-1e-12).sum()),
                           'wm6_nonloss':int((m6['wm'][yy]>=m6['wm'][xx]-1e-12).sum()),
                           'iread_nonloss':int((iread[yy]>=iread[xx]-1e-12).sum()),
                           'balanced_margin_delta_mV':summary(1000*(bal[yy]-bal[xx])),
                           'nominal_iread_delta_uA':summary(1e6*(iread[yy]-iread[xx])),
                           'analytic_geometry_box_exit_control_pct':summary(100*support[xx]),'analytic_geometry_box_exit_arm_pct':summary(100*support[yy]),
                           'analytic_box_exit_delta_pp':summary(100*(support[yy]-support[xx])),
                           'metrics':{m:{'nominal_delta_mV':summary(1000*(mu[m][yy]-mu[m][xx])),
                                              'sd_delta_mV':summary(1000*(sd[m][yy]-sd[m][xx])),
                                              'm6_delta_mV':summary(1000*(m6[m][yy]-m6[m][xx])),
                                              'm6_after_mV':summary(1000*m6[m][yy])} for m in METRICS}}
                for m in METRICS:
                    vv=grad[m]**2
                    by[name]['metrics'][m]['p_role_zvt_variance_delta_mV2']=summary(1e6*(vv[yy][:,[2,4],4].sum(1)-vv[xx][:,[2,4],4].sum(1)))
                    by[name]['metrics'][m]['n_role_zvt_variance_delta_mV2']=summary(1e6*(vv[yy][:,[0,1,3],4].sum(1)-vv[xx][:,[0,1,3],4].sum(1)))
                    by[name]['metrics'][m]['geometry_variance_delta_mV2']=summary(1e6*(vv[yy][:,:,:4].sum((1,2))-vv[xx][:,:,:4].sum((1,2))))
            rows[str(d)]=by
            z=by['all']; print(mode,d,'strict',z['strict_control'],z['strict_arm'],'raw',z['raw_control'],z['raw_arm'],'bal',z['balanced_margin_delta_mV']['mean'],'wm mean/sd/m6',*[z['metrics']['wm'][k]['mean'] for k in ('nominal_delta_mV','sd_delta_mV','m6_delta_mV')],'support pp',z['analytic_box_exit_delta_pp']['mean'],flush=True)
        results[mode]=rows
    allm=np.logical_and.reduce(list(masks.values()));joint={}
    for d in (1,2):
        xx=width_groups[0]['pos']; yy=width_groups[d]['pos']; g=np.logical_and.reduce([pairs[m,d] for m in modes])
        joint[str(d)]={k:{'matched':len(j),'strict_all_four_control':int(allm[xx[j]].sum()),'strict_all_four_arm':int(allm[yy[j]].sum()),
                          'strict_new_all_four':int((allm[yy[j]]&~allm[xx[j]]).sum()),'paired_gain_all_four':int(g[j].sum()),
                          'strict_and_paired_gain_all_four':int((allm[yy[j]]&g[j]).sum())} for k,j in bygroup.items()}
    out={'scope':'fixed equal-area width shifts, full learned model local FD; no nonlinear Monte Carlo, actual safety, official score or selected candidates',
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
         'prior_base_replay':'strict count, prior combined raw counts, and nominal/current/FD margin means reproduced <1e-8',
         'baseline_cells':N,'total_legal_alternatives':2*N,'total_cells_per_mode':len(W),'scenario_evaluations_per_mode':len(W)*50,'joint':joint,'results':results}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
