"""Prelocked Task5 common doping perturbations, direct write node analysis, model-only local FD."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,copy,json,hashlib,subprocess
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_supported_pool'))
from evaluate import setup
from pool import setup_nn,nn_ratio,valid_geometry,AREAS,DEV_KEYS,A0
from variance_diagnostics import summary,fit_model,R19_REPORTED,ROLES,POL,M,I,METRICS
from sram_locked_reconstruction import support_probability,AXES,SIGMA,STEP
from mbcfet_kit.compact import BOUNDS,process_ok,sram_area,sram_metrics,NSH,ids,VDD
MET=('rm','wm','vm','vw')
def calc(model,ds,base,axis_subset):
    n=len(ds[0]['W']);G={m:np.empty((n,len(ROLES),len(axis_subset))) for m in MET}
    for r,role in enumerate(ROLES):
        for j,k in enumerate(axis_subset):
            axis=AXES[k];s=SIGMA[k];vals=[]
            for sign in (-1,1):
                pert=base.copy();pert[r]=model(ds[r],POL[r],{axis:sign*STEP*s})
                vals.append(sram_metrics(*pert))
            for m in MET:G[m][:,r,j]=(vals[1][m]-vals[0][m])/(2*STEP)
    assert all(np.isfinite(g).all() for g in G.values())
    assert np.max(np.abs(G['wm']-(G['vm']-G['vw'])))<1e-12
    return G
def run():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    groups,G0,W0,R0,_=setup(); N=len(W0); assert N==282
    x=np.column_stack([G0[k] for k in DEV_KEYS]);_,p=setup_nn()
    arms={};wbank=[];geom_bank=[];areas=[];idx=0;legality={}
    bygroup={'all':np.arange(N),**{k:v['newidx'] for k,v in groups.items()}}
    for delta in (0.,.2,.4):
        X=x.copy();X[:,DEV_KEYS.index('logN')]+=delta
        bok,pok=valid_geometry(X)
        legal=bok&pok;ind=np.flatnonzero(legal);W=W0[ind];X=X[ind]
        assert not np.any(~pok), 'doping cannot change process contact'
        assert np.allclose(1-sram_area(W[:,2],W[:,1],W[:,0])/A0,R0[ind],rtol=0,atol=1e-12)
        assert np.array_equal(x[ind][:,np.arange(len(DEV_KEYS))!=DEV_KEYS.index('logN')],X[:,np.arange(len(DEV_KEYS))!=DEV_KEYS.index('logN')])
        nn=(np.column_stack([nn_ratio(X,W[:,0],'n',p),nn_ratio(X,W[:,2],'p',p)])<=1+1e-12).all(1)
        arms[delta]={'pos':np.arange(idx,idx+len(W)), 'keep':ind, 'nn':nn}
        legality[str(delta)]={g:{'legal':int(legal[j].sum()),'excluded':int((~legal[j]).sum())} for g,j in bygroup.items()}
        wbank.append(W);geom_bank.append(X);areas.append(R0[ind]);idx+=len(W)
    assert len(arms[0.]['keep'])==N
    W=np.concatenate(wbank);X=np.concatenate(geom_bank);R=np.concatenate(areas);G={k:X[:,i] for i,k in enumerate(DEV_KEYS)}
    print('LEGAL',legality,flush=True)
    ds=[dict(G,W=W[:,i]) for i in range(5)]
    model=fit_model('kit_area');base=[model(d,p) for d,p in zip(ds,POL)]
    nom=sram_metrics(*base);mu={m:nom[m] for m in MET};iread=nom['iread']
    assert np.isfinite(np.column_stack([mu['rm'],mu['wm'],mu['vm'],mu['vw'],iread])).all()
    support=support_probability(G,W);geo=calc(model,ds,base,range(4));print('GEOMETRY_DONE',flush=True)
    f=json.loads((HERE.parent/'sram_avt_contract/full_coefficients.json').read_text())['coefficient']
    u=json.loads((HERE.parent/'sram_avt_uncertainty/aggregate.json').read_text())['polarity']
    modes={'kit_area':model.kit_area.copy(),'r19_reported':R19_REPORTED.copy(),
           'full_geometry_residual':{p:f[p]['AVT_residual_V_um'] for p in 'np'},
           'upper_marginal_nested_bc_p95_scenario':{p:u[p]['bootstrap']['nested_bc_residual']['p05_p50_p95_mV_um'][2]/1000. for p in 'np'}}
    prior=json.loads((HERE.parent/'sram_supported_pool/aggregate.json').read_text())['results']
    results={};masks={};pairs={}
    def get_cp(k,i):return {nm:np.asarray(v)[i] for nm,v in base[k].items()}
    contrasts={}
    for delta in (.2,.4):
        a=arms[delta]; yy=a['pos']; xx=a['keep']; v=mu['vw'][xx]
        rat=lambda i:np.log(ids(get_cp(0,i),VDD,v)/ids(get_cp(2,i),VDD,VDD-v))
        old=rat(xx);new=rat(yy);change=new-old
        assert np.max(np.abs(old))<1e-5, 'nominal root residual too large'
        contrasts[delta]=(change, new, np.log(base[0]['Rs'][yy]/base[0]['Rs'][xx]),np.log(base[2]['Rs'][yy]/base[2]['Rs'][xx]))
    for mode,A in modes.items():
        a=copy.copy(model);a.avt_mode=mode;a.avt=A.copy()
        b=[a(d,p) for d,p in zip(ds,POL)];assert all(np.array_equal(base[i][k],b[i][k]) for i in range(5) for k in base[i])
        zvt=calc(a,ds,b,[4]);grad={m:np.concatenate((geo[m],zvt[m]),axis=2) for m in MET}
        sd={m:np.linalg.norm(grad[m].reshape(len(W),25),axis=1) for m in MET}
        cov=(grad['vm']*grad['vw']).sum((1,2))
        assert np.max(np.abs(sd['wm']**2-(sd['vm']**2+sd['vw']**2-2*cov)))<1e-12
        m6={m:mu[m]-6*sd[m] for m in METRICS};bal=np.minimum(m6['rm'],m6['wm'])
        strict=(m6['rm']>=M)&(m6['wm']>=M)&(iread>=I);raw=(m6['rm']>=0)&(m6['wm']>=0)&(iread>=30e-6)
        masks[mode]=strict
        for name,j in bygroup.items():
            if name=='all':continue
            q=prior[mode]['arms'][name];assert int(strict[j].sum())==q['strict']
            for metric,v in [('rm6_mV',m6['rm'][j]*1000),('wm6_mV',m6['wm'][j]*1000),('nominal_iread_uA',iread[j]*1e6)]:assert abs(float(np.mean(v))-q[metric]['mean'])<1e-8,(mode,name,metric)
            if name!='original':assert int(raw[j].sum())==prior[mode]['pairs'][name]['raw_arm']
        rows={}
        for d in (.2,.4):
            arm=arms[d];ox=arm['keep'];oy=arm['pos'];gain=(bal[oy]-bal[ox]>=.003)&(m6['rm'][oy]>=m6['rm'][ox]-1e-12)&(iread[oy]>=iread[ox]-1e-12)
            pairs[mode,d]=gain;by={}
            for name,j0 in bygroup.items():
                j=np.flatnonzero(np.isin(ox,j0));xx=ox[j];yy=oy[j];bnn=arm['nn'][j]
                if not len(j):continue
                assert np.max(np.abs(support[xx]-support[yy]))<1e-12
                change,new,nrs,prs=contrasts[d]
                by[name]={'matched':len(j),'nn_control':int(arms[0.]['nn'][xx].sum()),'nn_arm':int(bnn.sum()),'strict_control':int(strict[xx].sum()),'strict_arm':int(strict[yy].sum()),
                    'strict_new':int((strict[yy]&~strict[xx]).sum()),'strict_lost':int((~strict[yy]&strict[xx]).sum()),'strict_arm_supported':int((strict[yy]&bnn).sum()),
                    'raw_control':int(raw[xx].sum()),'raw_arm':int(raw[yy].sum()),'gain3_balanced_rm6_iread_nonloss':int(gain[j].sum()),'strict_and_gain3':int((strict[yy]&gain[j]).sum()),
                    'rm6_nonloss':int((m6['rm'][yy]>=m6['rm'][xx]-1e-12).sum()),'wm6_nonloss':int((m6['wm'][yy]>=m6['wm'][xx]-1e-12).sum()),'iread_nonloss':int((iread[yy]>=iread[xx]-1e-12).sum()),
                    'vw_lower':int((mu['vw'][yy]<mu['vw'][xx]-1e-12).sum()),'pg_to_pu_log_current_ratio_gain_at_control_vw':summary(change[j]),'pg_Rs_log_ratio':summary(nrs[j]),'pu_Rs_log_ratio':summary(prs[j]),
                    'balanced_margin_delta_mV':summary(1000*(bal[yy]-bal[xx])),'iread_delta_uA':summary(1e6*(iread[yy]-iread[xx])),'box_exit_control_pct':summary(100*support[xx]),
                    'minus2_cov_vm_vw_delta_mV2':summary(-2e6*(cov[yy]-cov[xx])),
                    'metrics':{m:{'nominal_delta_mV':summary(1000*(mu[m][yy]-mu[m][xx])),
                                  'fd_sd_delta_mV':summary(1000*(sd[m][yy]-sd[m][xx])),
                                  'variance_delta_mV2':summary(1e6*(sd[m][yy]**2-sd[m][xx]**2))} for m in MET}}
                for m in METRICS:by[name]['metrics'][m]['m6_delta_mV']=summary(1000*(m6[m][yy]-m6[m][xx]))
            rows[str(d)]=by;z=by['all']
            print(mode,d,'strict',z['strict_control'],z['strict_arm'],'raw',z['raw_control'],z['raw_arm'],'paired',z['gain3_balanced_rm6_iread_nonloss'],'wm6',z['metrics']['wm']['m6_delta_mV']['mean'],'vw nominal/sd',*[z['metrics']['vw'][k]['mean'] for k in ('nominal_delta_mV','fd_sd_delta_mV')],'iread',z['iread_delta_uA']['mean'],flush=True)
        results[mode]=rows
    allm=np.logical_and.reduce(list(masks.values()));joint={}
    for d in (.2,.4):
        arm=arms[d];xx=arm['keep'];yy=arm['pos'];gain=np.logical_and.reduce([pairs[m,d] for m in modes])
        joint[str(d)]={'matched':len(xx),'strict_all_four_control':int(allm[xx].sum()),'strict_all_four_arm':int(allm[yy].sum()),'strict_new_all_four':int((allm[yy]&~allm[xx]).sum()),'paired_gain_all_four':int(gain.sum()),'strict_and_paired_gain_all_four':int((allm[yy]&gain).sum())}
    out={'scope':'fixed legal common doping shifts, local FD learned model only; no nonlinear MC or promotion','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),'prior_base_replay':'prior count and means <1e-8','cells_per_mode':len(W),'legal':legality,'joint':joint,'results':results}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
