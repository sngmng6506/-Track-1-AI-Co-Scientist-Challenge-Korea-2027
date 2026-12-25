"""Two fixed combined area/spacer perturbations, model-only Task5 local FD."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,copy,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_variance_diagnostics'))
from variance_diagnostics import calc,summary,fit_model,R19_REPORTED,make_cells,ROLES,POL,M,I,METRICS
from sram_locked_reconstruction import support_probability
from mbcfet_kit.compact import SPEC,BOUNDS,process_ok,sram_area,sram_metrics,NSH

# Only prelocked two primary parameter combinations and paired controls.
ARMS={'original':(0.,0.,0.),'area1':(1.,.5,0.),'tsp1':(0.,0.,-.75),'combined1':(1.,.5,-.75),
      'area2':(2.,1.,0.),'tsp2':(0.,0.,-1.),'combined2':(2.,1.,-1.)}
def setup():
    g,w,r=make_cells();u=np.arange(len(w))%5==0;g={k:v[u] for k,v in g.items()};w=w[u];r=r[u];assert len(w)==96
    groups={};start=0
    for name,(dl,dt,ds) in ARMS.items():
        z={k:v.copy() for k,v in g.items()};z['Lg']+=dl;z['Tsh']+=dt;z['Tsp']+=ds
        bybound={k:(v>=BOUNDS[k][0])&(v<=BOUNDS[k][1]) for k,v in z.items()}
        ib=np.logical_and.reduce(list(bybound.values()));ct=process_ok(z);valid=ib&ct;orig=np.flatnonzero(valid)
        assert len(orig)>0
        groups[name]={'g':{k:v[orig] for k,v in z.items()},'w':w[orig],'r':r[orig],'keep':orig,
                      'newidx':np.arange(start,start+len(orig)), 'valid':valid,'contact_ok':ct,'bounds_ok':ib,
                      'bad_by_bound':{k:int((~v).sum()) for k,v in bybound.items() if not v.all()}}
        start+=len(orig)
    assert len(groups['original']['keep'])==96
    G={k:np.concatenate([v['g'][k] for v in groups.values()]) for k in g};W=np.concatenate([v['w'] for v in groups.values()]);R=np.concatenate([v['r'] for v in groups.values()])
    ref=SPEC['reference_sram'];a0=sram_area(ref['W_PU'],ref['W_PD'],ref['W_PG']);A=sram_area(W[:,2],W[:,1],W[:,0]);assert np.allclose(1-A/a0,R,rtol=0,atol=1e-12)
    return groups,G,W,R

def pair_stats(gr,ca,cb,mu,sd,var,vt,geo,iread,sigma,support):
    A,B=gr[ca],gr[cb]
    idx,ia,ib=np.intersect1d(A['keep'],B['keep'],return_indices=True)
    assert len(idx)>0
    x=A['newidx'][ia];y=B['newidx'][ib]
    assert np.array_equal(A['w'][ia],B['w'][ib]) and np.array_equal(A['r'][ia],B['r'][ib])
    # compare B relative to A on exact matched original geometry indices.
    m6={m:mu[m]-6*sd[m] for m in METRICS};bal=np.minimum(m6['rm'],m6['wm'])
    good=(m6['rm']>=M)&(m6['wm']>=M)&(iread>=I)
    raw=(m6['rm']>=0)&(m6['wm']>=0)&(iread>=30e-6)
    bg=bal[y]-bal[x];wg=m6['wm'][y]-m6['wm'][x];rg=m6['rm'][y]-m6['rm'][x];iok=iread[y]>=iread[x]-1e-12;rok=rg>=-1e-12
    strong=(bg>=.003)&iok&rok
    out={'matched':len(idx),'control_legal':len(A['keep']),'arm_legal':len(B['keep']),
         'strict_control':int(good[x].sum()),'strict_arm':int(good[y].sum()),'raw_control':int(raw[x].sum()),'raw_arm':int(raw[y].sum()),
         'strict_old_paired_wm6':int((good[y]&(wg>=.003)).sum()),
         'strict_balanced_rm6_iread_paired':int((good[y]&strong).sum()),
         'gain3_balanced':int((bg>=.003).sum()),'gain3_balanced_rm6_iread_nonloss':int(strong.sum()),
         'rm6_non_degraded':int(rok.sum()),'nominal_rm_non_degraded':int((mu['rm'][y]>=mu['rm'][x]-1e-12).sum()),'iread_non_degraded':int(iok.sum()),
         'balanced_gain_mV':summary(1e3*bg),'nominal_iread_delta_uA':summary(1e6*(iread[y]-iread[x])),
         'nominal_iread_before_uA':summary(1e6*iread[x]),'nominal_iread_after_uA':summary(1e6*iread[y]),
         'support_exit_delta':summary(support[y]-support[x]),
         'pelgrom_sigma_reduction_pct':{r:summary(100*(1-sigma[y,i]/sigma[x,i])) for i,r in enumerate(ROLES)},
         'metric':{}}
    for m in METRICS:
        out['metric'][m]={'nominal_control_mV':summary(1e3*mu[m][x]),'nominal_arm_mV':summary(1e3*mu[m][y]),
                          'nominal_delta_mV':summary(1e3*(mu[m][y]-mu[m][x])),
                          'fd_sd_delta_mV':summary(1e3*(sd[m][y]-sd[m][x])),
                          'fd_sd_before_mV':summary(1e3*sd[m][x]),'fd_sd_after_mV':summary(1e3*sd[m][y]),
                          'sixsigma_delta_mV':summary(1e3*(m6[m][y]-m6[m][x])),
                          'sixsigma_before_mV':summary(1e3*m6[m][x]),'sixsigma_after_mV':summary(1e3*m6[m][y]),
                          'variance_delta_mV2':summary(1e6*(var[m][y]-var[m][x])),
                          'geometry_variance_delta_mV2':summary(1e6*(geo[m][y]-geo[m][x])),
                          'zvt_variance_reduction_pct':summary(100*(1-vt[m][y]/vt[m][x])),
                          'control_ge8':int((m6[m][x]>=M).sum()),'arm_ge8':int((m6[m][y]>=M).sum())}
    byarea={}
    for a in (.025,.035,.05):
        h=np.isclose(B['r'][ib],a,atol=1e-12,rtol=0)
        byarea[str(a)]={'matched':int(h.sum()),'strict_arm':int((h&good[y]).sum()),'raw_arm':int((h&raw[y]).sum()),'gain3_balanced':int((h&(bg>=.003)).sum()),'gain3_rm6_iread_nonloss':int((h&strong).sum())}
    out['by_area']=byarea
    return out

def main():
    groups,G,W,red=setup();N=len(W)
    print('legal',[(k,len(v['keep'])) for k,v in groups.items()],flush=True)
    ds=[dict(G,W=W[:,i]) for i in range(5)]
    model=fit_model('kit_area');base=[model(d,p) for d,p in zip(ds,POL)]
    nom=sram_metrics(*base);mu={m:nom[m] for m in METRICS};iread=nom['iread']
    assert np.isfinite(np.column_stack([mu['rm'],mu['wm'],iread])).all()
    support=support_probability(G,W)
    geom=calc(model,ds,base,list(range(4)));print('GEOMETRY_DONE',flush=True)
    results={}
    for mode in ('kit_area','r19_reported'):
        a=copy.copy(model);a.avt_mode=mode;a.avt=a.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
        b=[a(d,p) for d,p in zip(ds,POL)]
        assert all(np.array_equal(base[i][k],b[i][k]) for i in range(5) for k in base[i])
        zvt=calc(a,ds,b,[4]);grads={m:np.concatenate((geom[m],zvt[m]),axis=2) for m in METRICS}
        sd={m:np.linalg.norm(grads[m].reshape(N,25),axis=1) for m in METRICS}
        var={m:np.sum(grads[m]**2,axis=(1,2)) for m in METRICS};vt={m:np.sum(grads[m][:,:,4]**2,axis=1) for m in METRICS};gv={m:np.sum(grads[m][:,:,:4]**2,axis=(1,2)) for m in METRICS}
        sigma=np.stack([a.avt[p]/np.sqrt(2*NSH*(W[:,i]+G['Tsh'])*G['Lg']*1e-6) for i,p in enumerate(POL)],axis=1)
        out={}
        for j in (1,2):
            cb='combined'+str(j)
            for ca in ('original','area'+str(j),'tsp'+str(j)):
                out[ca+'->'+cb]=pair_stats(groups,ca,cb,mu,sd,var,vt,gv,iread,sigma,support)
            for arm in ('area'+str(j),'tsp'+str(j)):
                out['original->'+arm]=pair_stats(groups,'original',arm,mu,sd,var,vt,gv,iread,sigma,support)
        # Archive comparison of prior full legal area-only matched aggregate to numerical precision.
        prior=json.loads((HERE.parent/'sram_effective_area'/'aggregate.json').read_text())['results'][mode]
        diffs=[]
        for j,oldkey in [(1,'plus_1_.5'),(2,'plus_2_1')]:
            r=out['original->area'+str(j)];v=prior[oldkey]
            assert r['matched']==v['matched_legal']
            for m in METRICS:
                for oldname,newname in [('six_sigma_mV','sixsigma_delta_mV'),('nominal_mV','nominal_delta_mV'),('fd_sd_mV','fd_sd_delta_mV')]:
                    diffs.append(abs(r['metric'][m][newname]['mean']-v['metric_pairs'][m][oldname]['difference']['mean']))
            diffs.extend([abs(r['balanced_gain_mV']['mean']-v['balanced_gain_mV']['mean']),abs(r['nominal_iread_delta_uA']['mean']-v['iread_uA']['difference']['mean'])])
        assert max(diffs)<1e-9,diffs
        results[mode]={'area_only_archive_fingerprint_max_abs':float(max(diffs)),'comparisons':out}
        print(mode,[(key,v['matched'],v['strict_arm'],v['gain3_balanced_rm6_iread_nonloss'],v['raw_arm']) for key,v in out.items() if 'combined' in key],flush=True)
    geometry={}
    for name,g in groups.items():
        geometry[name]={'legal':len(g['keep']),'excluded':96-len(g['keep']),'bounds_violations':g['bad_by_bound'],'contact_violation':int((~g['contact_ok']).sum())}
    for j in (1,2):
        A=groups['area'+str(j)];B=groups['combined'+str(j)]
        geometry['combined'+str(j)]['contact_rescue_new_legal_vs_area_only']=int((B['valid']&~A['valid']&~A['contact_ok']&A['bounds_ok']).sum())
        geometry['combined'+str(j)]['new_ineligible_vs_area_only']=int((A['valid']&~B['valid']).sum())
    report={'scope':'prelocked 2 combined Lg/Tsh/Tsp shifts with paired area/Tsp controls, fixed local FD model only, no actual score/MC or promotion',
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
            'cells_per_mode':N,'scenarios_per_mode':N*50,'geometry_summary':geometry,'results':results}
    (HERE/'aggregate.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
