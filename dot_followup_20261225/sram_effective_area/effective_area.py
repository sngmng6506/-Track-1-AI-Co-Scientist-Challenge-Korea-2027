"""Fixed joint Lg/Tsh area-matching sensitivity, no MC or candidate promotion."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,copy,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_variance_diagnostics'))
from variance_diagnostics import calc,summary,fit_model,R19_REPORTED,make_cells,ROLES,POL,AXES,M,I,METRICS
from sram_locked_reconstruction import support_probability
from mbcfet_kit.compact import SPEC,BOUNDS,process_ok,sram_area,sram_metrics,NSH
SHIFTS={'plus_1_.5':(1.,.5),'plus_2_1':(2.,1.)}
def select_cells():
    d,w,red=make_cells()
    h=np.arange(len(w))%5==0
    d={k:v[h] for k,v in d.items()};w=w[h];red=red[h]
    assert len(w)==96
    groups=[{'name':'base','indices':np.arange(96),'g':d,'w':w,'red':red}]
    for name,(dl,dt) in SHIFTS.items():
        D={k:v.copy() for k,v in d.items()}
        D['Lg']+=dl;D['Tsh']+=dt
        legal_reasons={k:(D[k]>=BOUNDS[k][0])&(D[k]<=BOUNDS[k][1]) for k in D}
        contact=process_ok(D)
        valid=np.logical_and.reduce([*legal_reasons.values(),contact])
        h=np.flatnonzero(valid)
        assert len(h)>0
        groups.append({'name':name,'indices':h,'g':{k:v[h] for k,v in D.items()},'w':w[h],'red':red[h],
                       'nominal_legal':len(h),'nominal_illegal':96-len(h),'bounds_violation_counts':{k:int((~v).sum()) for k,v in legal_reasons.items() if not v.all()},'contact_violation':int((~contact).sum())})
    fullg={k:np.concatenate([r['g'][k] for r in groups]) for k in d}
    fullw=np.concatenate([r['w'] for r in groups]);fullred=np.concatenate([r['red'] for r in groups])
    a0=sram_area(SPEC['reference_sram']['W_PU'],SPEC['reference_sram']['W_PD'],SPEC['reference_sram']['W_PG'])
    a=sram_area(fullw[:,2],fullw[:,1],fullw[:,0])
    assert np.allclose(1-a/a0,fullred,rtol=0,atol=1e-12)
    return groups,fullg,fullw,fullred

def pair_summary(x,y,units=1):
    return {'before':summary(units*x),'after':summary(units*y),'difference':summary(units*(y-x)),'increase_count':int((y>x).sum()),'decrease_count':int((y<x).sum())}

def aggregate_pair(groups,GN,base,mu,iread,grads,mode,model):
    g=groups[0]['g'];w=groups[0]['w']
    # local Pelgrom nominal sigma check from supplied OffsetCircuitModel explicit zvt.
    sigma=np.stack([model.avt[p]/np.sqrt((2*NSH*(groups[0]['w'][:,i]+g['Tsh'])*g['Lg']*1e-6)) for i,p in enumerate(POL)],axis=1)
    out={}
    start=96
    for r in groups[1:]:
        ix=r['indices'];n=len(ix);ih=np.arange(start,start+n);start+=n
        assert np.array_equal(groups[0]['w'][ix],r['w']) and np.array_equal(groups[0]['red'][ix],r['red'])
        b={m:mu[m][ix] for m in METRICS};a={m:mu[m][ih] for m in METRICS}
        vs={m:np.sum(grads[m]**2,axis=(1,2)) for m in METRICS}
        sd={m:np.linalg.norm(grads[m].reshape(len(iread),25),axis=1) for m in METRICS}
        vtv={m:np.sum(grads[m][:,:,4]**2,axis=1) for m in METRICS}
        geov={m:np.sum(grads[m][:,:,:4]**2,axis=(1,2)) for m in METRICS}
        mb={m:b[m]-6*sd[m][ix] for m in METRICS};ma={m:a[m]-6*sd[m][ih] for m in METRICS}
        rb=iread[ix];ra=iread[ih]
        before=(mb['rm']>=M)&(mb['wm']>=M)&(rb>=I)
        after=(ma['rm']>=M)&(ma['wm']>=M)&(ra>=I)
        rawb=(mb['rm']>=0)&(mb['wm']>=0)&(rb>=30e-6)
        rawa=(ma['rm']>=0)&(ma['wm']>=0)&(ra>=30e-6)
        minb=np.minimum(mb['rm'],mb['wm']);mina=np.minimum(ma['rm'],ma['wm']);gain=mina-minb
        win=(ma['wm']-mb['wm']>=.003)
        bal=gain>=.003
        iread_ok=ra>=rb-1e-12
        part={}
        for m in METRICS:
            assert np.all(vs[m]>=0)&np.all(vtv[m]>=0)&np.all(geov[m]>=0)
            part[m]={
                'nominal_mV':pair_summary(b[m],a[m],1e3),
                'six_sigma_mV':pair_summary(mb[m],ma[m],1e3),
                'fd_sd_mV':pair_summary(sd[m][ix],sd[m][ih],1e3),
                'delta_6sigma_from_nominal_mV':summary(1e3*(a[m]-b[m])),
                'delta_6sigma_from_penalty_mV':summary(-6e3*(sd[m][ih]-sd[m][ix])),
                'fd_variance_mV2':pair_summary(vs[m][ix],vs[m][ih],1e6),
                'zvt_fd_variance_mV2':pair_summary(vtv[m][ix],vtv[m][ih],1e6),
                'geometry_fd_variance_mV2':pair_summary(geov[m][ix],geov[m][ih],1e6),
                'zvt_relative_variance_reduction_pct':summary(100*(1-vtv[m][ih]/vtv[m][ix])),
                'pass_ge8_before':int((mb[m]>=M).sum()),'pass_ge8_after':int((ma[m]>=M).sum()),
            }
        dr=r['g']
        sigma2=np.stack([model.avt[p]/np.sqrt((2*NSH*(r['w'][:,i]+dr['Tsh'])*dr['Lg']*1e-6)) for i,p in enumerate(POL)],axis=1)
        # Independent mapped CP zvt perturbation: one role at a time, do all matched
        # base+new query geometry; threshold shift at zvt=1 minus nominal equals sigma.
        diff=0.
        for i,p in enumerate(POL):
            for rows,expected in [(ix,sigma[ix,i]),(ih,sigma2[:,i])]:
                D=dict({k:v[rows] for k,v in GN['g'].items()},W=GN['w'][rows,i])
                z=model(D,p,{'zvt':1.})
                actual=z['Vt0']-base[i]['Vt0'][rows]
                diff=max(diff,float(np.max(np.abs(actual-expected))))
        assert diff<1e-12
        area_counts={}
        for target in (.025,.035,.05):
            h=np.isclose(r['red'],target,rtol=0,atol=1e-12)
            area_counts[str(target)]={'matched':int(h.sum()),'strict_after':int((h&after).sum()),'balanced_gain_ge3':int((h&bal).sum()),
                                      'balanced_gain_ge3_read_non_degraded':int((h&bal&iread_ok).sum()),'raw_after':int((h&rawa).sum())}
        out[r['name']]={'matched_legal':n,'excluded':96-n,'bounds_violation_counts':r['bounds_violation_counts'],'contact_violation':r['contact_violation'],
                         'strict_before':int(before.sum()),'strict_after':int(after.sum()),'raw_before':int(rawb.sum()),'raw_after':int(rawa.sum()),
                         'strict_wm6_gain_ge3_after':int((after&win).sum()),'strict_balanced_gain_ge3_no_read_loss_after':int((after&bal&iread_ok).sum()),
                         'balanced_gain_ge3_count':int(bal.sum()),'balanced_gain_ge3_no_read_loss_count':int((bal&iread_ok).sum()),
                         'balanced_gain_mV':summary(1e3*gain),'metric_pairs':part,'iread_uA':pair_summary(rb,ra,1e6),'read_nominal_non_degraded_count':int(iread_ok.sum()),
                         'pelgrom_vt_sigma_reduction_pct/role':{k:summary(100*(1-sigma2[:,i]/sigma[ix,i])) for i,k in enumerate(ROLES)},
                         'pelgrom_vt_sigma_mV/role':{k:pair_summary(sigma[ix,i],sigma2[:,i],1e3) for i,k in enumerate(ROLES)},
                         'pelgrom_additive_mapping_max_abs_V':diff,
                         'geometry_box_exit_probability':pair_summary(support_probability(g,w)[ix],support_probability(dr,r['w'])),
                         'by_area':area_counts}
    assert start==len(iread)
    return out

def main():
    groups,whole,w,red=select_cells()
    n=len(w);print('N',n,'groups',[(r['name'],len(r['w'])) for r in groups],flush=True)
    ds=[dict(whole,W=w[:,i]) for i in range(5)]
    model=fit_model('kit_area')
    base=[model(d,p) for d,p in zip(ds,POL)]
    nominal=sram_metrics(*base);mu={m:nominal[m] for m in METRICS};iread=nominal['iread']
    assert np.isfinite(np.column_stack([mu['rm'],mu['wm'],iread])).all()
    geom=calc(model,ds,base,list(range(4)));print('GEOMETRY_DONE',flush=True)
    results={}
    for mode in ('kit_area','r19_reported'):
        a=copy.copy(model);a.avt_mode=mode;a.avt=a.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
        base2=[a(d,p) for d,p in zip(ds,POL)]
        assert all(np.array_equal(base[i][k],base2[i][k]) for i in range(5) for k in base[i])
        zvt=calc(a,ds,base2,[4])
        grads={m:np.concatenate((geom[m],zvt[m]),axis=2) for m in METRICS}
        results[mode]=aggregate_pair(groups,{'g':whole,'w':w},base2,mu,iread,grads,mode,a)
        print(mode,[(k,v['strict_after'],v['balanced_gain_ge3_count'],v['balanced_gain_ge3_no_read_loss_count']) for k,v in results[mode].items()],flush=True)
    out={'scope':'fixed two nominal Lg/Tsh perturbations on prior 96 uniform SRAM controls, exact model proxy FD only, not actual SRAM MC/score/safety, no candidates',
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'lock_sha256':hashlib.sha256((HERE/'LOCK.md').read_bytes()).hexdigest(),
         'fixed_cells_per_mode':n,'fd_scenarios_per_mode':50*n,'results':results}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
