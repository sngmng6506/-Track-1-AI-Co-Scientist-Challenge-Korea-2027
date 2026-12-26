import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import sys,copy,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_nonlinear_mc'))
from nonlinear_mc import locked_inputs,Audit,stat,DEV_KEYS,BOUNDS,fit_model,SEEDS,NMC,ARMS,METRICS,THRESHOLDS,sram_area,A0,sram_mc,mean_minus_6sigma,valid_geometry
from pool import setup_nn,nn_ratio
from mbcfet_kit.compact import SPEC,S_SP
def run():
    x,A,_=locked_inputs()
    b=json.loads((HERE.parent/'sram_nonlinear_mc/PRIVATE_seed_cell_metrics.json').read_text())
    w0=x['widths'];g=x['geometry'];assert np.allclose(x['area_savings'],.025,atol=1e-12,rtol=0)
    assert np.array_equal(w0[:,1],w0[:,3]) and np.array_equal(w0[:,2],w0[:,4])
    assert all(a.all() for a in valid_geometry(g))
    _,params=setup_nn(); ref=SPEC['reference_sram']
    widths=[w0.copy()]
    savings=(.025,.0125,0.)
    for s in savings[1:]:
        w=w0.copy()
        w[:,0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*S_SP)*(1-s)-w[:,2]-1.5*S_SP
        assert np.array_equal(w[:,1:],w0[:,1:])
        assert np.allclose(1-sram_area(w[:,2],w[:,1],w[:,0])/A0,s,rtol=0,atol=1e-12)
        assert (w[:,0]>w0[:,0]).all()
        lo,hi=BOUNDS['W']; assert ((w>=lo)&(w<=hi)).all()
        widths.append(w)
    support=[int(np.column_stack([nn_ratio(g,w[:,0],'n',params),nn_ratio(g,w[:,1],'n',params),nn_ratio(g,w[:,2],'p',params)]).max(1).__le__(1+1e-12).sum()) for w in widths]
    print('legal all; both support',support,flush=True)
    model=fit_model('kit_area'); assert model.kit_area==A[ARMS[0]]
    rec=np.empty((3,3,4,5,3)); delta_mean=np.zeros((3,3,4,5)); delta_sd=np.zeros_like(delta_mean); exit_count=np.empty_like(delta_mean)
    for mi,mode in enumerate(ARMS):
      m=copy.copy(model);m.avt_mode=mode;m.avt=A[mode].copy()
      for j,seed in enumerate(SEEDS):
        for c in range(5):
          old=None; tape=None
          for wi,w in enumerate(widths):
            a=Audit(m); r=sram_mc(a,dict(zip(DEV_KEYS,g[c].tolist())),float(w[c,2]),float(w[c,1]),float(w[c,0]),NMC,np.random.default_rng(seed))
            assert a.n==5 and all(np.asarray(v).shape==(NMC,) and np.isfinite(v).all() for v in r.values())
            vals=np.array([1e3*mean_minus_6sigma(r['rm']),1e3*mean_minus_6sigma(r['wm']),1e6*np.median(r['iread'])])
            rec[wi,mi,j,c]=vals;exit_count[wi,mi,j,c]=a.mask.sum()
            if wi==0:
              old=r;tape=a.h.hexdigest(); prior=b[mode][j][c]
              assert prior['valid'] and np.array_equal(vals,np.array(list(prior['metrics'].values())))
              assert prior['support_box_exit_count']==a.mask.sum()
            else:
              assert tape==a.h.hexdigest() and np.array_equal(r['vm'],old['vm'])
              delta_mean[wi,mi,j,c]=1e3*(r['wm'].mean()-old['wm'].mean())
              delta_sd[wi,mi,j,c]=1e3*(r['wm'].std()-old['wm'].std())
              assert abs(delta_mean[wi,mi,j,c]+1e3*(r['vw'].mean()-old['vw'].mean()))<1e-10
              assert abs(vals[1]-rec[0,mi,j,c,1]-(delta_mean[wi,mi,j,c]-6*delta_sd[wi,mi,j,c]))<1e-10
        print('mode',mode,'seed',j,'complete',flush=True)
    np.savez(HERE/'PRIVATE_metrics.npz',scores=rec,delta_mean=delta_mean,delta_sd=delta_sd,exit_count=exit_count)
    out={'scope':'matched five PG-only area diagnostic; no actual source labels, no adoption; existing 2.5% area guard preserved','mode_names':list(ARMS),'savings_pct':[100*s for s in savings],'nn_supported_counts':support,'baseline_parity_calls':60,'alternative_draws':240000,'vm_bitwise_invariant_calls':120,'conditions':{}}
    for wi,s in enumerate(savings):
      v=rec[wi]; dd=v-rec[0]
      strict=np.all(v>=THRESHOLDS['strict'],axis=-1);raw=np.all(v>=THRESHOLDS['raw'],axis=-1)
      d={'all12_strict_cells':int(strict.all(axis=(0,1)).sum()),'all12_raw_cells':int(raw.all(axis=(0,1)).sum()),'area_guard':bool(s>=.025),'modes':{}}
      for mi,mode in enumerate(ARMS):
        d['modes'][mode]={'strict_all4':int(strict[mi].all(0).sum()),'raw_all4':int(raw[mi].all(0).sum()),'strict_total':int(strict[mi].sum()),'raw_total':int(raw[mi].sum()),'metrics':{k:stat(v[mi,:,:,i]) for i,k in enumerate(METRICS)},'delta':{k:stat(dd[mi,:,:,i]) for i,k in enumerate(METRICS)},'wm_mean_delta_mV':stat(delta_mean[wi,mi]),'wm_sd_penalty_delta_mV':stat(-6*delta_sd[wi,mi]),'support_box_exit_pct':stat(100*exit_count[wi,mi]/NMC),'wm_gain_positive':int((dd[mi,:,:,1]>0).sum())}
      out['conditions'][str(s)]=d
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:[v['all12_strict_cells'],v['all12_raw_cells']] for k,v in out['conditions'].items()}),flush=True)
if __name__=='__main__':run()
