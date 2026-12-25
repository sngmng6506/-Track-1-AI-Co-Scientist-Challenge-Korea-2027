"""Post-gate explanatory decomposition, only same five nominal fixed cells; no new MC."""
from nonlinear_mc import *
from mbcfet_kit.compact import sram_metrics
def main():
    x,A,_=locked_inputs(); m=fit_model('kit_area')
    nom=sram_metrics(*[m(dict(zip(DEV_KEYS,x['geometry'].T),W=x['widths'][:,i]),POL[i]) for i in range(5)])
    prev=json.loads((HERE/'PRIVATE_seed_cell_metrics.json').read_text())
    assert all(len(prev[k])==4 and all(len(row)==5 and all(r['valid'] for r in row) for row in prev[k]) for k in ARMS)
    r={}
    for mode,fd in ((ARMS[1],x['full_fd_metrics']),(ARMS[2],x['upper_fd_metrics'])):
        a={}
        assert np.array_equal(nom['iread'],fd[:,2])
        for i,k in enumerate(('rm','wm')):
            fmu=1e3*nom[k];fsd=(fmu-1e3*fd[:,i])/6
            mmu=np.array([[v[k+'_mean_mV'] for v in row] for row in prev[mode]])
            msd=np.array([[v[k+'_sd_mV'] for v in row] for row in prev[mode]])
            drift=mmu-fmu; penalty=-6*(msd-fsd); tail=drift+penalty
            exact=np.array([[v['metrics'][k.upper()+'6_mV'] for v in row] for row in prev[mode]])-1e3*fd[:,i]
            assert np.max(abs(exact-tail))<1e-10
            a[k]={'nominal_mean_mV':stat(fmu),'FD_SD_mV':stat(fsd),'MC_mean_mV':stat(mmu.ravel()),'MC_SD_mV':stat(msd.ravel()),
              'MC_minus_nominal_mean_mV':stat(drift.ravel()),'minus_six_MC_minus_FD_SD_mV':stat(penalty.ravel()),'total_margin_difference_mV':stat(tail.ravel()),'max_abs_additivity_residual_mV':float(np.max(abs(exact-tail)))}
        r[mode]=a
    o={'scope':'Post-gate exact arithmetic decomposition on same fixed cells, same stochastic outputs, no new MC. FD nominal minus 6 local SD versus MC sample mean minus 6 sample SD. Neither term is physical truth.','results':r}
    (HERE/'decomposition_public.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    print(json.dumps(o,indent=2))
if __name__=='__main__':main()
