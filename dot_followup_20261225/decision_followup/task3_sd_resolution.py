"""Finite-sample label resolution, supplied TRAIN MC only."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import gammaln,betaln,betainc
from scipy.stats import chi2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT
def moments(n):
    nu=n-1
    z=np.sqrt(2/nu)*np.exp(gammaln((nu+1)/2)-gammaln(nu/2))
    inv=np.sqrt(nu/2)*np.exp(gammaln((nu-1)/2)-gammaln(nu/2))
    def mare(a):return 1-a*inv+2*(a*inv*chi2.cdf(nu*a*a,nu-1)-chi2.cdf(nu*a*a,nu))
    pop_mare=z-1+2*(chi2.cdf(nu,nu)-z*chi2.cdf(nu,nu+1))
    a=np.sqrt(chi2.ppf(.5,nu-1)/nu)
    return dict(n=n,mean_sd_ratio=z,cv_sd=np.sqrt(1-z*z)/z,central_ratio95=np.sqrt(chi2.ppf([.025,.975],nu)/nu).tolist(),population_denominator_mare=pop_mare,sample_denominator_oracle_mare=mare(1),restricted_normal_optimal_factor=a,restricted_normal_optimal_mare=mare(a))
def main():
    b=19/2
    e=np.exp(betaln(b+.5,b-.5)-betaln(b,b))
    half_expected=e-1+2*(.5-e*betainc(b+.5,b-.5,.5))
    group=[]; pol={}
    for t in 'np':
        d=pd.read_csv(KIT/'data'/f'mc_samples_train_{t}.csv',usecols=['design_id','sample','Vtsat'])
        assert len(d)==3200 and d.design_id.nunique()==80
        assert all(np.array_equal(np.sort(g['sample']),np.arange(40)) for _,g in d.groupby('design_id'))
        s=d.assign(half=d['sample']%2).groupby(['design_id','half']).Vtsat.std(ddof=1).unstack()
        assert s.shape==(80,2) and np.isfinite(s.to_numpy()).all() and (s.to_numpy()>0).all()
        full=d.groupby('design_id').Vtsat.std(ddof=1).loc[s.index]
        a=np.abs(s[0]/s[1]-1);b=np.abs(s[1]/s[0]-1)
        g=pd.DataFrame({'even_over_odd':a,'odd_over_even':b,'bidirectional':.5*(a+b),'full_over_even':np.abs(full/s[0]-1),'full_over_odd':np.abs(full/s[1]-1)})
        pol[t]={'group_count':len(g),'mean':g.mean().to_dict()};group.append(g)
    g=pd.concat(group,ignore_index=True)
    out={'ideal_normal40':moments(40),'ideal_normal_independent_half_ratio_mare':half_expected,'empirical_pol':pol,'empirical_equal_group':{'group_count':len(g),'mean':g.mean().to_dict(),'median_bidirectional':float(g.bidirectional.median()),'p95_bidirectional':float(g.bidirectional.quantile(.95))},'note':'No model fit, new MC, test labels, or universal error floor; full-half pairs dependent.'}
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
