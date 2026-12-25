"""Descriptive model-only selected-cell statistical audit. No simulation or coordinate read."""
from pathlib import Path
import json,hashlib,numpy as np
from scipy.stats import binom,beta
HERE=Path(__file__).resolve().parent;P=HERE.parent
source=P/'logic_fixed_speed_first_mc/PRIVATE_MC_METRICS.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def critical(n,p,a):
    k=int(binom.ppf(a,n,p))
    while binom.cdf(k,n,p)>a:k-=1
    assert binom.cdf(k,n,p)<=a<binom.cdf(k+1,n,p)
    return k
def main():
    rows=read(source);caps=np.array([r['speed_cap_ps']for r in read(P/'latent_proposal_q4096/q4096_aggregate.json')['results']]);modes=('B_RBF','offset_RBF')
    oldref=read(P/'logic_fixed_speed_first_mc/public_summary.json')
    D=np.array([[[v['p99_fo3_ps']for v in r]for r in rows[m]['rows']]for m in modes]);L=np.array([[[v['p99_leak_nA']for v in r]for r in rows[m]['rows']]for m in modes]);C=np.array([[[v['counts']for v in r]for r in rows[m]['rows']]for m in modes]);R=np.array([[v['p99_fo3_ps']for v in rows[m]['refs']]for m in modes])
    G=100*(1-D/R[:,:,None]);qual=((L<=3)&(D<=caps)).all((0,1));assert qual.sum()==1 and qual.sum()==oldref['joint']['both_raw_speed_all_seeds']
    assert np.isclose(G[:,:,qual].min(),oldref['joint']['best_worst_seed_both_raw_gain_pct'],rtol=0,atol=1e-10)
    stats={}
    for j,m in enumerate(modes):
        cc=C[j,:,qual,:].reshape(4,3);c=cc.sum(0);pr=c/8000;g=G[j,:,qual].ravel()
        # p99 interpolation with 2000 draws: <=19 exceedances guaranteed pass, >=21 guaranteed fail, 20 ambiguous.
        rawlo=float(binom.cdf(19,2000,pr[1]));rawhi=float(binom.cdf(20,2000,pr[1]));stress=float(binom.cdf(2,2000,pr[0]))
        stats[m]={'draws':8000,'counts_pooled_stress_raw_scenario':c.tolist(),'rates_pooled_stress_raw_scenario':pr.tolist(),
                  'counts_range_stress_raw_scenario':[cc.min(0).tolist(),cc.max(0).tolist()],
                  'p99_raw_leak_nA_range':[float(L[j,:,qual].min()),float(L[j,:,qual].max())],
                  'p99_delay_ps_range':[float(D[j,:,qual].min()),float(D[j,:,qual].max())],
                  'paired_ref_relative_gain_pct_range':[float(g.min()),float(g.max())],
                  'minimum_class_delay_slack_ps':float((caps[qual]-D[j,:,qual]).min()),
                  'descriptive_plugin_raw_seed_pass_lower_upper':[rawlo,rawhi],
                  'descriptive_plugin_raw_all_4_seed_pass_lower_upper':[rawlo**4,rawhi**4],
                  'descriptive_plugin_stress_seed_pass':stress,'descriptive_plugin_stress_all_4_seed_pass':stress**4}
    a=.05/6;thresholds={}
    for n in (8000,16000):
        thresholds[str(n)]={}
        for name,p0 in [('raw_or_speed',.01),('stress',.001090908)]:
            k=critical(n,p0,a);thresholds[str(n)][name]={'target':p0,'maximum_exceedance_count':k,'Pr_at_target_count_le_k':float(binom.cdf(k,n,p0)),'next_count_Pr_at_target_le_k1':float(binom.cdf(k+1,n,p0)),'upper_1_minus_alpha_at_k':float(beta.ppf(1-a,k+1,n-k))}
    out={'scope':'Prior selected cell descriptive plug-in rates, no coordinate/identity or simulation; model-only conditional; not independent population/silicon validation','private_metric_source_sha256':sha(source),'selected_count':int(qual.sum()),'models':stats,
         'prospective_family_alpha':.05,'prospective_tests':6,'per_test_alpha':a,'prospective_fixed_bank_count_cutoffs':thresholds}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
