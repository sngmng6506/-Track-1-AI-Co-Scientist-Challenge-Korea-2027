"""Planning only: five pre-fixed distinct legal designs, fresh iid n=2000/model.
No simulator, candidate coordinates or official scoring. Flag attestations are
not independent proof of provenance. In particular this is not for QMC.
"""
import math
from scipy.stats import binom
N=2000;K=5;P=.01;ALPHA=.05
PASS_MAX=8;FAIL_MIN=34;RANK_LOW=1967;RANK_HIGH=1992
FLAGS=('fixed_five_before_outcomes','canonical_distinct_and_complete_lifetime_ledger','legal_designs_verified','iid_within_each_frozen_model','same_2000_draws_for_leak_and_delay')
def joint_plan():
    tails=[float(binom.cdf(PASS_MAX,N,P)),float(binom.sf(FAIL_MIN-1,N,P)),float(binom.cdf(RANK_LOW-1,N,1-P)),float(binom.sf(RANK_HIGH-1,N,1-P))]
    budget=K*sum(tails)
    if not budget<=ALPHA:raise ValueError('joint error budget exceeded')
    return {'n':N,'candidates':K,'max_safe_exceedances':PASS_MAX,'min_unsafe_exceedances':FAIL_MIN,'delay_rank_inclusive_1based':[RANK_LOW,RANK_HIGH],'tail_bounds':tails,'family_error_upper':budget,'power_at_p':{str(p):float(binom.cdf(PASS_MAX,N,p)) for p in (.003,.005,.008,.01)},'scope':'fixed-model iid planning only; no QMC/physical/official score'}
def winner_from_summaries(rows,flags):
    # Existing validated cached summaries only; this cannot establish provenance.
    if not isinstance(rows,list) or len(rows)!=K or not isinstance(flags,dict) or any(type(flags.get(f)) is not bool for f in FLAGS):raise ValueError('invalid five-design/attestation schema')
    statuses=[];bounds=[];fresh=True
    for r in rows:
        if not isinstance(r,dict) or not all(x in r for x in ('draws','strict_leak_gt_3na','prior_draws','delay_rank_low','delay_rank_high')):raise ValueError('invalid row schema')
        n,k,prior,lo,hi=(r[x] for x in ('draws','strict_leak_gt_3na','prior_draws','delay_rank_low','delay_rank_high'))
        if type(n)is not int or n!=N or type(k)is not int or not 0<=k<=N:raise ValueError('invalid count')
        if prior is not None and (type(prior)is not int or prior<0):raise ValueError('invalid prior count')
        fresh &= prior==0
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in (lo,hi)) or lo>hi:raise ValueError('invalid delay rank interval')
        bounds.append((lo,hi));statuses.append('conditional_feasible' if k<=PASS_MAX else 'conditional_infeasible' if k>=FAIL_MIN else 'HOLD')
    attested=fresh and all(flags[f] for f in FLAGS)
    # HOLD rivals may be feasible. No exclusion or optimistic tie-breaking.
    strict=[i for i,s in enumerate(statuses) if s=='conditional_feasible' and all(i==j or t=='conditional_infeasible' or bounds[i][1]<bounds[j][0] for j,t in enumerate(statuses))] if attested else []
    return {'scope':'OWNER_PRIVATE attested fixed model only; no official winner','joint_error_upper':joint_plan()['family_error_upper'],'attested_fresh_contract':attested,'conditional_statuses':statuses if attested else ['HOLD']*K,'strict_winner_index_0based':strict[0] if len(strict)==1 else None}
