"""Static aggregate verification of matched n/p shared task kernel comparison.
No model fit/recovery rerun, no raw row data/predictions or private digests emitted.
"""
from pathlib import Path
import json,math,hashlib
P=Path(__file__).resolve().parents[1];H=Path(__file__).resolve().parent;Q=P/'nominal_shared_classical_20261226'
END=('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff')
MODE=('original_separate','matched_separate','joint_shared')
N=0
def need(b,k):
    global N
    if not b:raise AssertionError(k)
    N+=1
def near(a,b):return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-13)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compare(a,b):
    if isinstance(a,dict):need(set(a)==set(b),'metric fields');[compare(v,b[k])for k,v in a.items()]
    elif isinstance(a,(str,bool)) or a is None:need(a==b,'metric categorical')
    else:need(near(a,b),'metric numeric')
def gates(a,b):
    v={k:a[k]<=1.05*b[k] for k in END}
    v['optimism']=a['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-12
    for k in b['thresholds']:v['false_safe_'+k]=a['thresholds'][k]['false_safe']<=b['thresholds'][k]['false_safe']
    q=a['compatibility'];v['physical']=q['invalid']==0 and not any(q['negative_increment_rows'].values()) and q['same_bias_endpoint_gt_1e_8_rows']==0
    return v
def vals(m,n):
    for k in (*END,'p95_Ioff_optimism','illustrative_linear_score'):
        need(math.isfinite(m[k]) and m[k]>=0,'finite nonnegative metric')
    need(m['p95_Ioff_optimism']<=m['p95_Ioff']+1e-12,'optimism bounded by absolute Ioff')
    expected=sum(100*max(0,1-m[k]/.1) for k in END[:3])/3
    need(near(expected,m['illustrative_linear_score']),'local linear score arithmetic')
    for key,q in m['thresholds'].items():
        need(key in ('3e-09','6e-09'),'fixed leakage threshold')
        need(0<=q['true_safe']<=n and 0<=q['predicted_safe']<=n and 0<=q['false_safe']<=q['predicted_safe'] and 0<=q['false_abstain']<=q['true_safe'],'threshold counts')
        need(q['predicted_safe']-q['false_safe']==q['true_safe']-q['false_abstain'],'classification confusion closure')
    q=m['compatibility'];need(q['invalid']==0 and not any(q['negative_increment_rows'].values()) and q['same_bias_endpoint_gt_1e_8_rows']==0 and q['same_bias_endpoint_max_abs_decades']<=1e-8,'compatibility')
def main():
    a=read(Q/'aggregate.json');part=read(Q/'partial_private.json');old=read(H/'prior_offset_public_aggregate.json')['aggregate']
    for k,v in part['private_bindings'].items():need(sha(k)==v,'immutable source/input binding')
    need(a['complete'] and a['held_rows']==2400 and a['paired_folds']==part['completed_paired_folds']==5 and a['cross_polarity_exact_geometry_overlap_count']==0,'all paired folds')
    need(tuple(a['models'])==MODE and (a['rho'],a['alpha'],a['lambda'])==(.5,.1,.001),'predeclared architecture')
    compare(part['cells'],a['cells'])
    compare(a['groups']['all2400']['original_separate'],old)
    need(a['published_original_aggregate_max_abs_delta']==0 and a['original_compatibility_thresholds_exact'],'exact old pooled reproduction')
    # Last paired-fold diagnostics available, not all per-fold fitted arrays.
    ds=part['latest_diagnostics']
    need(ds['matched_separate']['rho']==0 and ds['joint_shared']['rho']==.5 and ds['matched_separate']['ell']==ds['joint_shared']['ell']>0,'matched kernel length')
    for d in ds.values():
        need(d['target_train_rows']==1920 and d['ridge_kernel_columns']==492 and d['kernel_normal_eq_max_abs_residual']<=1e-8,'matched trend columns/normal residual')
    counts={k:0 for k in MODE[:2]}
    for pol in 'np':
        for j in range(5):
            rec=a['cells'][f'{pol}_{j}'];need((rec['train'],rec['held'])==(960,240),'exact per-cell size')
            m=rec['metrics'];need(set(m)==set(MODE),'complete arm metrics')
            for x in m.values():vals(x,240)
            for ref in MODE[:2]:
                g=gates(m['joint_shared'],m[ref]);need(g==rec['joint_gates'][ref],'independent per-cell gate')
                counts[ref]+=sum(g.values())
    need(len(a['cells'])==10 and counts==a['per_cell_gate_pass_counts']==dict.fromkeys(MODE[:2],80),'80/80 matched per-cell gates both comparators')
    for gr,pols in [('all2400','np'),('n1200','n'),('p1200','p')]:
        g=a['groups'][gr];nn=1200*len(pols)
        for k in MODE:
            m=g[k];vals(m,nn);cs=[a['cells'][f'{p}_{j}']['metrics'][k]for p in pols for j in range(5)]
            for q in END[:3]:need(near(m[q],sum(v[q] for v in cs)/len(cs)),'equal-sized fold weighted mean')
            for th,z in m['thresholds'].items():
                for f,v in z.items():need(v==sum(c['thresholds'][th][f]for c in cs),'threshold count pooling')
            need(near(m['compatibility']['same_bias_endpoint_max_abs_decades'],max(v['compatibility']['same_bias_endpoint_max_abs_decades']for v in cs)),'compatibility max pooling')
            # Pooled quantiles cannot be reconstructed from fold quantiles; enforce necessary min/max range only.
            for q in ('p95_Ioff','p95_Ioff_optimism'):
                need(min(v[q]for v in cs)-1e-12<=m[q]<=max(v[q]for v in cs)+1e-12,'quantile lies inside component range')
    m=a['groups']['all2400'];gg={ref:{k:m['joint_shared'][k]<=.95*m[ref][k] for k in END}for ref in MODE[:2]}
    need(gg==a['material_pooled_gates'] and all(all(x.values())for x in gg.values()),'pooled materiality both baseline comparisons')
    need(a['research_gate'] is True and a['adopted'] is False,'research only gate no adoption')
    strict_reduction={ref:{k:sum(v['metrics']['joint_shared'][k]<v['metrics'][ref][k]for v in a['cells'].values())for k in END}for ref in MODE[:2]}
    need(all(all(v==10 for v in q.values())for q in strict_reduction.values()),'strict cell endpoint reduction all40 vs both')
    rel={ref:{k:100*(1-m['joint_shared'][k]/m[ref][k])for k in END}for ref in MODE[:2]}
    out={'scope':'Independent static public historical parity, pooled arithmetic/threshold/physical and gate recount; p95 pooling checked necessary range only (no row predictions retained). Source/lock reviewed. No new fit, external validation or actual score.',
         'checks':N,'all_pass':True,'old_pooled_baseline_exact':True,'gate_counts':counts,'material_pooled_gate':gg,'relative_error_reduction_pct':rel,'strict_reduction_cell_counts':strict_reduction,
         'research_gate':True,'adopted':False,'no_new_auditor_fit':True}
    (H/'classical_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
