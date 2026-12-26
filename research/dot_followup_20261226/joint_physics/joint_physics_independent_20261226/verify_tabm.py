"""Static joint TabM pilot source/aggregate audit; no fit/model evaluation."""
from pathlib import Path
import json,math,hashlib
P=Path(__file__).resolve().parents[1];H=Path(__file__).resolve().parent;Q=P/'nominal_tabm_joint_cp_20261226'
END=('IdVg_decade','IdVd_relative','Cgg_relative','p95_Ioff')
N=0
def need(b,k):
    global N
    if not b:raise AssertionError(k)
    N+=1
def near(a,b):return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-13)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compare(a,b):
    if isinstance(a,dict):need(set(a)==set(b),'metric field parity');[compare(v,b[k])for k,v in a.items()]
    elif isinstance(a,(list,tuple)):need(len(a)==len(b),'metric list parity');[compare(x,y)for x,y in zip(a,b)]
    elif isinstance(a,(str,bool)) or a is None:need(a==b,'categorical parity')
    else:need(near(a,b),'numeric parity')
def gate(a,b,reduce=True):
    g={k:a[k]<=1.05*b[k]for k in END[:3]}
    g['p95_gate']=a['p95_Ioff']<=(.95 if reduce else 1.05)*b['p95_Ioff']
    g['optimism']=a['p95_Ioff_optimism']<=b['p95_Ioff_optimism']+1e-12
    for k in b['thresholds']:g['false_safe_'+k]=a['thresholds'][k]['false_safe']<=b['thresholds'][k]['false_safe']
    q=a['compatibility'];g['physical']=not q['invalid'] and not any(q['negative_increment_rows'].values()) and not q['same_bias_endpoint_gt_1e_8_rows']
    return g
def metric(m,n):
    for k in (*END,'p95_Ioff_optimism','illustrative_linear_score'):
        need(math.isfinite(m[k]) and m[k]>=0,'finite metric')
    need(m['p95_Ioff_optimism']<=m['p95_Ioff']+1e-12,'optimism bounded')
    need(near(m['illustrative_linear_score'],sum(100*max(0,1-m[k]/.1)for k in END[:3])/3),'illustrative score')
    for th,q in m['thresholds'].items():
        need(th in ('3e-09','6e-09'),'threshold label')
        need(0<=q['true_safe']<=n and 0<=q['predicted_safe']<=n and 0<=q['false_safe']<=q['predicted_safe'] and 0<=q['false_abstain']<=q['true_safe'],'threshold count bounds')
        need(q['predicted_safe']-q['false_safe']==q['true_safe']-q['false_abstain'],'threshold confusion closure')
def main():
    a=read(Q/'aggregate_public_safe.json');p=read(Q/'partial_private.json');old=read(P/'nominal_shared_classical_20261226/aggregate.json')
    need(p['complete'] and a['folds']==[0,1] and a['held_memberships']==960,'two fixed complete folds')
    for k,v in p['private_bindings'].items():need(sha(k)==v,'unchanged source/input bindings')
    compare(p['cells'],a['cells'])
    need(a['tabm_version']=='0.0.3' and a['epochs']==256 and a['batch']==64 and a['lr']==.002 and a['weight_decay']==.0003 and a['huber_beta']==.5,'fixed architecture/training')
    need(a['separate_total_params']==9024 and a['joint_params']==8928 and a['training_rows_per_polarity_fold']==960,'matched total budget')
    nh={k:0 for k in ('joint_vs_separate','joint_vs_offset')};hg={**nh,'separate_vs_offset':0};par=0
    for j in (0,1):
        for pidx,pol in enumerate('np'):
            k=f'{pol}_{j}';z=a['cells'][k];need((z['train'],z['held'])==(960,240),'cell size')
            sep,join=z['separate_training'],z['joint_training']
            need(sep['parameters']==4512 and sep['steps']==256*15 and sep['examples_per_epoch']==960 and sep['seed']==202612261600+100*j+pidx,'independent actual train receipt')
            need(join['parameters']==8928 and join['steps']==256*30 and join['examples_per_epoch']==1920 and join['seed']==202612261610+100*j,'joint actual train receipt')
            need(a['cells'][f'n_{j}']['joint_training']==a['cells'][f'p_{j}']['joint_training'],'one shared model not duplicate')
            v=z['metrics'];need(set(v)=={'joint','separate','offset_RBF'},'three complete arms')
            for m in v.values():metric(m,240)
            b=v['offset_RBF'];q=old['cells'][k]['metrics']['original_separate'];compare(b,q)
            par=max(par,max(abs(b[k]-q[k])for k in (*END,'p95_Ioff_optimism','illustrative_linear_score')))
            # Raw extracted coordinate taxonomy: n key is exp(z2)=n−1, documented diagnostic only.
            for r in z['CP_raw_extracted_relative_diagnostic'].values():
                need(len(r)==7 and all(math.isfinite(t) and t>=0 for t in r.values()),'CP diagnostic finite')
            for name,c,d in [('joint_vs_separate','joint','separate'),('joint_vs_offset','joint','offset_RBF'),('separate_vs_offset','separate','offset_RBF')]:
                g=gate(v[c],v[d]);need(g==z['historical_gates'][name],'historical gate independent recount');hg[name]+=sum(g.values())
                if name in nh:
                    g=gate(v[c],v[d],False);need(g==z['noharm_gates'][name],'noharm gate independent recount');nh[name]+=sum(g.values())
    need(hg==a['historical_gates_pass'] and nh==a['nonharm_pass'] and a['historical_gate_total_per_comparison']==a['nonharm_total_per_comparison']==32,'all gate tallies')
    for gr,pols in [('all4','np'),('n2','n'),('p2','p')]:
        vv=a['groups'][gr]
        for arm in ('joint','separate','offset_RBF'):
            m=vv[arm];rr=[a['cells'][f'{p}_{j}']['metrics'][arm]for j in (0,1)for p in pols];metric(m,240*len(rr))
            for k in END[:3]:need(near(m[k],sum(r[k]for r in rr)/len(rr)),'fold mean pooling')
            for th,q in m['thresholds'].items():
                for k,x in q.items():need(x==sum(z['thresholds'][th][k]for z in rr),'threshold pooling')
            for name,x in m['compatibility']['negative_increment_rows'].items():need(x==sum(z['compatibility']['negative_increment_rows'][name]for z in rr),'physical count pooling')
            need(m['compatibility']['invalid']==sum(z['compatibility']['invalid']for z in rr),'invalid count pooling')
            need(near(m['compatibility']['same_bias_endpoint_max_abs_decades'],max(z['compatibility']['same_bias_endpoint_max_abs_decades']for z in rr)),'endpoint max pooling')
        gg={ref:{k:vv['joint'][k]<=.95*vv[ref][k]for k in END}for ref in ('separate','offset_RBF')}
        need(gg==a['material_pooled'][gr],'pooled materiality gates')
    need(a['research_gate']==(all(all(v.values())for v in a['material_pooled']['all4'].values())and hg['joint_vs_offset']==32 and hg['joint_vs_separate']==32)==False and a['adopted'] is False,'pilot HOLD')
    g=a['groups']['all4'];out={'scope':'Static TabM matched-capacity/update budget, source/aggregate and gate audit. Fold-specific contextual baseline cross-agent reconstructed cell metric parity (not historic archived per-cell parity). CP diagnostic coordinate n means n−1; curve gating unaffected. No fit/evaluator/hidden score.',
      'checks':N,'all_pass':True,'old_source_based_fold_baseline_reconstruction_cross_agent_max_abs_delta':par,
      'historical_gate_counts':hg,'noharm_counts':nh,'research_gate':False,
      'joint_relative_reduction_vs_tabm_separate_pct':{k:100*(1-g['joint'][k]/g['separate'][k])for k in END},
      'joint_error_multiple_of_offset_RBF':{k:g['joint'][k]/g['offset_RBF'][k]for k in END},
      'adopted':False,'official_score_verified':False,'no_new_auditor_fit':True}
    (H/'tabm_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
