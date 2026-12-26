"""Static depth-midrank weighting receipt audit. No model evaluation/training."""
from pathlib import Path
import json,math,statistics
import verify_scale_newhash as v
P=v.P;OUT=v.OUT
def midrank_weights(depth):
    # Independent tied-midrank implementation using sorted values and tie groups.
    n=len(depth);xs=sorted(depth);r=[];j=0
    while j<n:
        k=j+1
        while k<n and xs[k]==xs[j]:k+=1
        average_rank=(j+1+k)/2
        q=(average_rank-.5)/n
        r.extend([1+2*abs(2*q-1)]*(k-j));j=k
    m=statistics.mean(r);return [x/m for x in r]
def main():
    v.count=0;d=P/'wac_tabm_depth_weights_20261226';a=v.atomic(d,8)
    old=v.load(P/'wac_offset_transfer'/'aggregate.json')
    strong=v.load(P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json')
    pre=v.load(P/'wac_tabm_total_scale_ablation_20261226'/'aggregate.json')
    src=(d/'audit.py').read_text()
    for tok in ("rankdata(wt,method='average')","qt=(ranks-.5)/len(wt)","raw=1.+2.*abs(2.*qt-1.)","weights=raw/raw.mean() if weighted else np.ones(len(wt))","reduction='none').mean(dim=(1,2))*sample_weight[ii]).mean()","else:l=torch.nn.functional.smooth_l1_loss(u,ey,beta=.5)","seed=2026122611450+1000*pi+100*vi+2000","seed,cfg,[ep],store,weighted","held_truth=truth(te)","sc=np.full_like(sc,np.sqrt(np.mean(sc**2)))"):
        v.need(tok in src,'prelocked source')
    R=v.data();cp=ab=lo=0;max_replay=0.;minw=math.inf;maxw=0.
    for name,b in a['cells'].items():
        p,lab=name.split('_',1);h=v.oldmask(R[p],p,lab);v.splitcheck(R[p],h,b['train'],b['held'])
        train=[w for i,_,w in R[p] if i not in h];weights=midrank_weights(train)
        v.need(len(weights)==640,'640 train ranks')
        di=b['diagnostics'];du,dw=di['unweighted'],di['depth_weighted'];v.diag(du);v.diag(dw)
        v.need(b['seed']==2026122611450+1000*'np'.index(p)+100*v.PANELS.index(lab)+2000 and b['config']==v.CFG and b['epoch']==256,'locked matching seed')
        prev=pre['cells'][name];sd=du['target_sd'];v.need(sd==dw['target_sd']==prev['diagnostics']['shared_RMS']['target_sd'] and len(sd)==3 and all(math.isfinite(q) and q>0 for q in sd),'paired/prior SD')
        rms=math.sqrt(statistics.mean(x*x for x in sd));v.need(len(dw['applied_scale'])==3 and du['applied_scale']==dw['applied_scale']==prev['diagnostics']['shared_RMS']['applied_scale'],'paired/prior scale')
        for x in du['applied_scale']:v.close(x,rms,'RMS formula')
        for k,x in [('weight_min',min(weights)),('weight_max',max(weights)),('weight_mean',statistics.mean(weights))]:
            v.close(du[k],1.,'unweighted exact')
            v.close(dw[k],x,'independent midrank weight receipt')
        minw=min(minw,min(weights));maxw=max(maxw,max(weights))
        v.need(all(w>0 and w<3 for w in weights),'bounded positive weights')
        for arm in ('restricted','unweighted','depth_weighted'):v.valid(b[arm],v.ALL)
        v.valid(b['direct_RBF'],v.END)
        for k in v.ALL:
            v.close(b['restricted'][k],old['cells'][name]['metrics']['restricted_offset'][k],'restricted old archive')
            v.close(b['unweighted'][k],prev['shared_RMS'][k],'prior common RMS replay')
            max_replay=max(max_replay,abs(b['unweighted'][k]-prev['shared_RMS'][k]))
        for k,m in zip(v.END,('Ion_MARE','Ioff_log_MAE')):v.close(b['direct_RBF'][k],strong['cells'][name]['endpoint']['direct_RBF'][m],'direct old archive')
        v.need(b['parity']['unweighted']<=1e-13 and b['parity']['restricted']<=1e-13 and b['parity']['direct_RBF']<=1e-10,'replay parity bound')
        g={f'vs_restricted_{k}':b['depth_weighted'][k]<=1.05*b['restricted'][k] for k in v.ALL}
        g.update({f'vs_direct_RBF_{k}':b['depth_weighted'][k]<=1.05*b['direct_RBF'][k] for k in v.END})
        abg={k:b['depth_weighted'][k]<=1.05*b['unweighted'][k] for k in v.ALL}
        v.need(g==b['no_harm_gates'] and abg==b['weight_no_harm'],'cell gates');cp+=sum(g.values());ab+=sum(abg.values())
        if lab=='low':lo+=sum(g.values())
    groups={'all8':list(a['cells']),'depth4':[n for n in a['cells'] if n.endswith(('_low','_high'))],'hash4':[n for n in a['cells'] if n.endswith(('_random','_random_new'))],'low2':[n for n in a['cells'] if n.endswith('_low')],'high2':[n for n in a['cells'] if n.endswith('_high')]}
    means=v.means_check(a,groups,('restricted','direct_RBF','unweighted','depth_weighted'))
    ag={}
    for gr,m in means.items():
        g={f'{b}_{k}':m['depth_weighted'][k]<=.95*m[b][k] for b in ('restricted','direct_RBF') for k in v.END}
        h={'ion_improve10':m['depth_weighted']['ion_mare']<=.90*m['unweighted']['ion_mare'],'ioff_nonharm5':m['depth_weighted']['ioff_log_mae']<=1.05*m['unweighted']['ioff_log_mae']}
        v.need(g==a['diagnostic_group_gates'][gr] and h==a['weight_ablation_gates'][gr],'group gates')
        ag[gr]=h
        if gr=='all8':v.need(g==a['gates_all8'],'mandatory pooled')
    v.need(cp==a['cell_no_harm_pass'] and a['cell_no_harm_total']==72 and ab==a['weight_no_harm_pass'] and a['weight_no_harm_total']==56 and lo==a['low_depth_strong_no_harm_pass'] and a['low_depth_strong_no_harm_total']==18,'count gates')
    v.need(a['research_gate']==(cp==72 and all(a['gates_all8'].values())) and a['weight_relevance_gate']==(ag['depth4']['ion_improve10'] and ag['all8']['ioff_nonharm5'] and ab==56 and lo==18),'final gates')
    out={'scope':'Static tied-midrank weights reconstructed from input-only train depths, no repeated model eval; source, matched prior replay, parity and gate arithmetic.',
         'checks_passed':v.count,'max_prior_unweighted_replay_difference':max_replay,'global_weight_min':minw,'global_weight_max':maxw,'cell_noharm':cp,'matched_noharm':ab,'low_depth_strong_noharm':lo,'pooled_pass':sum(a['gates_all8'].values()),'research_gate':a['research_gate'],'relevance_gate':a['weight_relevance_gate']}
    (OUT/'depth_weight_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
