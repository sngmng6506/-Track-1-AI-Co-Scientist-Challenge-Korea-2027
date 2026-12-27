"""Cached-only pairing audit; owner-private outputs, no simulation or score certificate."""
import math
from collections import defaultdict
import numpy as np
from src.portfolio_value import expected_best
import h9_cached_audit as H
require,num,count,boolean,fields=H.require,H.num,H.count,H.boolean,H.fields
FLAGS=('canonical_ledger_verified','policy_frozen_without_held','disjoint_tapes_verified','common_judge_verified','independent_risk_receipts','bitline_same_event_verified')
def opaque(x,where):
    require(isinstance(x,str) and bool(x.strip()) and x==x.strip(),where);return x
def uniq_ids(x,where):
    require(isinstance(x,list),where);z=[opaque(v,where)for v in x];require(len(z)==len(set(z)),where);return z
def decision_audit(payload):
    fields(payload,('task','judge','flags','selection_tapes','held_tapes','rows','policies'), 'payload')
    task=payload['task'];require(type(task)is int and task in (4,5),'task')
    judge=opaque(payload['judge'],'judge');fields(payload['flags'],FLAGS,'flags');fl={k:boolean(payload['flags'][k],k)for k in FLAGS}
    sel=uniq_ids(payload['selection_tapes'],'selection tape list');held=uniq_ids(payload['held_tapes'],'held tape list');require(held and not set(sel)&set(held),'selection and held tapes must be disjoint')
    known=set(sel+held);risk_phase_by_tape={};rows={};budget=[];require(isinstance(payload['rows'],list) and payload['rows'],'rows')
    for r in payload['rows']:
        fields(r,('design_id','family','prior_draws','other_draws','evals'),'design')
        key=opaque(r['design_id'],'design_id');require(key not in rows,'duplicate canonical design ID')
        fam=opaque(r['family'],'family');prior=r['prior_draws'];prior=None if prior is None else count(prior,'prior');local=count(r['other_draws'],'other');xd={}
        if task==5:fields(r,('area',),'task5 design')
        area=num(r['area'],'area',0) if task==5 else None
        if task==5:require(area>0,'area positive')
        require(isinstance(r['evals'],list),'evals')
        for e in r['evals']:
            fields(e,('tape','judge','draws','legal','metrics'),'eval')
            tape=opaque(e['tape'],'tape');require(tape in known and tape not in xd,'unknown/duplicate eval tape');require(e['judge']==judge,'common judge mismatch');n_draw=count(e['draws'],'evaluation draws',1);local+=n_draw
            legal=boolean(e['legal'],'legal');m=e['metrics'];bl=None
            if task==4:
                fields(m,('delay_p99_ps','leak_p99_na'),'logic metrics')
                d=num(m['delay_p99_ps'],'p99 delay',0);require(d>0,'delay positive');leak=num(m['leak_p99_na'],'p99 leak',0);passed=legal and leak<=3.;value=d
            else:
                fields(m,('rm_mean_mv','rm_sd_mv','wm_mean_mv','wm_sd_mv','read_median_ua'),'sram metrics')
                rm=num(m['rm_mean_mv'],'RM mean');rs=num(m['rm_sd_mv'],'RM sd',0);wm=num(m['wm_mean_mv'],'WM mean');ws=num(m['wm_sd_mv'],'WM sd',0);read=num(m['read_median_ua'],'read',0)
                passed=legal and rm>=6*rs and wm>=6*ws and read>=30.;value=area
                if 'bitline_z' in m and m['bitline_z'] is not None:bl=num(m['bitline_z'],'bitline z')
            xd[tape]={'pass':passed,'value':value,'bl':bl,'legal':legal,'leak':leak if task==4 else None,'draws':n_draw}
        rd={};risk_tapes=set();require(isinstance(r.get('risk_receipts',[]),list),'risk receipts')
        for rr in r.get('risk_receipts',[]):
            fields(rr,('phase','tape','draws','estimate'),'risk receipt');phase=rr['phase'];require(phase in ('selection','held') and phase not in rd,'duplicate/invalid risk phase')
            tape=opaque(rr['tape'],'risk tape');require(risk_phase_by_tape.setdefault(tape,phase)==phase,'risk tape reused across selection/held phases');require(tape not in known and tape not in risk_tapes,'risk tape overlaps selection/held or other risk tape for design');risk_tapes.add(tape);local+=count(rr['draws'],'risk draws',1);rd[phase]=num(rr['estimate'],'risk estimate',0,1)
        status='over_cap' if local>2000 or (prior is not None and prior+local>2000) else 'within_reported_cap' if prior is not None and fl['canonical_ledger_verified'] else 'unknown_lifetime'
        rows[key]={'family':fam,'evals':xd,'area':area,'risk':rd};budget.append(status)
    pol=payload['policies'];require(isinstance(pol,dict) and 'incumbent'in pol and 'proposal'in pol,'policies');pol={opaque(k,'policy'):uniq_ids(v,'portfolio IDs')for k,v in pol.items()}
    for v in pol.values():
        require(len(v)==5 and all(i in rows for i in v),'portfolio must contain exactly five known canonical designs');require(all(t in rows[i]['evals']for i in v for t in held),'missing held eval; never rerun')
    if task==4:
        rid=opaque(payload.get('reference_id'),'reference ID');require(rid in rows and all(t in rows[rid]['evals']for t in held),'missing cached same-tape reference');require(all(rows[rid]['evals'][t]['legal']for t in held),'illegal reference');ref={t:rows[rid]['evals'][t]['value']for t in held}
    else:
        ar=num(payload.get('reference_area'),'reference area',0);require(ar>0,'reference area positive');ref={t:ar for t in held}
    used={i for v in pol.values() for i in v}
    if task==4:used.add(rid)
    held_draw_counts=[]
    for t in held:
        ns={rows[i]['evals'][t]['draws'] for i in used};require(len(ns)==1,'paired held draw counts differ');held_draw_counts.append(next(iter(ns)))
    def measure(ids):
        pp=[];vv=[];best=[];anypass=[];risk=[];risk_lo=[];reserve=[]
        for t in held:
            ps=[rows[i]['evals'][t]['pass']for i in ids];vs=[max(0.,100*(1-rows[i]['evals'][t]['value']/ref[t]))for i in ids];g=max([v for v,p in zip(vs,ps)if p],default=0.);pa=any(ps)
            winners=[i for i,v,p in zip(ids,vs,ps)if p and v==g];rr=[rows[i]['risk'].get('held')for i in winners];risk.append(max(rr)if rr and all(x is not None for x in rr)else None);risk_lo.append(min(rr)if rr and all(x is not None for x in rr)else None)
            reserve.append(any(p and rows[i]['evals'][t]['bl']is not None and rows[i]['evals'][t]['bl']>=5.3 and rows[i]['risk'].get('held')is not None and 0<rows[i]['risk']['held']<=1e-6 for i,p in zip(ids,ps)))
            pp.append(ps);vv.append(vs);best.append(g);anypass.append(pa)
        avg,coverage=expected_best(np.array(vv),np.array(pp,bool))if ids else (0.,0.)
        require(math.isclose(avg,sum(best)/len(best),abs_tol=1e-10) and math.isclose(coverage,sum(anypass)/len(held),abs_tol=1e-12),'portfolio arithmetic mismatch')
        return {'best_by_held':best,'any_pass_by_held':anypass,'mean_best':avg,'worst_best':min(best),'any_pass_fraction':coverage,'winner_risk_estimate_by_held':risk,'winner_risk_estimate_lower_by_held':risk_lo,'mean_winner_risk_estimate':sum(risk)/len(risk)if all(x is not None for x in risk)else None,'mean_winner_risk_estimate_lower':sum(risk_lo)/len(risk_lo)if all(x is not None for x in risk_lo)else None,'low_risk_alternative_by_held':reserve}
    results={}
    for name,ids in pol.items():
        a=measure(ids);drop=[measure([i for i in ids if rows[i]['family']!=fam]) for fam in {rows[i]['family']for i in ids}]
        a['worst_family_drop_min_best']=min(x['worst_best']for x in drop);a['worst_family_drop_any_pass']=min(x['any_pass_fraction']for x in drop);a['worst_family_drop_best_by_held']=[min(x['best_by_held'][j]for x in drop)for j in range(len(held))];a['all_family_drops_have_pass_by_held']=[all(x['any_pass_by_held'][j]for x in drop)for j in range(len(held))];results[name]=a
    a,b=results['proposal'],results['incumbent'];d=[u-v for u,v in zip(a['best_by_held'],b['best_by_held'])];robust=len(held)>=2 and all(fl[k]for k in FLAGS[:4])and all(x=='within_reported_cap'for x in budget)
    family_coverage=all(not y or x for x,y in zip(a['all_family_drops_have_pass_by_held'],b['all_family_drops_have_pass_by_held'])) and a['worst_family_drop_any_pass']>=b['worst_family_drop_any_pass']
    family_deltas=[x-y for x,y in zip(a['worst_family_drop_best_by_held'],b['worst_family_drop_best_by_held'])]
    nonloss=family_coverage and min(family_deltas)>=-1e-12 and all(not y or x for x,y in zip(a['any_pass_by_held'],b['any_pass_by_held'])) and a['worst_family_drop_any_pass']>=b['worst_family_drop_any_pass'] and a['worst_family_drop_min_best']>=b['worst_family_drop_min_best']
    score=robust and nonloss and (min(d)>=.30-1e-12 if task==4 else min(d)>=-1e-12 and sum(d)/len(d)>=.25-1e-12)
    riskok=robust and fl['independent_risk_receipts']and fl['bitline_same_event_verified']and task==5;ra,rb=a['mean_winner_risk_estimate'],b['mean_winner_risk_estimate_lower'];ratio=rb/ra if ra is not None and ra>0 and rb is not None else None
    if ratio is not None and not math.isfinite(ratio):ratio=None
    reserve=riskok and nonloss and min(d)>=-1e-12 and all(a['low_risk_alternative_by_held']);impact=reserve and (any(x and not y for x,y in zip(a['any_pass_by_held'],b['any_pass_by_held'])) or ratio is not None and ratio>1)
    trade=riskok and family_coverage and min(family_deltas)>=-.25-1e-12 and all(a['any_pass_by_held'])and all(b['any_pass_by_held'])and ratio is not None and ratio>=10 and min(d)>=-.25-1e-12
    return {'scope':'OWNER_PRIVATE cached model-conditioned improvement objective; no official score/yield/certification','budget_counts':{k:budget.count(k)for k in ('over_cap','within_reported_cap','unknown_lifetime')},'held_scenarios':len(held),'held_draw_counts':held_draw_counts,'robust_gate_prerequisites_attested':robust,'policies':results,'paired_proposal_minus_incumbent':d,'score_gain_gate':bool(score),'reserve_availability_gate':bool(reserve),'reserve_decision_impact_gate':bool(impact),'ratio_incumbent_to_proposal_mean_winner_risk_point_estimate':ratio,'ratio_tie_policy':'incumbent minimum divided by proposal maximum; conservative tie bound','risk_tradeoff_point_estimate_gate':bool(trade)}
def bitline_audit(payload,alpha=.05):
    alpha=num(alpha,'alpha',0,1);require(0<alpha<1,'alpha')
    fields(payload,('flags','bitline_flags','calibration_receipt_id','held_receipt_id','rows'),'payload');require(opaque(payload['calibration_receipt_id'],'calibration ID')!=opaque(payload['held_receipt_id'],'held ID'),'same calibration and holdout')
    fields(payload['flags'],H.FLAGS,'flags');fl={k:boolean(payload['flags'][k],k)for k in H.FLAGS};bf=('correction_frozen_disjoint','same_event_sign_checks_complete','bitline_moments_independent_direct')
    fields(payload['bitline_flags'],bf,'bitline flags');flags={k:boolean(payload['bitline_flags'][k],k)for k in bf};require(isinstance(payload['rows'],list) and bool(payload['rows']),'rows');seen=set();groups=defaultdict(list);processed=[]
    for i,row in enumerate(payload['rows']):
        r=H.validate_row(row,i,seen,fl);m=row.get('bitline');fields(m,('mean_mv','sd_mv','sign_checks','sign_mismatches'),'bitline moments')
        mu=num(m['mean_mv'],'BL mean');sd=num(m['sd_mv'],'BL sd',0);require(sd>0,'BL sd positive');z=num(mu/sd,'BL z');nc=count(m['sign_checks'],'sign checks',r['nd'],r['nd']+r['ni']+row['other_draws']);k=count(m['sign_mismatches'],'sign mismatches',0,nc)
        v=(r,.5*math.erfc(z/math.sqrt(2)),.5*math.erfc((z-.3)/math.sqrt(2)),k);processed.append(v)
        if r['pass']:groups[('all','all')].append(v);groups[(r['cohort'],r['band'])].append(v)
    trusted=all(fl[k]for k in H.DIRECT_FLAGS)and all(flags.values())and all(v[0]['budget']=='reported_within_cap'for v in processed)and not any(v[3]for v in processed);out=[]
    for (cohort,band),g in sorted(groups.items()):
        n=sum(v[0]['nd']for v in g);k=sum(v[0]['dc']['wm']for v in g);official=math.fsum(v[0]['nd']*v[0]['g']['wm']for v in g);bl=math.fsum(v[0]['nd']*v[1]for v in g);corrected=math.fsum(v[0]['nd']*v[2]for v in g);is_exp=math.fsum(v[0]['nd']*v[0]['is_pairs']['wm'][0]/v[0]['ni']for v in g);ci=H.count_interval(k,n,alpha,len(groups))if trusted else None
        ratio=k/corrected if corrected>0 else None
        if ratio is not None and not math.isfinite(ratio):ratio=None
        score=lambda p:abs(math.log(k/p))if k>0 and p>0 else math.inf;supported=k>=100
        gate=trusted and supported and ratio is not None and .8<=ratio<=1.25 and ci[0]<=corrected<=ci[1] and score(corrected)<=min(score(official),score(bl))
        out.append({'cohort':cohort,'band':band,'cells':len(g),'direct_draws':n,'direct_wm_failures':k,'official_gaussian_expected':official,'bitline_uncorrected_expected':bl,'bitline_corrected_expected':corrected,'IS_expected':is_exp if all(fl[k]for k in H.IS_FLAGS)else None,'IS_expected_raw':is_exp,'ratio_direct_to_corrected':ratio,'conditional_pooled_count_interval':ci,'supported':supported,'calibration_gate':bool(gate)})
    allg=next((x for x in out if (x['cohort'],x['band'])==('all','all')),None)
    return {'scope':'OWNER_PRIVATE modeled passing cells, fixed BL z−.3 calibration diagnostic, no certification','sign_mismatches':sum(v[3]for v in processed),'trusted_attested':bool(trusted),'groups':out,'gate':bool(allg and allg['calibration_gate'] and all(x['calibration_gate']for x in out if x['supported']))}
