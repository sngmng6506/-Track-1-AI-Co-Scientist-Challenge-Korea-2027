"""Owner-private, fail-closed fixed H11 220x200 shelf evaluator. No simulator or network."""
import argparse,hashlib,json,sys
from decimal import Decimal,localcontext
from pathlib import Path

GROUPS=220;PER_GROUP=200;CAP=2000;Z=Decimal('5.1');LOSS_PP=Decimal('.25');RATIO=Decimal(10)
MF='h11-original-group-manifest-v1';SF='h11-selection-v1';LF='h11-frozen-choices-v1';HF='h11-held-receipts-v1'
SELECT_FLAGS=('original_manifest_verified','canonical_design_ids_verified','selection_frozen_without_held','unrounded_selection_moments_verified','common_selection_judge_verified','reference_area_verified','bitline_same_failure_event_verified')
HELD_FLAGS=('held_independent_of_selection_verified','common_judge_event_verified','common_proposal_protocol_verified','risk_estimator_validity_verified','simultaneous_bounds_valid_for_all_selected_verified','complete_cumulative_ledger_verified','canonical_design_ids_verified')
class ContractError(ValueError):pass

def need(v,msg):
    if not bool(v):raise ContractError(msg)
def fields(o,ks,msg):need(isinstance(o,dict)and set(o)==set(ks),msg)
def ident(x,msg):need(isinstance(x,str)and 0<len(x)<=256 and x.strip()==x,msg);return x
def digest(x,msg):need(isinstance(x,str)and len(x)==64 and all(c in '0123456789abcdef' for c in x),msg);return x
def count(x,msg,lo=0):need(type(x)is int and lo<=x<=10**15,msg);return x
def number(x,msg,lo=None,hi=None):
    need(type(x) in (int,Decimal,float),msg);d=Decimal(str(x));need(d.is_finite()and len(d.as_tuple().digits)<=50 and abs(d.adjusted())<=100,msg)
    need((lo is None or d>=lo)and(hi is None or d<=hi),msg);return d
def flags(x,ks,msg):
    fields(x,ks,msg);need(all(type(v)is bool for v in x.values()),msg);return all(x.values())
def rows(x,msg):need(isinstance(x,list),msg);return x
def uniq(xs,msg):need(len(xs)==len(set(xs)),msg)
def pairs(xs):
    z={}
    for k,v in xs:need(k not in z,'duplicate JSON key');z[k]=v
    return z
def bad_constant(_):raise ContractError('non-finite JSON number')
def decode(raw):return json.loads(raw,parse_float=Decimal,parse_constant=bad_constant,object_pairs_hook=pairs)
def load(path):
    raw=Path(path).read_bytes();return decode(raw),hashlib.sha256(raw).hexdigest()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def dump(o):return (json.dumps(o,allow_nan=False,indent=2,sort_keys=True)+'\n').encode()
def numout(d):return float(d)if d is not None else None
def quantiles(values):
    # Fixed linear interpolation on sorted Decimal values, descriptive only.
    if not values:return None
    v=sorted(values);out={}
    for name,p in (('p10',Decimal('.1')),('median',Decimal('.5')),('p90',Decimal('.9'))):
        x=Decimal(len(v)-1)*p;i=int(x);w=x-i
        out[name]=numout(v[i]if i+1==len(v)else (1-w)*v[i]+w*v[i+1])
    return out

def manifest_check(m):
    fields(m,('schema','original_source_receipt_id','original_source_sha256','groups'),'manifest fields');need(m['schema']==MF,'manifest schema')
    ident(m['original_source_receipt_id'],'source receipt');digest(m['original_source_sha256'],'source digest')
    gg={};need(len(rows(m['groups'],'manifest groups'))==GROUPS,'exact 220 groups required')
    for g in m['groups']:
        fields(g,('group_id','design_ids'),'manifest group');gid=ident(g['group_id'],'group ID');need(gid not in gg,'duplicate group')
        ids=[ident(x,'canonical design ID')for x in rows(g['design_ids'],'group memberships')];need(len(ids)==PER_GROUP,'exact 200 original memberships per group');uniq(ids,'duplicate design within group');gg[gid]=tuple(ids)
    return gg

def freeze_selection(m,mh,s,sh):
    """Selection-only inputs. Finite-decimal exact gate checks, no held data argument."""
    with localcontext() as ctx:
        ctx.prec=400
        gg=manifest_check(m);allids={i for v in gg.values()for i in v};digest(mh,'manifest hash');digest(sh,'selection hash')
        fields(s,('schema','manifest_sha256','judge_id','failure_event_id','reference_area','flags','designs'),'selection fields');need(s['schema']==SF and s['manifest_sha256']==mh,'selection manifest binding');judge=ident(s['judge_id'],'selection judge');event=ident(s['failure_event_id'],'selection failure event');ref=number(s['reference_area'],'reference area',Decimal('1e-100'));attested=flags(s['flags'],SELECT_FLAGS,'selection flags')
        rr={};receipts=[];tapes=set()
        for r in rows(s['designs'],'selection designs'):
            fields(r,('design_id','area','legal','rm_mean_mv','rm_sd_mv','wm_mean_mv','wm_sd_mv','read_median_ua','bitline_mean_mv','bitline_sd_mv','selection_receipt_id','selection_tape_id','selection_draws'),'selection design fields')
            i=ident(r['design_id'],'canonical design ID');need(i not in rr,'duplicate canonical design record');area=number(r['area'],'area',Decimal('1e-100'));need(type(r['legal'])is bool,'legal flag')
            rm=number(r['rm_mean_mv'],'RM mean');rs=number(r['rm_sd_mv'],'RM SD',Decimal('1e-100'));wm=number(r['wm_mean_mv'],'WM mean');ws=number(r['wm_sd_mv'],'WM SD',Decimal('1e-100'));read=number(r['read_median_ua'],'read current',0);bl=number(r['bitline_mean_mv'],'BL mean');bs=number(r['bitline_sd_mv'],'BL SD',Decimal('1e-100'))
            passed=r['legal'] and rm>=6*rs and wm>=6*ws and read>=30
            # Compare moments directly; no rounded z, no clipping, no numerical tolerance.
            eligible=passed and bl>=Z*bs;sid=ident(r['selection_receipt_id'],'selection receipt');t=ident(r['selection_tape_id'],'selection tape');nd=count(r['selection_draws'],'selection draws',1);receipts.append(sid);tapes.add(t);rr[i]={'area':area,'pass':passed,'eligible':eligible,'receipt':sid,'tape':t,'draws':nd}
        uniq(receipts,'duplicate selection receipt');need(set(rr)==allids,'selection design records must exactly cover original manifest union')
        choices=[];missing_b=missing_p=tie_b=tie_p=same=nonpassing=0
        for g,ids in sorted(gg.items()):
            b=[i for i in ids if rr[i]['pass']];p=[i for i in ids if rr[i]['eligible']];nonpassing+=len(ids)-len(b)
            pick=lambda a:min(a,key=lambda i:(rr[i]['area'],i))if a else None
            bi=pick(b);pi=pick(p);missing_b+=bi is None;missing_p+=pi is None
            if bi is not None:tie_b+=sum(rr[i]['area']==rr[bi]['area']for i in b)>1
            if pi is not None:tie_p+=sum(rr[i]['area']==rr[pi]['area']for i in p)>1
            same+=bi is not None and pi==bi;choices.append({'group_id':g,'incumbent':bi,'proposal':pi,'official_pass_count':len(b),'eligible_count':len(p)})
        # H11 is stated to contain 200 qualifying members/group. An inconsistency is not silently repaired.
        over=sum(r['draws']>CAP for r in rr.values());ready=bool(attested and not(missing_b or missing_p or nonpassing or over))
        lock={'schema':LF,'scope':'OWNER_PRIVATE selection lock; contains canonical IDs, not publication-safe','manifest_sha256':mh,'selection_sha256':sh,'judge_id':judge,'failure_event_id':event,'cutoff_z':'5.1','tie_rule':'min exact area, then canonical design ID lexicographic; never held risk','choices':choices,'summary':{'groups':GROUPS,'memberships':GROUPS*PER_GROUP,'unique_designs':len(rr),'missing_incumbent_groups':missing_b,'missing_eligible_groups':missing_p,'original_nonpassing_memberships':nonpassing,'incumbent_area_tie_groups':tie_b,'proposal_area_tie_groups':tie_p,'same_choice_groups':same,'selection_draws_over_cap_designs':over,'selection_attestations_all_true':attested,'ready_for_held':ready}}
        return lock,rr,ref,tapes,set(receipts)

def evaluate(m,mh,s,sh,lock,lh,held_loader):
    """Recompute selection lock first. Call held_loader only after ready and fixed choices."""
    with localcontext() as ctx:
        ctx.prec=400
        fresh,rr,ref,stapes,sreceipts=freeze_selection(m,mh,s,sh);need(lock==fresh,'frozen choice lock mismatch');digest(lh,'choice hash')
        summary=fresh['summary'];out={'scope':'OWNER_PRIVATE original grouped H11 cache diagnostic; no physical yield, certification, official score or model efficacy claim','selection':summary,'absolute_single_frontier_diagnostic':'NOT_EVALUATED: distinct exact original single-design 4.5σ frontier shelf receipt required; 3.62% and 8.1e-7 not grouped targets','new_MC':0,'adopted':False}
        if not summary['ready_for_held']:
            out.update(status='HOLD_SELECTION',held_receipts_read=False,paired=None);return out
        # Crucial phase boundary. No held data parsed before frozen choices are recomputed and pass scope checks.
        h=held_loader();used={x[k]for x in fresh['choices']for k in ('incumbent','proposal')};need(None not in used,'missing frozen choices')
        fields(h,('schema','selection_lock_sha256','judge_id','failure_event_id','proposal_protocol_id','uncertainty_protocol_id','simultaneous_confidence_level','flags','risk_receipts','ledger'),'held fields')
        need(h['schema']==HF and h['selection_lock_sha256']==lh,'held lock binding');need(h['judge_id']==fresh['judge_id']and h['failure_event_id']==fresh['failure_event_id'],'held judge/event mismatch');prop=ident(h['proposal_protocol_id'],'proposal protocol');unc=ident(h['uncertainty_protocol_id'],'uncertainty protocol');conf=number(h['simultaneous_confidence_level'],'simultaneous confidence',Decimal('.95'),1);need(conf<1,'confidence must be <1');attested=flags(h['flags'],HELD_FLAGS,'held flags')
        risk={};rids=set()
        for r in rows(h['risk_receipts'],'held risk receipts'):
            fields(r,('design_id','phase','risk_receipt_id','tape_ids','draws','judge_id','failure_event_id','proposal_protocol_id','uncertainty_protocol_id','estimate','lower','upper'),'risk receipt fields');i=ident(r['design_id'],'risk design');need(i in used and i not in risk,'held receipts must match frozen chosen union exactly');need(r['phase']=='held'and r['judge_id']==fresh['judge_id']and r['failure_event_id']==fresh['failure_event_id']and r['proposal_protocol_id']==prop and r['uncertainty_protocol_id']==unc,'risk receipt phase/judge/event/proposal/uncertainty mismatch')
            ri=ident(r['risk_receipt_id'],'held risk receipt');need(ri not in rids and ri not in sreceipts,'duplicate or selection risk receipt');rids.add(ri);t=[ident(x,'held tape')for x in rows(r['tape_ids'],'held tapes')];need(bool(t),'missing held tape');uniq(t,'duplicate tape within receipt');need(not(set(t)&stapes),'held/selection tapes overlap');nd=count(r['draws'],'held draws',1);need(len(t)<=nd,'more held tapes than charged draws')
            e=number(r['estimate'],'held risk estimate',0,1);lo=number(r['lower'],'held risk lower',0,1);hi=number(r['upper'],'held risk upper',0,1);need(lo<=e<=hi and hi>0,'risk interval invalid or zero upper not supported');risk[i]={'e':e,'lo':lo,'hi':hi,'ri':ri,'draws':nd}
        need(set(risk)==used,'missing held receipt for frozen selected design')
        ledger={};over=unknown=0
        for r in rows(h['ledger'],'lifetime ledger'):
            fields(r,('design_id','selection_receipt_id','held_risk_receipt_id','prior_draws','selection_draws','held_draws','other_draws','total_draws'),'ledger fields');i=ident(r['design_id'],'ledger design');need(i in rr and i not in ledger,'ledger unknown/duplicate design');need(r['selection_receipt_id']==rr[i]['receipt'],'ledger selection receipt mismatch')
            expect=risk.get(i);need(r['held_risk_receipt_id']==(expect['ri']if expect else None),'ledger held risk receipt mismatch');sn=count(r['selection_draws'],'ledger selection draws',1);hn=count(r['held_draws'],'ledger held draws');on=count(r['other_draws'],'ledger other draws');need(sn==rr[i]['draws']and hn==(expect['draws']if expect else 0),'ledger draw charge mismatch')
            pn=r['prior_draws'];tot=r['total_draws'];base=sn+hn+on
            if pn is None:
                need(tot is None,'unknown prior cannot have exact total');unknown+=1;over+=base>CAP
            else:
                pn=count(pn,'ledger prior draws');tn=count(tot,'ledger total draws');need(tn==base+pn,'ledger arithmetic mismatch');over+=tn>CAP
            ledger[i]=True
        need(set(ledger)==set(rr),'complete lifetime ledger for entire original shelf required')
        out.update(held_receipts_read=True,held_receipt_designs=len(risk),budget={'ledger_designs':len(ledger),'unknown_lifetime':unknown,'reported_over_cap':over,'complete_ledger_attested':h['flags']['complete_cumulative_ledger_verified']},held_attestations_all_true=attested)
        if not attested or over or unknown:
            out.update(status='HOLD_RECEIPTS_OR_BUDGET',paired=None);return out
        n=Decimal(GROUPS);be=pe=blo=phi=Decimal(0);max_loss=Decimal(0);lossnum=Decimal(0);ba=pa=Decimal(0);good_area=good_risk=good_both=interval_both=zero_point=0;worse=0;loss_values=[];ratio_values=[]
        for x in fresh['choices']:
            b,p=x['incumbent'],x['proposal'];bv,pv=rr[b]['area'],rr[p]['area'];delta=100*(pv-bv);need(delta>=0,'incumbent must minimize area');lossnum+=delta;max_loss=max(max_loss,delta);ba+=100*(ref-bv);pa+=100*(ref-pv);br,pr=risk[b],risk[p];be+=br['e'];pe+=pr['e'];blo+=br['lo'];phi+=pr['hi'];ar=delta<=LOSS_PP*ref;rg=pr['e']>0 and br['e']>0 and br['e']>=RATIO*pr['e'];ig=br['lo']>=RATIO*pr['hi'];good_area+=ar;good_risk+=rg;good_both+=ar and rg;interval_both+=ar and ig;zero_point+=pr['e']==0 or br['e']==0;worse+=pr['e']>br['e'];loss_values.append(delta/ref)
            if pr['e']>0 and br['e']>0:ratio_values.append(br['e']/pr['e'])
        avg_area_ok=lossnum<=LOSS_PP*n*ref;point_ratio_ok=pe>0 and be>0 and be>=RATIO*pe;interval_ratio_ok=blo>=RATIO*phi;need(phi>0,'positive joint upper mean')
        out.update(status='COMPLETE_ATTESTED_MODEL_DIAGNOSTIC',paired={'groups':GROUPS,'incumbent_mean_area_saving_pct':numout(ba/(n*ref)),'proposal_mean_area_saving_pct':numout(pa/(n*ref)),'mean_area_loss_pp':numout(lossnum/(n*ref)),'max_area_loss_pp':numout(max_loss/ref),'per_group_area_loss_pp_quantiles':quantiles(loss_values),'positive_per_group_point_risk_ratio_quantiles':quantiles(ratio_values),'positive_per_group_point_risk_ratio_count':len(ratio_values),'zero_or_undefined_per_group_point_ratio_excluded_count':GROUPS-len(ratio_values),'mean_incumbent_risk_point':numout(be/n),'mean_proposal_risk_point':numout(pe/n),'incumbent_to_proposal_mean_risk_point_ratio':numout(be/pe)if pe>0 and be>0 else None,'mean_incumbent_risk_simultaneous_lower':numout(blo/n),'mean_proposal_risk_simultaneous_upper':numout(phi/n),'conservative_mean_ratio_lower':numout(blo/phi),'simultaneous_interval_confidence_attested':numout(conf),'group_area_at_most_025pp_count':good_area,'group_point_ratio_at_least10_count':good_risk,'group_joint_point_target_count':good_both,'group_joint_point_target_fraction':good_both/GROUPS,'group_joint_interval_supported_count':interval_both,'group_joint_interval_supported_fraction':interval_both/GROUPS,'group_zero_risk_point_count':zero_point,'group_proposal_point_risk_worse_count':worse,'paired_mean_point_target':bool(avg_area_ok and point_ratio_ok),'paired_mean_simultaneous_interval_supported_target':bool(avg_area_ok and interval_ratio_ok),'point_target_not_efficacy':True,'bounds_are_receipt_attested_only':True,'group_memberships_not_assumed_independent':True})
        return out

def main(argv=None):
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True);f=sub.add_parser('freeze');f.add_argument('manifest');f.add_argument('selection');f.add_argument('lock');e=sub.add_parser('evaluate');e.add_argument('manifest');e.add_argument('selection');e.add_argument('lock');e.add_argument('held');a=ap.parse_args(argv)
    try:
        m,mh=load(a.manifest);s,sh=load(a.selection)
        if a.command=='freeze':
            lock,*_=freeze_selection(m,mh,s,sh)
            with Path(a.lock).open('xb')as fp:fp.write(dump(lock))
            print(json.dumps({'scope':'OWNER_PRIVATE selection only','summary':lock['summary']},allow_nan=False));return 0 if lock['summary']['ready_for_held']else 3
        lock,lh=load(a.lock);out=evaluate(m,mh,s,sh,lock,lh,lambda:load(a.held)[0]);print(json.dumps(out,allow_nan=False));return 0 if out['status']=='COMPLETE_ATTESTED_MODEL_DIAGNOSTIC'else 3
    except (ContractError,ValueError,ArithmeticError,OSError,TypeError,KeyError)as err:
        # Never echo raw record identifiers, paths or malformed content.
        msg=str(err)if isinstance(err,ContractError)else 'file, type, numeric or JSON contract failure'
        print(json.dumps({'scope':'OWNER_PRIVATE','status':'HOLD_INVALID_OR_MISSING_RECEIPT','error':msg,'new_MC':0}),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
