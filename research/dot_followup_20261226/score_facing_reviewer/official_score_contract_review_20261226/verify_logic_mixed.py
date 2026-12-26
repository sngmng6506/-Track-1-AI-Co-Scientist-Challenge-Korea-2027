"""Static archived and fresh Task4 mixed portfolio/CSV audit. No model/helper calls."""
from pathlib import Path
import json,csv,math,statistics,hashlib,stat
import numpy as np
P=Path('track1_private').resolve();D=P/'logic_reviewer_mixed_portfolio_20261226';Q=D/'receipt';OUT=Path(__file__).resolve().parent
HJ=P/'logic_p99_headroom_ladder_20261226';HK=P/'logic_raw_portfolio_20261226';CROSS=P/'logic_cross_family_handoff_20261226'
KEYS=('Lg','Tsh','Tis','Tsp','ksp','logN','Wn','Wp')
MODES=('B_RBF','offset_RBF');FACTORS={'raw':1.,'F1_hypothetical':1.13*1.08,'F2_hypothetical':1/(.87*.92)}
N=2000;count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def close(a,b,m):need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),m)
def compare(a,b):
    if isinstance(a,dict):need(set(a)==set(b),'summary fields');[compare(a[k],v) for k,v in b.items()]
    elif isinstance(a,list):need(len(a)==len(b),'summary length');[compare(x,y)for x,y in zip(a,b)]
    elif isinstance(a,(str,bool)) or a is None:need(a==b,'summary flag')
    else:close(a,b,'summary arithmetic')
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def npz(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def support(x,spec):
    G=spec['variation']['global_die_to_die_sigma'];b=spec['bounds'];d=dict(zip(KEYS,map(float,x)));p=1.
    cdf=lambda z:.5*math.erfc(-z/math.sqrt(2))
    for k in ('Lg','Tsh','Tis','W'):
        lo,hi=b[k]
        if k=='W':lo-=min(d['Wn'],d['Wp']);hi-=max(d['Wn'],d['Wp'])
        else:lo-=d[k];hi-=d[k]
        p*=cdf(hi/G[k+'_nm'])-cdf(lo/G[k+'_nm'])
    return 1-p
def legal(x,v,spec):
    d=dict(zip(KEYS,map(float,x)));d['Vth0']=float(v)
    need(all(spec['bounds']['W' if k in ('Wn','Wp') else k][0]<=a<=spec['bounds']['W' if k in ('Wn','Wp') else k][1] for k,a in d.items()),'nominal input bounds')
    need(spec['irds']['CPP_nm']-d['Lg']-2*d['Tsp']-2>=spec['process_rules']['min_contact_length_nm'],'nominal contact')
def collect(obj,s):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k in ('tape','tape_sha256') and isinstance(v,str) and len(v)==64:s.add(v)
            else:collect(v,s)
    elif isinstance(obj,list):
        for v in obj:collect(v,s)
def old_measure(leak,delay,ref):
    G=[100*(1-d/r) for d,r in zip(delay,ref)]
    return [sum(x*m<=3 for x in leak)for m in FACTORS.values()],min(G)
def scen(G,L,m):
    # independent loops: dimensions model, tape, candidate, common candidate across carriers.
    ok=[[[L[i][t][k]*m<=3 for k in range(5)] for t in range(4)] for i in range(2)]
    joint=[[ok[0][t][k] and ok[1][t][k] for k in range(5)]for t in range(4)]
    gm=[[min(G[i][t][k] for i in range(2))for k in range(5)]for t in range(4)]
    def calc(ok,g):
        coverage=0;best=[];idx=[];anchors=[];pair=[];wins=0;rescue=0
        for t in range(4):
            avail=[k for k in range(5)if ok[t][k]]
            anchor=g[t][2] if ok[t][2] else None;anchors.append(anchor)
            if not avail:best.append(None);idx.append(None);continue
            k=max(avail,key=lambda j:(g[t][j],-j));x=g[t][k];best.append(x);idx.append(k);coverage+=1
            if anchor is None:rescue+=1
            else:pair.append(x-anchor);wins+=x>anchor+1e-12
        ac=sum(x is not None for x in anchors)
        return dict(coverage=coverage,best_gain_pct=best,worst_best_gain_pct=min(best) if coverage==4 else None,anchor_coverage=ac,anchor_worst_gain_pct=min(anchors) if ac==4 else None,paired_gain_improvement_min_pctpoints=min(pair) if pair else None,paired_gain_improvement_mean_pctpoints=statistics.mean(pair) if pair else None,speed_wins_vs_anchor=wins,new_coverage_rescues=rescue,winning_slot_ids=idx)
    j=calc(joint,gm);j.update(both_models_passing_set_memberships_per_tape=[sum(z)for z in joint],same_member_all8=sum(all(joint[t][k]for t in range(4))for k in range(5)))
    o=calc(ok[1],G[1]);o['same_member_all4']=sum(all(ok[1][t][k]for t in range(4))for k in range(5))
    return dict(joint_both_carrier=j,offset_only_score_facing=o,per_candidate_raw_like_pass_memberships=[sum(ok[i][t][k]for i in range(2)for t in range(4))for k in range(5)],per_candidate_joint_pass_tapes=[sum(joint[t][k]for t in range(4))for k in range(5)])
def main():
    a=load(Q/'public_summary.json');r=load(Q/'PRIVATE_RECEIPTS.json')
    need(len(r['source_paths'])==len(r['source_sha256'])==7 and all(sha(p)==d for p,d in zip(r['source_paths'],r['source_sha256'])),'source bindings')
    for f,k in [('MANIFEST.sha256','old_h4j_manifest_entries'),('INPUT_LOCK.sha256','old_h4j_input_entries')]:
        lines=(HJ/f).read_text().splitlines();need(len(lines)==a[k],'archive manifest size')
        for line in lines:
            h,p=line.split(maxsplit=1);need(sha(Path(p))==h,'old source manifest')
    (sf,)=Path('track1_in/extracted').glob('*/data/spec.json');spec=load(sf);kit=sf.parent.parent
    lead=npz(P/'logic_priority_candidate'/'private_frozen_candidate.npz');short=npz(P/'logic_supported_search'/'private_shortlist.npz');z=npz(HK/'PRIVATE_FROZEN_PORTFOLIO.npz')
    sel=load(HJ/'SELECTION_PRIVATE.json');root=load(HJ/'ROOT_LOCK_PRIVATE.json');rv=root['Vth0_by_geometry'];cons=sel['conservative_archive_row']
    need(list(lead['keys'])==list(short['keys'])==list(z['keys'])==list(KEYS),'coordinate schema')
    oldd=load(P/'logic_fixed_shortlist_mc'/'PRIVATE_MC_METRICS.json')
    eligible=[i for i,x in enumerate(short['x']) if support(x,spec)<=.35]
    need(len(eligible)==12,'old support class')
    seltest=min(eligible,key=lambda i:max(rec[i]['p99_fo3_ps']for m in MODES for rec in oldd[m]['rows']))
    need(seltest==cons,'exact old conservative archive selection')
    rawm=load(HK/'PRIVATE_MC_METRICS.json');oldref=load(HJ/'PRIVATE_REFERENCE.json')['mc']
    oldrows={}
    for i in range(5):
        leaks=[rec[i]['p99_leak_nA']for m in MODES for rec in rawm[m]['rows']]
        delays=[rec[i]['p99_fo3_ps']for m in MODES for rec in rawm[m]['rows']]
        refs=[rec['p99_fo3_ps']for m in MODES for rec in rawm[m]['refs']]
        need(all(row[i]['tape_sha256']==ref['tape_sha256'] for m in MODES for row,ref in zip(rawm[m]['rows'],rawm[m]['refs'])),'old H4k matched tapes')
        oldrows[i]=old_measure(leaks,delays,refs)
    avail=[i for i in range(1,5)if oldrows[i][0][0]==8 and not np.array_equal(z['x'][i],short['x'][cons])]
    fast=max(avail,key=lambda i:oldrows[i][1]);need(z['slots'][fast]=='fast_24_all','old archived best fast distinct selection')
    X=np.vstack([lead['x'][0],lead['x'][0],lead['x'][0],short['x'][cons],z['x'][fast]])
    V=np.array([rv['priority']['2.55'],rv['priority']['2.3'],rv['priority']['anchor'],rv['conservative']['2.2'],z['Vth0'][fast]])
    need(np.array_equal(X,r['x']) and np.array_equal(V,r['Vth0']),'exact mixed archived inputs')
    need(len(np.unique(np.c_[X,V],axis=0))==a['full_distinct']==5 and len(np.unique(X,axis=0))==a['base_distinct']==3,'distinct full/base')
    for x,v in zip(X,V):legal(x,v,spec)
    oldsets={}
    for f in CROSS.glob('PRIVATE_TASK4_*OFFSET_ONLY_NOT_SUBMISSION.csv'):
        with f.open(newline='')as fi:ls=list(csv.DictReader(fi))
        q={tuple([float(x[k])for k in KEYS]+[float(x['Vth0'])])for x in ls}
        oldsets[f.name.replace('PRIVATE_TASK4_','').replace('_OFFSET_ONLY_NOT_SUBMISSION.csv','')]=len(q&{tuple(x)for x in np.c_[X,V]})
    need(oldsets==a['prior_csv_full_input_overlap'],'prior portfolio overlap')
    refspec={**spec['reference_device'],**{k:spec['reference_logic'][k]for k in ('Wn','Wp','Vth0')}}
    need(list(r['reference'])==[refspec[k]for k in KEYS] and r['reference_Vth0']==refspec['Vth0'],'exact official reference')
    for i,(g,t) in enumerate((('priority','2.55'),('priority','2.3'),('priority','anchor'),('conservative','2.2'))):
        m=load(HJ/f'PRIVATE_ARM_{g}_{t}.json')['mc']
        need(all(x['tape']==y['tape'] for mo in MODES for x,y in zip(m[mo],oldref[mo])),'old H4j samebank')
        v,gg=old_measure([q['leak']for mo in MODES for q in m[mo]],[q['delay']for mo in MODES for q in m[mo]],[q['delay']for mo in MODES for q in oldref[mo]])
        need(v==[a[k][i] for k in ('archived_raw_pass_memberships','archived_F1_pass_memberships','archived_F2_pass_memberships')],'old H4j raw scenario parity')
        close(gg,a['archived_gain_min'][i],'old H4j gain')
    need(oldrows[fast][0]==[a[k][4]for k in ('archived_raw_pass_memberships','archived_F1_pass_memberships','archived_F2_pass_memberships')],'old H4k caps')
    close(oldrows[fast][1],a['archived_gain_min'][4],'old H4k gain')
    oldtapes=set()
    for folder in (HJ,HK,P/'logic_priority_candidate',P/'logic_fixed_shortlist_mc',P/'logic_fixed_speed_first_mc',P/'logic_implicit_boundary_20261226',P/'logic_fixed_one_statistical_audit',P/'logic_risk_engine'):
        for f in folder.glob('*.json'):collect(load(f),oldtapes)
    tapes=[z['tape'] for z in r['reference_records'][0]];need(len(tapes)==len(set(tapes))==4 and not set(tapes)&oldtapes,'fresh distinct old tape digests')
    need(len(oldtapes)==a['prior_tape_digests_checked'],'old tape inventory')
    for rr in [*r['records'],r['reference_records']]:
        need(len(rr)==2 and all(len(v)==4 for v in rr),'record panel shapes')
        for recs in rr:
            need([v['tape']for v in recs]==tapes,'common tape across models/designs/ref')
            for v in recs:
                need(math.isfinite(v['leak']) and v['leak']>0 and math.isfinite(v['delay']) and v['delay']>0,'positive finite p99')
                need(all(0<=x<=N for x in v['counts'].values()) and 0<=v['box_exit']<=N and 0<=v['speed_exceed']<=N and len(v['process_violation_counts'])==2 and all(0<=x<=N for x in v['process_violation_counts']),'draw count receipts')
    L=[[[r['records'][k][m][t]['leak']for k in range(5)]for t in range(4)]for m in range(2)]
    DT=[[[r['records'][k][m][t]['delay']for k in range(5)]for t in range(4)]for m in range(2)]
    REF=[[r['reference_records'][m][t]['delay']for t in range(4)]for m in range(2)]
    RL=[q['leak']for mo in r['reference_records']for q in mo]
    rd=[q['delay']for mo in r['reference_records']for q in mo]
    compare([min(RL),max(RL)],a['reference_p99_leak_range_nA']);compare([min(rd),max(rd)],a['reference_p99_delay_range_ps'])
    G=[[[100*(1-DT[m][t][k]/REF[m][t])for k in range(5)]for t in range(4)]for m in range(2)]
    for n,m in FACTORS.items():compare(scen(G,L,m),a['portfolio'][n])
    caps=[float(lead['speed_cap_ps'])]*3+[6.85,float(z['speed_caps'][fast])]
    sup=[float(lead['support_cap'])]*3+[.35,float(z['support_caps'][fast])]
    strict=0
    for k,cs in enumerate(a['candidates']):
        recs=[q for mo in r['records'][k]for q in mo]
        ll=[q['leak']for q in recs];dd=[q['delay']for q in recs];g=[G[m][t][k]for m in range(2)for t in range(4)]
        st=sum(q['counts']['stress']/N<=.001090908 for q in recs)
        sp=sum(q['delay']<=caps[k] for q in recs);su=support(X[k],spec)<=sup[k]
        need(cs['raw_pass_memberships']==sum(x<=3 for x in ll),'candidate raw passes')
        compare([cs['max_leak_nA'],cs['min_leak_nA'],cs['max_delay_ps'],cs['min_delay_ps'],cs['worst_paired_reference_gain_pct']],[max(ll),min(ll),max(dd),min(dd),min(g)])
        compare(cs['range_box_exit_pct'],[100*min(q['box_exit'] for q in recs)/N,100*max(q['box_exit']for q in recs)/N])
        need(cs['empirical_old_stress_pass_memberships']==st and cs['old_speed_pass_memberships']==sp and cs['nominal_support_pass']==su,'old diagnostic receipts')
        strict+=int(st==8 and sp==8 and su)
    need(a['empirical_strict_diagnostic_all_members_count']==strict and a['old_strict_joint_fresh_unknown'],'strict guard unknown')
    need(a['helper_calls']==48 and a['model_draw_memberships']==48*N and a['draws_per_panel']==N and not a['adoption'] and a['hidden_actual_score_unknown'],'budget, no adoption')
    # Independently validate exact private CSV export convention, no row fields output.
    dst=Q/'PRIVATE_TASK4_REVIEW_MIXED_OFFSET_ONLY_NOT_SUBMISSION.csv';need(stat.S_IMODE(dst.stat().st_mode)==0o600,'private CSV mode')
    with (kit/'submission_templates'/'task4_stdcell.csv').open(newline='') as f:head=next(csv.reader(f))
    with dst.open(newline='')as f:q=csv.DictReader(f);rows=list(q);need(q.fieldnames==head and len(rows)==5,'exact CSV schema')
    expected=[]
    for i in range(5):
        d=dict(zip(KEYS,X[i]));d.update(Vth0=V[i],pred_tpd_p99_ps=max(DT[1][t][i]for t in range(4)),pred_leak_p99_nA=max(L[1][t][i]for t in range(4)));expected.append(d)
    expected.sort(key=lambda x:x['pred_tpd_p99_ps'])
    for i,(got,want) in enumerate(zip(rows,expected)):
        need(int(got['rank'])==i+1,'CSV rank')
        for k,v in want.items():need(float(got[k])==float(v),'CSV exact archived value')
        legal([got[k]for k in KEYS],got['Vth0'],spec)
    out={'scope':'Static archived candidate lineage, tape binding/legality, raw/F1/F2 and same-bank anchor arithmetic, exact private CSV unscored predictions. No new model eval or private values/hashes output.',
         'checks_passed':count,'rows':5,'distinct_full':5,'distinct_base':3,'raw_candidate_memberships':40,'samebank_anchor_worst_gain_pct':a['portfolio']['raw']['joint_both_carrier']['anchor_worst_gain_pct'],'raw_worst_best_gain_pct':a['portfolio']['raw']['joint_both_carrier']['worst_best_gain_pct'],'F2_worst_best_gain_pct':a['portfolio']['F2_hypothetical']['joint_both_carrier']['worst_best_gain_pct'],'old_strict_fresh_unknown':True,'adopted':False}
    (OUT/'logic_mixed_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
