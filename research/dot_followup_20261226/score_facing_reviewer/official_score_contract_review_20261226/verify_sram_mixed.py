"""Static archived-row Task5 mixed portfolio audit, no fresh helper runs or row exposure."""
from pathlib import Path
import json,hashlib,math,statistics,collections
import numpy as np
P=Path('track1_private').resolve();D=P/'sram_reviewer_mixed_portfolio_20261226';OUT=Path(__file__).resolve().parent
R=P/'sram_pg_reserve_policy_20261226';DEV=P/'sram_pg_intermediate_area_20261226'
PRIMARY=('full_geometry_residual','upper_marginal_nested_bc_p95_scenario');MODES=('kit_area',*PRIMARY)
SAVINGS=(.025,.0125,.015,.0175,.02,.0225);RAW=(0,0,30);STRICT=(8,8,31)
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def load(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b,m):need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),m)
def cmp(a,b):
    if isinstance(a,dict):need(set(a)==set(b),'summary dict');[cmp(v,b[k]) for k,v in a.items()]
    elif isinstance(a,list):need(len(a)==len(b),'summary list');[cmp(x,y) for x,y in zip(a,b)]
    elif isinstance(a,(str,bool)) or a is None:need(a==b,'summary flag')
    else:close(a,b,'summary numeric')
def key(z):return z['cell'],z['area_index']
def rank(z):return -z['minimum_primary_margin_mV'],z['cell'],z['area_index']
def matrix(rs,modes,K):
    need(len(rs)==len(modes)*4*K,'complete panel calls')
    d={};t={}
    for r in rs:
        k=(r['mode'],r['seed_index'],r['union_slot'])
        need(k[0] in modes and 0<=k[1]<4 and 0<=k[2]<K and k not in d and r['valid'],'valid unique panel record')
        need(all(math.isfinite(x) for x in r['metrics']) and len(r['metrics'])==3,'finite summary')
        if k[1] not in t:t[k[1]]=r['tape']
        need(t[k[1]]==r['tape'],'common tape')
        d[k]=r['metrics']
    need(len(set(t.values()))==4,'independent tape IDs')
    return d,set(t.values())
def make_summary(d,modes,rows,mem):
    out={}
    def summary(flags,area):
        best=[max([ar for ar,ok in zip(area,f) if ok],default=0.)for f in flags]
        return dict(passing_counts=[sum(f) for f in flags],best_area_pct=best,any_feasible_tapes=sum(any(f) for f in flags),zero_feasible_tapes=sum(not any(f) for f in flags),worst_best_area_pct=min(best),mean_best_area_pct=statistics.mean(best),fixed_cells_all_four=sum(all(z)for z in zip(*flags)))
    for pol,I in mem.items():
        ar=[100*rows[i]['saving'] for i in I];need(max(ar)<2.5,'old area guard fail')
        raw={m:[[all(x>=y for x,y in zip(d[m,t,i],RAW))for i in I]for t in range(4)]for m in modes}
        strict={m:[[all(x>=y for x,y in zip(d[m,t,i],STRICT))for i in I]for t in range(4)]for m in modes}
        pr=[[all(raw[m][t][i] for m in PRIMARY)for i in range(len(I))]for t in range(4)]
        st=[[all(strict[m][t][i] for m in PRIMARY)for i in range(len(I))]for t in range(4)]
        v=dict(selected_count=len(I),distinct_geometry_count=len({rows[i]['cell'] for i in I}),area_histogram_pct=dict(collections.Counter(str(round(a,6))for a in ar)),by_model={m:{'raw':summary(raw[m],ar),'strict_circuit':summary(strict[m],ar)} for m in modes},primary_joint_raw=summary(pr,ar),primary_joint_strict_circuit=summary(st,ar),primary_raw_all8=sum(all(col)for col in zip(*pr)),old_strict_full_guard_count=0)
        if len(modes)==3:
            v.update(all12_raw_count=sum(all(raw[m][t][i]for m in modes for t in range(4))for i in range(len(I))),all12_strict_circuit_count=sum(all(strict[m][t][i]for m in modes for t in range(4))for i in range(len(I))))
        out[pol]=v
    return out
def paired(s):
    a=s['reserve']['primary_joint_raw']['best_area_pct'];b=s['mixed']['primary_joint_raw']['best_area_pct']
    lost=sum(x>0 and y==0 for x,y in zip(a,b));conv=sum(x==0 and y>0 for x,y in zip(a,b))
    return dict(diff_best_area_pct=[y-x for x,y in zip(a,b)],previously_positive_lost=lost,previously_zero_converted=conv,higher_mean=int(statistics.mean(b)>statistics.mean(a)),mean_best_delta_pct=statistics.mean(b)-statistics.mean(a),worst_best_delta_pct=min(b)-min(a),relevance_gate=lost==0 and statistics.mean(b)>statistics.mean(a) and min(b)>=min(a))
def main():
    old=load(R/'PRIVATE_POLICY_LOCK.json');lock=load(D/'PRIVATE_POLICY_LOCK.json');rows=lock['rows'];mem=lock['memberships'];priorrows=old['union'];summary=load(D/'public_summary.json')
    need(all(digest(p)==s for p,s in lock['private_bindings'].items()),'immutable source/input')
    need(len(lock['seeds'])==4 and len(set(lock['seeds']))==4 and not set(lock['seeds'])&set(old['fresh_seeds']),'fresh direct seeds')
    need(lock['policies']['reserve']==old['policies']['reserve'],'exact reserve')
    expect=[z for z in old['policies']['reserve'] if z['saving']!=.0175]+[min([z for z in old['policies']['reserve'] if z['saving']==.0175],key=rank)]+[min([z for z in priorrows if z['saving']==.02],key=rank)]
    need(expect==lock['policies']['mixed'],'prelocked mixed rank')
    need(sorted(z['saving'] for z in expect)==[.0125,.015,.015,.0175,.02],'requested histogram')
    need(len(rows)==6 and len({key(r)for r in rows})==6 and len(set(mem['reserve'])&set(mem['mixed']))==4,'dedup union/membership')
    for pol,I in mem.items():need([rows[i] for i in I]==lock['policies'][pol],'exact member mapping')
    # Verify distinct archived geometry and width bounds/formula directly from authorized local static input.
    with np.load(P/'sram_supported_pool'/'private_full_residual_fd_passes.npz',allow_pickle=False) as z:g=z['geometry'];base=z['widths']
    need(g.shape==(5,7) and len({tuple(x) for x in g})==5,'original distinct geometry groups')
    (specfile,)=Path('track1_in/extracted').glob('*/data/spec.json');spec=load(specfile);bounds=spec['bounds']
    S=spec['fixed']['sram_spacing_nm'];CPP=spec['irds']['CPP_nm'];ref=spec['reference_sram'];area0=2*CPP*(2*max(ref['W_PD'],ref['W_PG'])+2*ref['W_PU']+3*S)
    gp=tuple(x for x in ('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0'))
    devrec=load(DEV/'PRIVATE_panels.json');dev={};dt=set()
    for r in devrec:
        need(r['complete'] and len(r['records'])==6,'dev records complete')
        for a,rr in enumerate(r['records']):
            need(rr['valid'],'dev valid');dev[(a,r['mode'],r['seed_index'],r['cell'])]=rr['metrics'];dt.add(rr['tape'])
    need(len(dev)==360,'unique dev records')
    for row in rows:
        need(row in priorrows,'old union exact')
        c,a=key(row);s=row['saving'];need(s==SAVINGS[a],'savings index')
        vec=g[c];need(all(bounds[k][0]<=x<=bounds[k][1] for k,x in zip(gp,vec)) and CPP-vec[0]-2*vec[3]-2>=10,'legal knobs/contact')
        w=base[c].copy()
        if a:w[0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*S)*(1-s)-w[2]-1.5*S
        need(((w>=bounds['W'][0])&(w<=bounds['W'][1])).all(),'width bounds')
        ar=2*CPP*(2*max(w[1],w[0])+2*w[2]+3*S)
        close(1-ar/area0,s,'area formula')
        rr=[dev[a,m,t,c] for m in PRIMARY for t in range(4)]
        need(all(all(x>=y for x,y in zip(r,RAW))for r in rr),'archived dev all8 raw')
        close(min(min(r[:2])for r in rr),row['minimum_primary_margin_mV'],'dev min-margin rank')
    arch,at=matrix(load(R/'PRIVATE_panels.json'),MODES,len(priorrows))
    fresh,ft=matrix(load(D/'PRIVATE_fresh_panels.json'),PRIMARY,len(rows))
    need(not ft&at and not ft&dt,'fresh tapes disjoint from development and old confirmation')
    idx={key(r):i for i,r in enumerate(priorrows)}
    projected={(m,t,i):arch[m,t,idx[key(row)]] for m in MODES for t in range(4)for i,row in enumerate(rows)}
    ars=make_summary(projected,MODES,rows,mem);freshsum=make_summary(fresh,PRIMARY,rows,mem)
    ac=load(D/'archive_public_safe.json');cmp(ars,ac['policies']);cmp(paired(ars),ac['paired']);cmp(ac,summary['archive'])
    cmp(freshsum,summary['policies']);cmp(paired(freshsum),summary['paired'])
    need(summary['fresh_seed_count']==4 and summary['draws_per_call']==2000 and summary['calls']==48 and summary['modeled_draws']==96000 and summary['invalid_calls']==0 and summary['overlap_rows']==4 and not summary['adopted'],'budget no adoption')
    need(summary['gate']==('MODEL_ONLY_MIXED_DISTINCTION_STOP' if paired(freshsum)['relevance_gate'] else 'HOLD_MIXED_NO_DISTINCTION_STOP'),'locked relevance gate')
    out={'scope':'Static archived-row and exact tape matching, geometry/area/old and fresh summary arithmetic. No new MC, no row coordinates or labels output. Prior support lineage not independently re-estimated.','checks_passed':count,'mixed_distinct_rows':5,'mixed_distinct_knob_geometry':4,'fresh_calls':48,'fresh_relevance_gate':summary['paired']['relevance_gate'],'reserve_worst_best_area_pct':freshsum['reserve']['primary_joint_raw']['worst_best_area_pct'],'mixed_worst_best_area_pct':freshsum['mixed']['primary_joint_raw']['worst_best_area_pct'],'old_strict_count':0,'adopted':False}
    (OUT/'sram_mixed_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
