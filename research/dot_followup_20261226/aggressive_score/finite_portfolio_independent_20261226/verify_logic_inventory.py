"""Independent per-common-bank archived raw score-facing best envelope.
No cross-bank pooling, model evaluations, candidate identity values or private digests emitted.
"""
from pathlib import Path
import json,math
from statistics import mean
P=Path(__file__).resolve().parents[1];MODES=('B_RBF','offset_RBF');N=0
def need(b,k):
    global N
    if not b:raise AssertionError(k)
    N+=1
def load(p):return json.loads(Path(p).read_text())
def calc(records,refs,leak,delay,tape):
    # normalized shape model,tape,candidate. Each scenario same candidate for both models.
    nc=len(records[0][0]);nt=len(records[0]);need(nc>0 and nt==4 and len(records)==len(refs)==2,'bank cardinality')
    tt=[refs[0][i][tape]for i in range(nt)]
    need(len(set(tt))==nt,'within bank four distinct tapes')
    for m in range(2):
        need(len(records[m])==len(refs[m])==nt,'model axis')
        for t in range(nt):
            need(len(records[m][t])==nc,'candidate axis')
            for r in [refs[m][t],*records[m][t]]:
                need(r[tape]==tt[t],'one exact shared tape per scenario')
                need(all(math.isfinite(r[k]) and r[k]>0 for k in (leak,delay)),'positive finite helper values')
    eligible=[];best=[];common_winner_count=0;winners=[]
    for t in range(nt):
        passvals=[]
        for j in range(nc):
            if all(records[m][t][j][leak]<=3 for m in range(2)):
                g=min(100*(1-records[m][t][j][delay]/refs[m][t][delay]) for m in range(2))
                passvals.append((g,j))
        eligible.append(len(passvals));best.append(max((z[0] for z in passvals),default=None))
        winners.append(max(passvals)[1] if passvals else None)
    if None not in winners:common_winner_count=max(winners.count(i)for i in range(nc))
    covered=[v for v in best if v is not None]
    return dict(library_rows=nc,common_tapes=nt,raw_covered_tapes=len(covered),raw_worst_best_gain_pct=min(covered) if len(covered)==nt else None,
                raw_mean_gain_pct=mean(covered) if covered else None,same_winner_count_max=common_winner_count)
def main():
    out={}
    keys=('p99_leak_nA','p99_fo3_ps','tape_sha256')
    for name in ('logic_fixed_speed_first_mc','logic_fixed_shortlist_mc','logic_raw_portfolio_20261226'):
        a=load(P/name/'PRIVATE_MC_METRICS.json')
        out[name]=calc([a[m]['rows'] for m in MODES],[a[m]['refs'] for m in MODES],*keys)
    q=P/'logic_p99_headroom_ladder_20261226';r=load(q/'PRIVATE_REFERENCE.json')['mc'];l=[load(q/f'PRIVATE_ARM_{sp}_{k}.json')['mc'] for sp in ('priority','conservative')for k in ('anchor','2.05','2.2','2.3','2.4','2.55')]
    out['logic_p99_headroom_ladder_20261226']=calc([[[a[m][t]for a in l]for t in range(4)]for m in MODES],[r[m]for m in MODES],'leak','delay','tape')
    x=load(P/'logic_implicit_boundary_20261226/PRIVATE_HELD.json')['mc']
    out['logic_implicit_boundary_20261226']=calc([[a[:-1]for a in x[m]]for m in range(2)],[[a[-1]for a in x[m]]for m in range(2)],*keys)
    x=load(P/'logic_reviewer_mixed_portfolio_20261226/receipt/PRIVATE_RECEIPTS.json')
    out['logic_reviewer_mixed_portfolio_20261226']=calc([[[v[m][t]for v in x['records']]for t in range(4)]for m in range(2) ],x['reference_records'],'leak','delay','tape')
    # Current reviewer mixed same bank included separately; do not pool candidate/tape outcomes or call cross-bank ordering a result.
    result={'scope':'Independent separately computed per-common-bank finite raw best envelope; not cross-bank experiment, actual score or physical proof',
      'static_checks':N,'all_pass':True,'banks':out,'no_model_eval':True,'no_private_values_emitted':True,'adopted':False}
    (Path(__file__).resolve().parent/'logic_inventory_verification_safe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
if __name__=='__main__':main()
