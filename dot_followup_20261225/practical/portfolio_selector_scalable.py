"""Exact compressed selection for complete nonnegative proxy-score matrix.

Witness bitmask DP solves some large pools with few scenarios. General maxima
DP is exact but exponential; refuses beyond explicit per-phase caps.
Real candidate inputs and outputs remain private.
"""
from __future__ import annotations
import argparse,csv,json
from fractions import Fraction
if __package__:
    from .portfolio_selector import COLUMNS,read_matrix
else:
    from portfolio_selector import COLUMNS,read_matrix
class LimitReached(Exception):
    def __init__(self,stats): self.stats=stats
def _dp(candidates,profile,sizes,initial,merge,max_states,max_transitions):
    limit=max(sizes);dp=[{initial:()}]+[{} for _ in range(limit)]
    n_states,transitions=1,0
    for i,c in enumerate(candidates):
        for size in range(min(limit,i+1),0,-1):
            dst=dp[size]
            for state,prefix in dp[size-1].items():
                transitions+=1
                if transitions>max_transitions:raise LimitReached({"states":n_states,"transitions":transitions-1})
                merged=merge(state,profile[c]);old=dst.get(merged);pick=prefix+(c,)
                if old is None:
                    if n_states>=max_states:raise LimitReached({"states":n_states,"transitions":transitions})
                    dst[merged]=pick;n_states+=1
                elif pick<old:dst[merged]=pick
    return dp,{"states":n_states,"transitions":transitions}
def _merge_scores(a,b):
    return tuple(y if x is None else x if y is None else max(x,y) for x,y in zip(a,b))
def _objective(state,strict):
    if strict and any(x is None for x in state):return None
    scores=tuple(Fraction(0) if x is None else x for x in state)
    return min(scores),sum(scores,Fraction(0))/len(scores)
def select_scalable(rows,k=5,*,up_to=False,require_all_scenarios=False,max_states=200_000,max_transitions=2_000_000,use_witness=True):
    if not all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in (k,max_states,max_transitions)):raise ValueError("k and DP limits must be positive integers")
    matrix,scenarios=read_matrix(rows);candidates=sorted(matrix);n=len(candidates)
    if not up_to and n<k:raise ValueError("fewer candidates than exact portfolio size")
    limit=min(n,k);sizes=tuple(range(1,limit+1)) if up_to else (k,)
    profile={c:tuple(matrix[c][s] for s in scenarios) for c in candidates}
    seen,retained={},[]
    # Retain first k IDs of each identical profile; later IDs cannot improve lex minimum.
    for c in candidates:
        key=profile[c];count=seen.get(key,0)
        if count<limit:retained.append(c)
        seen[key]=count+1
    assert len(retained)>=limit
    globals_=tuple(max((profile[c][j] for c in retained if profile[c][j] is not None),default=None) for j in range(len(scenarios)))
    if require_all_scenarios and any(x is None for x in globals_):raise ValueError("no portfolio covers every scenario")
    witness_stats=None;picks=None;method=None
    if use_witness:
        required=[j for j,value in enumerate(globals_) if require_all_scenarios or (value is not None and value>0)]
        target=(1<<len(required))-1
        masks={c:sum((1<<b) for b,j in enumerate(required) if profile[c][j] is not None and profile[c][j]==globals_[j]) for c in retained}
        try:
            dp,witness_stats=_dp(retained,masks,sizes,0,lambda a,b:a|b,max_states,max_transitions)
            witness_stats["complete"]=True
            witnesses=[dp[size][target] for size in sizes if target in dp[size]]
            if witnesses:picks=min(witnesses);method="COMPONENTWISE_GLOBAL_UPPER_WITNESS"
            del dp
        except LimitReached as exc:witness_stats=dict(exc.stats,complete=False)
    if picks is None:
        initial=(None,)*len(scenarios)
        try:dp,stats=_dp(retained,profile,sizes,initial,_merge_scores,max_states,max_transitions)
        except LimitReached as exc:raise ValueError(f"exact DP refused: state/transition limits reached; {exc.stats}; no optimal portfolio certified") from None
        best=None
        for size in sizes:
            for state,ids in dp[size].items():
                obj=_objective(state,require_all_scenarios)
                if obj is None:continue
                if best is None or obj>best[0] or (obj==best[0] and ids<best[1]):best=obj,ids
        if best is None:raise ValueError("no portfolio covers every scenario")
        picks=best[1];method="EXACT_MAXIMA_STATE_DP"
    else:stats=witness_stats
    state=(None,)*len(scenarios)
    for c in picks:state=_merge_scores(state,profile[c])
    objective=_objective(state,require_all_scenarios);assert objective is not None
    if method=="COMPONENTWISE_GLOBAL_UPPER_WITNESS":
        assert tuple(Fraction(0) if x is None else x for x in state)==tuple(Fraction(0) if x is None else x for x in globals_)
    return {"candidate_ids":list(picks),"worst_score_exact":str(objective[0]),"mean_score_exact":str(objective[1]),
        "scenario_scores_exact":{s:str(Fraction(0) if x is None else x) for s,x in zip(scenarios,state)},
        "uncovered_scenarios":[s for s,x in zip(scenarios,state) if x is None],"original_candidates":n,"retained_candidates":len(retained),"scenario_count":len(scenarios),"dp_states":stats["states"],"dp_transitions":stats["transitions"],"witness_attempt":witness_stats,"method":method,"status":"EXACT_OPTIMUM_OVER_INPUT_MATRIX"}
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("csv_path");parser.add_argument("--k",type=int,default=5);parser.add_argument("--up-to",action="store_true");parser.add_argument("--require-all-scenarios",action="store_true");parser.add_argument("--max-states",type=int,default=200_000);parser.add_argument("--max-transitions",type=int,default=2_000_000);parser.add_argument("--skip-witness",action="store_true");args=parser.parse_args()
    try:
        with open(args.csv_path,newline="",encoding="utf-8-sig") as h:
            reader=csv.DictReader(h)
            if reader.fieldnames is None or len(reader.fieldnames)!=len(COLUMNS) or set(reader.fieldnames)!=COLUMNS:raise ValueError("CSV header must contain four required columns")
            result=select_scalable(reader,k=args.k,up_to=args.up_to,require_all_scenarios=args.require_all_scenarios,max_states=args.max_states,max_transitions=args.max_transitions,use_witness=not args.skip_witness)
    except (OSError,ValueError,csv.Error) as exc:parser.exit(2,f"portfolio selection refused: {exc}\n")
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
