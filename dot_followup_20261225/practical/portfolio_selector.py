"""Exact small-pool best-of-k portfolio from complete 0–100 score_proxy matrix.

CSV columns: candidate_id,scenario_id,feasible,score_proxy.
No missing candidate/scenario evaluations are imputed. Uncovered scenario
scores zero (contest convention) unless require_all_scenarios is set.
This is a score proxy over supplied comparable scenarios, not official score
or a probability guarantee. Keep real input/output private.
"""
from __future__ import annotations
import argparse,csv,itertools,json,math
from decimal import Decimal,InvalidOperation
from fractions import Fraction
COLUMNS={"candidate_id","scenario_id","feasible","score_proxy"}
def read_matrix(rows):
    matrix,scenarios={},set()
    for row in rows:
        if set(row)!=COLUMNS: raise ValueError("required columns mismatch")
        cid,sid=row["candidate_id"],row["scenario_id"]
        if not isinstance(cid,str) or not cid or cid!=cid.strip(): raise ValueError("invalid candidate_id")
        if not isinstance(sid,str) or not sid or sid!=sid.strip(): raise ValueError("invalid scenario_id")
        flag=str(row["feasible"]).lower().strip()
        if flag not in {"true","false","1","0"}: raise ValueError("invalid feasible")
        try: value=Decimal(str(row["score_proxy"]))
        except (InvalidOperation,ValueError): raise ValueError("score_proxy must be finite decimal") from None
        if not value.is_finite() or value<0 or value>100: raise ValueError("score_proxy must be in [0,100]")
        if abs(value.adjusted())>1000 and value: raise ValueError("decimal exponent unsupported")
        scores=matrix.setdefault(cid,{})
        if sid in scores: raise ValueError("duplicate candidate/scenario pair")
        scores[sid]=Fraction(value) if flag in {"true","1"} else None
        scenarios.add(sid)
    if not matrix: raise ValueError("empty score matrix")
    if any(set(scores)!=scenarios for scores in matrix.values()): raise ValueError("incomplete matrix; no imputation")
    return matrix,sorted(scenarios)
def select(rows,k=5,*,up_to=False,require_all_scenarios=False,max_portfolios=200_000,max_work=50_000_000):
    """Exact opt: worst scenario score, then equal-scenario mean, then smallest sorted ID tuple."""
    if not all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in (k,max_portfolios,max_work)): raise ValueError("limits must be positive integers")
    matrix,scenarios=read_matrix(rows); candidates=sorted(matrix); n=len(candidates)
    if not up_to and n<k: raise ValueError("fewer candidates than exact portfolio size")
    sizes=range(1,min(k,n)+1) if up_to else (k,)
    count=work=0
    for size in sizes:
        count+=math.comb(n,size);work+=len(scenarios)*size*math.comb(n,size)
        if count>max_portfolios or work>max_work: raise ValueError("exact enumeration refused: configured limits exceeded")
    values={c:[matrix[c][s] for s in scenarios] for c in candidates}
    best=None;evaluated=0
    for size in sizes:
        for ids in itertools.combinations(candidates,size):
            evaluated+=1;scores=[];uncovered=[]
            for j,sid in enumerate(scenarios):
                available=[values[c][j] for c in ids if values[c][j] is not None]
                if available:scores.append(max(available))
                else:scores.append(Fraction(0));uncovered.append(sid)
            if require_all_scenarios and uncovered:continue
            objective=(min(scores),sum(scores,Fraction(0))/len(scores))
            if best is None or objective>best[0] or (objective==best[0] and ids<best[1]):best=(objective,ids,scores,uncovered)
    if best is None:raise ValueError("no portfolio covers every scenario")
    objective,ids,scores,uncovered=best
    return {"candidate_ids":list(ids),"worst_score_exact":str(objective[0]),"mean_score_exact":str(objective[1]),
            "scenario_scores_exact":{s:str(x) for s,x in zip(scenarios,scores)},"uncovered_scenarios":uncovered,
            "portfolios_evaluated":evaluated,"planned_candidate_scenario_visits":work,"status":"EXACT_OPTIMUM_OVER_INPUT_MATRIX"}
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("csv_path");parser.add_argument("--k",type=int,default=5);parser.add_argument("--up-to",action="store_true")
    parser.add_argument("--require-all-scenarios",action="store_true");parser.add_argument("--max-portfolios",type=int,default=200_000);parser.add_argument("--max-work",type=int,default=50_000_000);args=parser.parse_args()
    try:
        with open(args.csv_path,newline="",encoding="utf-8-sig") as h:
            r=csv.DictReader(h)
            if r.fieldnames is None or len(r.fieldnames)!=len(COLUMNS) or set(r.fieldnames)!=COLUMNS:raise ValueError("CSV header must contain required columns")
            result=select(r,k=args.k,up_to=args.up_to,require_all_scenarios=args.require_all_scenarios,max_portfolios=args.max_portfolios,max_work=args.max_work)
    except (OSError,ValueError,csv.Error) as exc:parser.exit(2,f"portfolio selection refused: {exc}\n")
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
