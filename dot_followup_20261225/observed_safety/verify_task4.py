"""Audit fixed, attested independent high-fidelity Task4 confirmations.

Does NOT verify authenticity/independence of the evaluator, official rules,
or device/circuit model accuracy. It refuses proxy outcomes. The plan must be
frozen *before* validation and its SHA recorded independently of the result.
All outcomes for each planned draw must be present; no optional stopping.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
from scipy.stats import binom,beta

CAP_A = 3e-9
TARGET = .01
FAMILY_ALPHA = .05
MAX_PLAN_DRAWS = 2000
EVIDENCE_CLASS = "independent_true_evaluator_attested"

def need(ok,msg):
    if not ok: raise ValueError(msg)

def attest_plan(plan_bytes,expected_sha):
    actual=hashlib.sha256(plan_bytes).hexdigest()
    need(actual==expected_sha,"plan does not match external precommit hash")
    p=json.loads(plan_bytes)
    need(p.get("version")==1 and p.get("evidence_class")==EVIDENCE_CLASS,
         "true independent evaluator attestation required; proxy results not eligible")
    need(p.get("sampling_contract")=="fixed_candidates_fixed_iid_draws_before_observing_outcomes",
         "fixed independent sampling contract required")
    need(p.get("metric")=="leak_A" and p.get("cap_A")==CAP_A and p.get("target") == TARGET and p.get("family_alpha")==FAMILY_ALPHA,
         "metric, unit or risk contract mismatch")
    need(isinstance(p.get("evaluator_provenance"),str) and bool(p["evaluator_provenance"].strip()),
         "evaluator provenance description required")
    c=p.get("candidates")
    need(isinstance(c,list) and 1<=len(c)<=5,"one to five pre-fixed candidate records required")
    expected={}
    for cand in c:
        cid=cand.get("id");ds=cand.get("draw_ids")
        need(isinstance(cid,str) and bool(cid) and cid not in expected,"invalid or repeated candidate id")
        need(isinstance(ds,list) and 1<=len(ds)<=MAX_PLAN_DRAWS,"invalid size in fixed draw list")
        need(all(isinstance(x,str) and bool(x) for x in ds) and len(set(ds))==len(ds),"duplicate or invalid planned draw")
        expected[cid]=set(ds)
    return expected,actual

def read_outcomes(path,expected):
    observed={cid:{} for cid in expected}
    with Path(path).open(newline="",encoding="utf8") as fp:
        rd=csv.DictReader(fp)
        need(rd.fieldnames==["candidate_id","draw_id","leak_A"],"expected exact CSV schema and ampere unit")
        for row in rd:
            need(None not in row and all(v is not None for v in row.values()),"malformed or incomplete CSV row")
            cid,di=row["candidate_id"],row["draw_id"]
            need(cid in expected and di in expected[cid],"unregistered candidate/draw")
            need(di not in observed[cid],"repeated observed draw")
            x=float(row["leak_A"]);need(math.isfinite(x) and x>=0,"invalid leakage observation")
            observed[cid][di]=x
    need(all(set(observed[c])==expected[c] for c in expected),"missing fixed outcomes; cannot certify")
    return observed

def upper_bound(k,n,alpha):
    return float(beta.ppf(1-alpha,k+1,n-k)) if k<n else 1.

def verify(plan_path,outcome_path,expected_sha):
    expected,actual=attest_plan(Path(plan_path).read_bytes(),expected_sha)
    observed=read_outcomes(outcome_path,expected)
    a=FAMILY_ALPHA/len(expected)
    out={"status":"COMPLETE_ATTESTED_CONTRACT_ONLY","plan_sha256":actual,"family_alpha":FAMILY_ALPHA,
         "per_candidate_alpha":a,"leak_cap_A":CAP_A,"target_exceedance":TARGET,
         "limitations":"analysis conditional on independently verified frozen plan, true evaluator and iid sampling; this software cannot establish those external facts or official acceptance",
         "candidates":{}}
    for cid,rows in observed.items():
        n=len(rows);k=sum(x>CAP_A for x in rows.values())
        tail=float(binom.cdf(k,n,TARGET));u=upper_bound(k,n,a)
        out["candidates"][cid]={"n":n,"exceedances":k,"upper_one_sided":u,"boundary_p_value":tail,
                               "decision":"PASS_CONDITIONAL_ON_ATTESTATION" if tail<=a else "HOLD_NOT_CERTIFIED"}
    return out

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("plan");a.add_argument("outcomes");a.add_argument("expected_plan_sha256");args=a.parse_args()
    try: out=verify(args.plan,args.outcomes,args.expected_plan_sha256)
    except (ValueError,TypeError,KeyError,AttributeError,OSError,OverflowError) as e:
        print(json.dumps({"status":"HOLD_INVALID_CONTRACT","reason":str(e)}));return 2
    print(json.dumps(out,indent=2,allow_nan=False));return 0
if __name__=="__main__": raise SystemExit(main())
