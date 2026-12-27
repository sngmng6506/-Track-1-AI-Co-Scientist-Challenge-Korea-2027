"""Synthetic-only exact leakage-budget policy evaluation over a fixed log interval."""
from collections import defaultdict
import numpy as np

def freeze_policy(threshold, utility, lo, hi):
    # Fix predictions and decisions before accessing observations.
    xs = np.unique(np.r_[lo, hi, threshold[(threshold > lo) & (threshold < hi)]])
    plan = []
    for a,b in zip(xs[:-1],xs[1:]):
        ids = np.flatnonzero(threshold<=a)
        chosen = int(ids[np.argmax(utility[ids])]) if len(ids) else -1
        plan.append((a,b,chosen))
    return tuple(plan)

def evaluate(plan, actual_threshold, actual_utility):
    out = defaultdict(float)
    for a,b,j in plan:
        xs = np.unique(np.r_[a,b,actual_threshold[(actual_threshold>a)&(actual_threshold<b)]])
        for left,right in zip(xs[:-1],xs[1:]):
            mass = right-left
            active = actual_threshold<=left
            feasible = bool(active.any())
            out["mass"] += mass
            out["true_feasible"] += mass*feasible
            if j<0:
                out["abstain"] += mass
                out["missed_feasible"] += mass*feasible
            elif active[j]:
                out["safe"] += mass
                out["regret_mass"] += mass*(actual_utility[active].max()-actual_utility[j])
            else:
                out["unsafe"] += mass
    assert abs(out["mass"]-out["abstain"]-out["safe"]-out["unsafe"])<1e-12
    return dict(out)

def test():
    # Two fictional candidates on a unit-width threshold interval.
    lo,hi=0.,1.
    point=np.array([.2,.4]); conservative=np.array([.3,.5]); utility=np.array([1.,2.])
    p=freeze_policy(point,utility,lo,hi); c=freeze_policy(conservative,utility,lo,hi)
    truth=np.array([.3,.5]); actual=np.array([1.,2.])
    x,y=evaluate(p,truth,actual),evaluate(c,truth,actual)
    assert abs(x["unsafe"]-.2)<1e-12 and y.get("unsafe",0)==0
    assert abs(y["safe"]-.7)<1e-12 and abs(y["abstain"]-.3)<1e-12
    assert y.get("regret_mass",0)==0
    # Common objective offsets cannot alter the deterministic ranking.
    assert freeze_policy(point,utility-5,lo,hi)==p
    print("exact policy freeze / truth refinement / mass conservation PASS")

if __name__=="__main__":
    test()
