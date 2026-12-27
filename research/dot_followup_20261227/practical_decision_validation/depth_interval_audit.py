"""Conditional finite-grid delay audit. No data, fitting, or simulation.

Requires caller-supplied simultaneous valid positive actual-delay intervals.
Box is an outer set, not a learned confidence region. Relative regret
is T(selected)/min(T)-1 (0.003 means 0.3%). Values are exact Fractions;
supply strings for exact decimal inputs. No continuous-grid guarantee.
"""
from fractions import Fraction
from decimal import Decimal
from collections.abc import Sequence
def _number(x,name):
    if isinstance(x,bool) or not isinstance(x,(int,float,str,Decimal,Fraction)):
        raise ValueError(name+" must be a finite real number")
    try:return Fraction(x)
    except (ValueError,OverflowError,ZeroDivisionError) as exc:
        raise ValueError(name+" must be a finite real number") from exc
def _sequence(x,name):
    if not isinstance(x,Sequence) or isinstance(x,(str,bytes,bytearray)) or not len(x):
        raise ValueError(name+" must be a nonempty sequence")
    return tuple(x)
def _positive_seq(x,name):
    vals=tuple(_number(v,name) for v in _sequence(x,name))
    if any(v<=0 for v in vals):raise ValueError(name+" must be positive")
    return vals
def _error_vector(x,n,name):
    vals=(_sequence(x,name) if isinstance(x,Sequence) and not isinstance(x,(str,bytes,bytearray)) else (x,)*n)
    vals=tuple(_number(v,name) for v in vals)
    if len(vals)!=n or any(not 0<=v<1 for v in vals):
        raise ValueError(name+" must have length n (or be scalar), values in [0,1)")
    return vals
def conditional_delay_intervals(predicted_delays,load_error,drive_error):
    """Conditional on |CL/hatCL−1|<=c and both |Ieff/hatIeff−1|<=i.
    Caller must justify simultaneous error bounds. Scalar or per-depth c/i.
    """
    pred=_positive_seq(predicted_delays,"predicted_delays")
    c=_error_vector(load_error,len(pred),"load_error")
    i=_error_vector(drive_error,len(pred),"drive_error")
    return tuple((t*(1-a)/(1+b),t*(1+a)/(1-b))for t,a,b in zip(pred,c,i))
def audit_depth_intervals(predicted_delays,actual_delay_intervals,*,selected=None,regret_limit=None):
    """Exact delay regret on rectangular box; upper bound for a valid correlated subset.
    Ties allowed and lower index preferred. Conditional only on supplied intervals.
    """
    pred=_positive_seq(predicted_delays,"predicted_delays")
    pairs=_sequence(actual_delay_intervals,"actual_delay_intervals")
    if len(pred)!=len(pairs):raise ValueError("interval count must match predicted delays")
    box=[]
    for pair in pairs:
        pair=_sequence(pair,"interval")
        if len(pair)!=2:raise ValueError("every interval must be (lower, upper)")
        lo,hi=(_number(v,"interval endpoint")for v in pair)
        if not 0<lo<=hi:raise ValueError("require 0 < lower <= upper")
        box.append((lo,hi))
    n=len(box);indices=range(n)
    point=min(indices,key=lambda j:(pred[j],j))
    if selected is None:selected=point
    if isinstance(selected,bool) or not isinstance(selected,int) or not 0<=selected<n:
        raise ValueError("selected must be a valid grid index")
    lim=None if regret_limit is None else _number(regret_limit,"regret_limit")
    if lim is not None and lim<0:raise ValueError("regret_limit must be nonnegative")
    strict=tuple(tuple(j for j in indices if j!=k and box[k][1]<box[j][0])for k in indices)
    weak=tuple(tuple(j for j in indices if j!=k and box[k][1]<=box[j][0])for k in indices)
    worst=tuple(max((Fraction(0),*(box[k][1]/box[j][0]-1 for j in indices if j!=k)))for k in indices)
    possible=tuple(k for k in indices if all(box[k][0]<=box[j][1]for j in indices if j!=k))
    guaranteed=tuple(k for k in indices if len(weak[k])==n-1)
    minimax=min(indices,key=lambda k:(worst[k],k))
    return {"scope":"conditional_on_supplied_simultaneous_grid_bounds","point_choice":point,"selected":selected,"minimax_choice":minimax,"bounds":tuple(box),"worst_regret_by_index":worst,"selected_worst_regret":worst[selected],"strictly_dominates":strict,"weakly_dominates":weak,"box_possible_minimizers":possible,"box_guaranteed_minimizers":guaranteed,"regret_limit":lim,"within_limit_conditionally":None if lim is None else worst[selected]<=lim}
