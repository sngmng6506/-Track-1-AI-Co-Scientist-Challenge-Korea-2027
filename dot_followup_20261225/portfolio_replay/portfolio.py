"""Fixed 3B+2 cubic portfolio, retrospective fixed TRAIN observations only."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'fallback_gate'))
from no_pick_fallback import r,process_ok,old_preds,rebuild_preds
def ranked(mask,x):
    ids=np.flatnonzero(mask);return ids[np.argsort(-x[mask],kind='stable')]
def mix(b,a):
    q=list(map(int,b[:3]));target=min(5,len(q)+2)
    for i in a:
        if int(i) not in q:q.append(int(i))
        if len(q)>=target:break
    for i in np.r_[b,a]:
        if len(q)==5:break
        if int(i) not in q:q.append(int(i))
    assert len(q)==len(set(q)) and len(q)<=5
    return np.asarray(q,int)
def view_rows(te,tr,pred,kind):
    legal=process_ok({k:te[k].to_numpy() for k in r.GEO});ti=te.Ion.to_numpy();tl=te.Ioff.to_numpy();rows=[]
    caps=np.quantile(tr.Ioff,np.arange(1,10)/10);weights=np.ones(9)/9
    if kind=='continuum':
        lo,hi=np.log10(caps[[0,-1]])
        br=np.unique(np.r_[lo,hi,np.log10(tl[legal]),*[np.log10(pl[legal]) for _,pl in pred.values()]])
        br=br[(br>=lo)&(br<=hi)];caps=10**((br[1:]+br[:-1])/2);weights=np.diff(br)/(hi-lo)
        assert abs(weights.sum()-1)<1e-12
    for cap,w in zip(caps,weights):
        F=legal&(tl<=cap);N=int(F.sum());truebest=float(ti[F].max()) if N else 0.
        ranks={mode:ranked(legal&(pl<=cap),pi) for mode,(pi,pl) in pred.items()};b,a=ranks['B'],ranks['anchor'];sb,sa,sp=b[:5],a[:5],mix(b,a)
        def ev(sel):
            safe=sel[F[sel]];Q=len(sel);S=len(safe);best=float(ti[safe].max()) if S else 0.
            return dict(q=Q,S=S,unsafe=Q-S,covered=bool(S),optimal=bool(N and S and best==truebest),best=best,regret=(truebest-best)/truebest if N and S else 0.)
        rows.append(dict(w=float(w),N=N,B=ev(sb),anchor=ev(sa),portfolio=ev(sp),overlap=len(set(sb)&set(sa)),union=len(set(sb)|set(sa)),added=len(set(sp)-set(sb)),removed=len(set(sb)-set(sp)),cubic_only=len(set(sp)-set(b)),B_only=len(set(sp)-set(a))))
    return rows
def summarize(rows,ncells):
    def avg(fn):return float(sum(x['w']*fn(x) for x in rows)/ncells)
    nonempty=avg(lambda x:x['N']>0); union_nonempty=avg(lambda x:x['union']>0)
    out={'intervals_or_caps':len(rows),'nonempty_mass':nonempty,'list_jaccard':avg(lambda x:x['overlap']/x['union'] if x['union'] else 0.)/union_nonempty if union_nonempty else None,'added_per_cap':avg(lambda x:x['added']),'removed_per_cap':avg(lambda x:x['removed']),'best_improved_mass':avg(lambda x:x['portfolio']['best']>x['B']['best']),'best_worsened_mass':avg(lambda x:x['portfolio']['best']<x['B']['best']),'extra_unsafe_mass':avg(lambda x:x['portfolio']['unsafe']>x['B']['unsafe']),'less_unsafe_mass':avg(lambda x:x['portfolio']['unsafe']<x['B']['unsafe'])}
    for md in ('anchor','B','portfolio'):
        q=avg(lambda x:x[md]['q']);bad=avg(lambda x:x[md]['unsafe']);hit=avg(lambda x:x[md]['covered']);opt=avg(lambda x:x[md]['optimal'])
        out[md]={'query_per_cap':q,'unsafe_query_per_cap':bad,'unsafe_query_ratio':bad/q if q else None,'hit_mass':hit,'opt_mass':opt,'opt_given_nonempty':opt/nonempty if nonempty else None,'miss_mass':avg(lambda x:x['N']>0 and not x[md]['covered']),'conditional_regret':avg(lambda x:x[md]['regret'])/hit if hit else None,'empty_query_mass':avg(lambda x:x['N']==0 and x[md]['q']>0)}
    return out
def main():
    cells={};allrows={k:[] for k in ('grid','continuum')}
    for p in 'np':
        d=pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv');cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))]
        for v in ('lowW','joint','random','lowVth','highVth'):
            old=v in ('lowW','joint','random');h=r.split(d,v) if old else (d.Vth0<=d.Vth0.quantile(.2) if v=='lowVth' else d.Vth0>=d.Vth0.quantile(.8))
            tr=d.loc[~h].copy();te=d.loc[h].sort_values('design_id').copy()
            assert set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,te[r.GEO].to_numpy())))
            pred=old_preds(p,v,te) if old else rebuild_preds(tr,te,cols)
            cell={}
            for kind in allrows:
                rows=view_rows(te,tr,pred,kind);allrows[kind].extend(rows);cell[kind]=summarize(rows,1)
            cells[p+'_'+v]=cell
    out={'cells':cells,'equal_cell':{k:summarize(v,len(cells)) for k,v in allrows.items()}}
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
