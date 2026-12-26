"""Equal-budget constrained NSGA-II-style vs Sobol, supplied helper only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys, json, time, copy, hashlib, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import qmc
HERE=Path(__file__).resolve().parent; B=HERE.parent
HH=B/'sram_pg_reserve_policy_20261226';sys.path.insert(0,str(HH))
import reserve_policy as hp
dev=hp.dev;old=hp.old
from pool import setup_nn,nn_ratio
from mbcfet_kit.compact import S_SP,SPEC
from mbcfet_kit.variation import sram_mc,mean_minus_6sigma
MODES=hp.MODES;PRIMARY=hp.PRIMARY
POP=16;NGEN=3;TOTAL=64;CAP=8192
PILOTSEED=2026122691;HOLDSEEDS=(2026122692,2026122693,2026122694,2026122695)
SOBOLSEED=2026122697;EVOLSEED=2026122698
PILOTN=256;HOLDN=2000
SCALE=np.array([5,20,20,10.]);THR=np.array([0,0,30.])
GEOM=PAR=None;BOX=None;MODEL=None
REF=SPEC['reference_sram']
A0=old.A0
WSUM=REF['W_PU']+max(REF['W_PD'],REF['W_PG'])+1.5*S_SP
def sh(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(name,x): (HERE/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def setup():
    global GEOM,PAR,BOX,MODEL
    for d in [HH,dev.HERE]:
        for line in (d/'INPUT_LOCK.sha256').read_text().splitlines():
            h,p=line.split(maxsplit=1);assert sh(d/p)==h
    dev.initialize();MODEL=dev.MODEL
    lock=json.loads((HH/'PRIVATE_POLICY_LOCK.json').read_text())
    pol,uni,mem=hp.selections();assert pol==lock['policies'] and uni==lock['union'] and mem==lock['memberships']
    rr=[uni[i] for i in mem['reserve']]
    GEOM=np.stack([dev.X['geometry'][z['cell']] for z in rr]);assert GEOM.shape==(5,7)
    BOX=np.array([old.BOUNDS[k] for k in old.DEV_KEYS],float)
    _,PAR=setup_nn()
def decode(q):
    assert q.shape==(12,) and ((q>=0)&(q<=1)).all()
    a=min(int(q[0]*5),4);anc=GEOM[a];r=.12*(BOX[:,1]-BOX[:,0])
    lo=np.maximum(BOX[:,0],anc-r);hi=np.minimum(BOX[:,1],anc+r);g=lo+q[1:8]*(hi-lo)
    s=.05*q[8];target=WSUM*(1-s)-1.5*S_SP;wmin,wmax=old.BOUNDS['W']
    l=max(wmin,target-wmax);h=min(wmax,target-wmin)
    if l>h:return None,'role_interval'
    pu=l+(h-l)*q[9];mx=target-pu;small=wmin+(mx-wmin)*q[11]
    pd,pg=(mx,small) if q[10]<.5 else (small,mx)
    w=np.array([pu,pd,pg]);x=np.r_[g,w]
    if not (wmin-1e-12<=w.min() and w.max()<=wmax+1e-12):return None,'width'
    if not all(v[0] for v in old.valid_geometry(g[None])):return None,'geom'
    area=100*(1-old.sram_area(pu,pd,pg)/A0)
    assert abs(area-100*s)<1e-11
    if not 0-1e-12<=area<=5+1e-12:return None,'area'
    nr=[float(nn_ratio(g[None],w[j],p,PAR)[0]) for j,p in ((0,'p'),(1,'n'),(2,'n'))]
    if max(nr)>1+1e-12:return None,'support'
    return (x,float(area),max(nr)),None
def proposals(stream,n,seen,stats):
    ans=[]
    while len(ans)<n:
        if stats['proposed']>=CAP:raise RuntimeError('PREFILTER_CAP')
        q=np.array(next(stream),float);stats['proposed']+=1
        cand,why=decode(q)
        if cand is None:stats[why]=stats.get(why,0)+1;continue
        x,area,nr=cand;b=x.tobytes()
        if b in seen:stats['duplicates']=stats.get('duplicates',0)+1;continue
        seen.add(b);ans.append(dict(q=q.tolist(),x=x.tolist(),area=area,nn_max=nr));stats['accepted']+=1
    return ans
class Inspect:
    def __init__(self,model,n):
        self.m=model;self.n=n;self.i=0;self.tape=hashlib.sha256();self.exit=np.zeros(n,bool)
    def __call__(self,d,p,var):
        assert p==old.POL[self.i];self.i+=1
        for k in ('dLg','dTsh','dW','dTis','zvt'):
            z=np.asarray(var[k],dtype='<f8');assert z.shape==(self.n,) and np.isfinite(z).all();self.tape.update(z.tobytes())
        for k in ('Lg','Tsh','W','Tis'):
            v=d[k]+var['d'+k];lo,hi=old.BOUNDS[k];self.exit|=(v<lo)|(v>hi)
        return self.m(d,p,var)
def job(args):
    x,mode,seed,n=args;x=np.array(x)
    m=copy.copy(MODEL);m.avt_mode=mode;m.avt=dev.A[mode].copy()
    obs=Inspect(m,n);g=dict(zip(old.DEV_KEYS,x[:7]));pu,pd,pg=x[7:]
    try:
        y=sram_mc(obs,g,float(pu),float(pd),float(pg),n,np.random.default_rng(seed))
        assert obs.i==5 and all(np.asarray(v).shape==(n,) and np.isfinite(v).all() for v in y.values())
        assert np.array_equal(y['rm'],y['vm']-y['v0']) and np.array_equal(y['wm'],y['vm']-y['vw']) and (y['iread']>=0).all()
        z=[1e3*mean_minus_6sigma(y['rm']),1e3*mean_minus_6sigma(y['wm']),1e6*np.median(y['iread'])]
        assert np.isfinite(z).all()
        return dict(valid=True,metric=z,tape=obs.tape.hexdigest(),box_exit=int(obs.exit.sum()))
    except (ValueError,AssertionError,FloatingPointError,OverflowError) as e:
        return dict(valid=False,error=type(e).__name__)
def pilot(cands,ex,tape):
    jobs=[(r['x'],m,PILOTSEED,PILOTN) for r in cands for m in PRIMARY]
    zz=list(ex.map(job,jobs,chunksize=2))
    for r,z in zip(cands,[zz[i:i+2] for i in range(0,len(zz),2)]):
        valid=all(x['valid'] for x in z)
        r.update(valid=valid,results=z)
        if not valid:r.update(raw=False,violation=1e9,objective=[-1e9]*4);continue
        if tape[0] is None:tape[0]=z[0]['tape']
        assert all(x['tape']==tape[0] for x in z)
        val=np.min([x['metric'] for x in z],axis=0);o=np.r_[r['area'],val-THR]/SCALE
        r.update(raw=bool((val>=THR).all()),violation=float(np.maximum(-o[1:],0).sum()),objective=o.tolist(),worst_metrics=val.tolist())
    return cands
def dominates(a,b):
    if a['valid']!=b['valid']:return a['valid']
    if not a['valid']:return False
    if a['raw']!=b['raw']:return a['raw']
    if not a['raw'] and a['violation']!=b['violation']:return a['violation']<b['violation']
    x=np.array(a['objective']);y=np.array(b['objective'])
    return bool((x>=y).all() and (x>y).any())
def rank_crowd(rows,idx):
    n=len(idx);dest=[[] for _ in range(n)];num=np.zeros(n,int)
    for i in range(n):
        for j in range(i):
            if dominates(rows[idx[i]],rows[idx[j]]):dest[i].append(j);num[j]+=1
            elif dominates(rows[idx[j]],rows[idx[i]]):dest[j].append(i);num[i]+=1
    fronts=[];fr=np.flatnonzero(num==0).tolist()
    while fr:
        fronts.append(fr);new=[]
        for i in fr:
            for j in dest[i]:
                num[j]-=1
                if num[j]==0:new.append(j)
        fr=sorted(new)
    assert sum(map(len,fronts))==n
    r={};c={}
    for k,f in enumerate(fronts):
        ff=[idx[i] for i in f];obj=np.array([rows[i]['objective'] for i in ff]);dist=np.zeros(len(ff))
        if len(ff)<=2:dist[:]=np.inf
        else:
            for q in range(4):
                jj=np.argsort(obj[:,q],kind='stable');span=obj[jj[-1],q]-obj[jj[0],q]
                if span<=0:continue
                dist[jj[0]]=dist[jj[-1]]=np.inf
                dist[jj[1:-1]]+=(obj[jj[2:],q]-obj[jj[:-2],q])/span
        for i,z in zip(ff,dist):r[i]=k;c[i]=float(z)
    return r,c
def select_population(rows,idx):
    r,c=rank_crowd(rows,idx);return sorted(idx,key=lambda i:(r[i],-c[i],i))[:POP]
def evo_stream(rows,pop,rng):
    r,c=rank_crowd(rows,pop)
    def tour():
        a,b=rng.choice(pop,size=2,replace=True);return min((int(a),int(b)),key=lambda i:(r[i],-c[i],i))
    while True:
        a,b=np.array(rows[tour()]['q']),np.array(rows[tour()]['q'])
        z=rng.random(12);q=z*a+(1-z)*b;mask=rng.random(12)<.35
        q+=rng.normal(0,.13,size=12)*mask
        q=1-np.abs(np.mod(q,2)-1)
        yield q
def frontier(p):
    if not len(p):return p
    return np.array([r for i,r in enumerate(p) if not np.any(np.all(p>=r,axis=1)&np.any(p>r,axis=1))])
def hv(p):
    p=np.asarray(p,float)
    if not len(p):return 0.
    p=p[(p>0).all(1)]
    if not len(p):return 0.
    p=frontier(p);d=p.shape[1]
    if d==1:return float(p.max())
    v=sorted(set(p[:,0]));a=0.;out=0.
    for b in v:out+=(b-a)*hv(p[p[:,0]>=b,1:]);a=b
    return float(out)
def line(rows):
    rs=[r for r in rows if r['raw']];p=np.array([r['objective'] for r in rs])
    return {'evaluated':len(rows),'valid':sum(r['valid'] for r in rows),'raw_feasible':len(rs),'best_area_pct':max([r['area'] for r in rs]+[0.]),'hv':hv(p),'pareto_raw_count':len(frontier(p)),'strict_both_modes_area_old':sum(r.get('area',0)>=2.5-1e-12 and r['raw'] and (np.array(r['worst_metrics'])>=old.THRESHOLDS['strict']).all() for r in rows)}
def choose(rows):
    pool=[i for i,r in enumerate(rows) if r['raw']];out=[]
    if pool:
        i=min(pool,key=lambda i:(-rows[i]['area'],i));out.append(i);pool.remove(i)
    if pool:
        i=min(pool,key=lambda i:(-min(rows[i]['objective'][1:]),-rows[i]['area'],i));out.append(i);pool.remove(i)
    while pool and len(out)<5:
        i=min(pool,key=lambda i:(-min(np.linalg.norm(np.array(rows[i]['objective'])-rows[j]['objective']) for j in out),-rows[i]['area'],i));out.append(i);pool.remove(i)
    if len(out)<5:
        bad=[i for i in range(len(rows)) if i not in out]
        out+=sorted(bad,key=lambda i:(rows[i]['violation'],-rows[i]['area'],i))[:5-len(out)]
    assert len(out)==5 and len(set(out))==5
    return out
def holdout(rows,sel,ex):
    uni=[];mp={};inds={}
    for name,I in sel.items():
        inds[name]=[]
        for i in I:
            z=rows[name][i];k=tuple(z['x'])
            if k not in mp:mp[k]=len(uni);uni.append(z)
            inds[name].append(mp[k])
    jobs=[(r['x'],m,s,HOLDN) for r in uni for m in MODES for s in HOLDSEEDS]
    rec=list(ex.map(job,jobs,chunksize=1))
    writej('PRIVATE_HOLDOUT.json',{'uni':uni,'inds':inds,'modes':MODES,'seeds':HOLDSEEDS,'records':rec})
    out={'calls':len(rec),'draws':len(rec)*HOLDN,'unique_rows':len(uni),'invalid':sum(not r['valid'] for r in rec)}
    if out['invalid']:out['gate']='HOLD_INVALID';return out
    v=np.array([r['metric'] for r in rec]).reshape(len(uni),len(MODES),len(HOLDSEEDS),3)
    tapes=np.array([r['tape'] for r in rec]).reshape(len(uni),len(MODES),len(HOLDSEEDS));assert (tapes==tapes[0,0][None,None]).all() and len(set(tapes[0,0]))==len(HOLDSEEDS)
    pi=[MODES.index(m) for m in PRIMARY];agg={}
    for a,I in inds.items():
        z=v[I];ar=np.array([uni[i]['area'] for i in I])
        raw=(z>=old.THRESHOLDS['raw']).all(-1);strict=(z>=old.THRESHOLDS['strict']).all(-1);p=raw[:,pi].all(1)
        best=np.where(p,ar[:,None],0).max(0)
        agg[a]={'raw_preferred_by_tape':p.sum(0).tolist(),'raw_preferred_any_tapes':int(p.any(0).sum()),'raw_preferred_fixed_all_four':int(p.all(1).sum()),'best_area_by_tape_pct':best.tolist(),'best_area_mean_pct':float(best.mean()),'best_area_worst_pct':float(best.min()),'all12_raw':int(raw.all((1,2)).sum()),'all12_strict':int(strict.all((1,2)).sum()),'old_guard_count':int((strict.all((1,2))&(ar>=2.5-1e-12)).sum())}
    a,b=agg['pareto'],agg['sobol']
    gate=a['raw_preferred_any_tapes']>=b['raw_preferred_any_tapes'] and a['best_area_worst_pct']>=b['best_area_worst_pct']+.5 and a['all12_strict']>=b['all12_strict']
    out.update(policies=agg,gate='PASS_CONDITIONAL_ONLY' if gate else 'HOLD_CONFIRMATION_STOP')
    return out
def main():
    assert not (HERE/'PRIVATE_PILOT.json').exists()
    start=time.monotonic();setup();tape=[None]
    print('setup complete',time.monotonic()-start,flush=True)
    stream=iter(qmc.Sobol(12,scramble=True,seed=SOBOLSEED).random_base2(13))
    s={'proposed':0,'accepted':0};seen=set();init=proposals(stream,POP,seen,s)
    stat={k:s.copy() for k in ('sobol','pareto')};seen0=set(seen)
    sobnew=proposals(stream,TOTAL-POP,seen,stat['sobol'])
    rng=np.random.default_rng(EVOLSEED)
    with ProcessPoolExecutor(max_workers=4) as ex:
        a=pilot(init,ex,tape);print('initial16',line(a),'wall',time.monotonic()-start,flush=True)
        sb=copy.deepcopy(a)+pilot(sobnew,ex,tape);print('sobol64',line(sb),'wall',time.monotonic()-start,flush=True)
        pa=copy.deepcopy(a);pop=list(range(POP))
        for g in range(NGEN):
            nxt=proposals(evo_stream(pa,pop,rng),POP,seen0,stat['pareto']);k=len(pa);pa+=pilot(nxt,ex,tape);pop=select_population(pa,pop+list(range(k,k+POP)))
            print('pareto',len(pa),line(pa),'wall',time.monotonic()-start,flush=True)
        rows={'sobol':sb,'pareto':pa};assert all(len(z)==TOTAL for z in rows.values())
        sel={k:choose(v) for k,v in rows.items()}
        writej('PRIVATE_PILOT.json',{'rows':rows,'sel':sel,'stats':stat,'protocol_sha256':sh(HERE/'LOCK.md')})
        out={'scope':'frozen model-only constrained Pareto evolution vs same-budget Sobol, no new training labels, no actual yield/official points/adoption',
             'pilot_draws_per_call':PILOTN,'pilot_modes':list(PRIMARY),'unique_within_arm_candidates':TOTAL,
             'charged_calls_per_arm':TOTAL*2,'actual_helper_calls':(TOTAL*2-POP)*2,
             'actual_draws':(TOTAL*2-POP)*2*PILOTN,'prefilter':stat,'curves':{k:{str(n):line(v[:n]) for n in (16,32,48,64)} for k,v in rows.items()},
             'selected':{k:line([v[i] for i in sel[k]]) for k,v in rows.items()},'adopted':False}
        A=out['curves']['pareto']['64'];Z=out['curves']['sobol']['64']
        gate=A['valid']==Z['valid']==TOTAL and A['raw_feasible']>0 and (A['best_area_pct']>=Z['best_area_pct']+.5 or (Z['hv']>0 and A['hv']>=Z['hv']*1.25 and A['best_area_pct']>=Z['best_area_pct']))
        out['pilot_gate']=bool(gate);out['gate']='HOLD_PILOT_STOP';out['holdout']=None
        writej('public_summary.json',out)
        if gate:
            print('LOCKED_HOLDOUT_GATE_PASS',flush=True);out['holdout']=holdout(rows,sel,ex);out['gate']=out['holdout']['gate']
        out['wall_seconds']=time.monotonic()-start;writej('public_summary.json',out);print(json.dumps(out,indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
