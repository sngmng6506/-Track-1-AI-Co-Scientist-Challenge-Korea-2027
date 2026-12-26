"""Locked local trust-region warm-start experiment; supplied helper model only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import copy, hashlib, importlib.util, json, sys, time, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import qmc
HERE=Path(__file__).resolve().parent
B=HERE.parent
P=B/'sram_pareto_search_20261226'
sp=importlib.util.spec_from_file_location('trust_base',P/'audit.py')
base=importlib.util.module_from_spec(sp);sys.modules[sp.name]=base;sp.loader.exec_module(base)
POP=8;TOTAL=32;NGEN=3;CAP=8192;N=2000
SOBOL=2026122609110;EVOL=2026122609111
DEV=(2026122609112,2026122609113)
HOLD=(2026122609114,2026122609115,2026122609116,2026122609117)
PRIMARY=tuple(base.PRIMARY);MODES=tuple(base.MODES)
THR=np.array([0.,0.,30.]); SCALE=np.array([5.,20.,20.,10.])
STRICT=np.array(base.old.THRESHOLDS['strict'],float)
ANC=None;DR=None;OLDTAPES=None;BIND=None
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def serial(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)
def hashv(v):return hashlib.sha256(serial(v).encode()).hexdigest()
def atomic(p,z):
    t=p.with_suffix('.tmp')
    with t.open('w') as f:
        f.write(json.dumps(z,indent=2,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    os.replace(t,p)
    fd=os.open(p.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def setup():
    global ANC,DR,OLDTAPES,BIND
    base.setup()
    assert len(PRIMARY)==2 and len(MODES)==3
    r=json.loads((base.HH/'PRIVATE_POLICY_LOCK.json').read_text())
    un=r['union'];mem=r['memberships']['reserve']
    # Prior dev.W has five transistor roles PG PD PU PD2 PU2;
    # helper takes the first three in order PU PD PG, exactly as H5h.
    ANC=np.array([np.r_[base.dev.X['geometry'][un[i]['cell']],base.dev.W[un[i]['area_index'],un[i]['cell']][[2,1,0]]] for i in mem],float)
    assert ANC.shape==(5,10) and len(set(map(tuple,ANC)))==5
    assert all(abs(100*(1-base.old.sram_area(*x[7:])/base.A0)-100*un[i]['saving'])<1e-10 for x,i in zip(ANC,mem))
    DR=np.r_[.03*np.diff(base.BOX,axis=1).ravel(),[.5]*3]
    oldr=json.loads((base.HH/'PRIVATE_panels.json').read_text())
    oldp=json.loads((P/'PRIVATE_PILOT.json').read_text())
    oldh=json.loads((P/'PRIVATE_HOLDOUT.json').read_text())
    racing=json.loads((B/'sram_pareto_budget_racing_20261226'/'PRIVATE_DECISION.json').read_text())
    OLDTAPES={r['tape'] for r in oldr if r['valid']}
    OLDTAPES.update(z['tape'] for rs in oldp['rows'].values() for r in rs for z in r['results'] if z['valid'])
    OLDTAPES.update(z['tape'] for z in oldh['records'] if z['valid'])
    OLDTAPES.add(racing['tape'])
    files=[HERE/'LOCK.md',HERE/'audit.py',base.HH/'PRIVATE_POLICY_LOCK.json',base.HH/'PRIVATE_panels.json',P/'audit.py',P/'LOCK_SOURCE.sha256',P/'PRIVATE_PILOT.json',P/'PRIVATE_HOLDOUT.json',B/'sram_pareto_budget_racing_20261226'/'PRIVATE_DECISION.json']
    BIND={p.name+str(i):sha(p) for i,p in enumerate(files)}
    cp=HERE/'PRIVATE_BINDING.json'
    if cp.exists():assert json.loads(cp.read_text())==BIND
    else:atomic(cp,BIND)
    return files
def decode(q):
    q=np.array(q,float); assert q.shape==(11,) and ((q>=0)&(q<=1)).all()
    a=min(int(q[0]*5),4)
    x=ANC[a]+(2*q[1:]-1)*DR
    assert (np.abs(x-ANC[a])<=DR+1e-12).all()
    if not ((x[:7]>=base.BOX[:,0])&(x[:7]<=base.BOX[:,1])).all():return None,'geo_bounds'
    w=x[7:];lo,hi=base.old.BOUNDS['W']
    if not ((w>=lo)&(w<=hi)).all():return None,'width_bounds'
    if not all(v[0] for v in base.old.valid_geometry(x[None,:7])):return None,'geom'
    area=100*(1-base.old.sram_area(*w)/base.A0)
    if not 0-1e-12<=area<=5+1e-12:return None,'area'
    nr=[float(base.nn_ratio(x[None,:7],w[j],p,base.PAR)[0]) for j,p in ((0,'p'),(1,'n'),(2,'n'))]
    if max(nr)>1+1e-12:return None,'support'
    return dict(q=q.tolist(),x=x.tolist(),area=float(area),nn_max=max(nr)),None
def proposal(stream,n,seen,stat):
    out=[]
    while len(out)<n:
        if stat['proposed']>=CAP:raise RuntimeError('input_proposal_cap')
        q=next(stream);stat['proposed']+=1
        r,why=decode(q)
        if r is None:stat[why]=stat.get(why,0)+1;continue
        key=tuple(r['x'])
        if key in seen:stat['duplicates']=stat.get('duplicates',0)+1;continue
        seen.add(key);out.append(r);stat['accepted']+=1
    return out
def evol(rows,pop,rng):
    rank,crowd=base.rank_crowd(rows,pop)
    def tournament():
        a,b=rng.choice(pop,size=2,replace=True)
        return min((int(a),int(b)),key=lambda i:(rank[i],-crowd[i],i))
    while True:
        a,b=np.array(rows[tournament()]['q']),np.array(rows[tournament()]['q'])
        loc=a[0] if rng.random()<.5 else b[0]
        if rng.random()<.1:loc=(int(rng.integers(5))+.5)/5
        z=rng.random(10);d=z*a[1:]+(1-z)*b[1:]
        d+=rng.normal(0,.16,size=10)*(rng.random(10)<.35)
        d=1-np.abs(np.mod(d,2)-1)
        yield np.r_[loc,d]
def environmental(rows,idx):
    r,c=base.rank_crowd(rows,idx)
    return sorted(idx,key=lambda i:(r[i],-c[i],i))[:POP]
class Cache:
    def __init__(self,ex):
        self.ex=ex;self.d=HERE/'PRIVATE_CALLS';self.d.mkdir(exist_ok=True)
        self.bind=hashv(BIND);self.retry_loaded=0;self.new=0;self.asked=0;self.used=set();self.tapes={}
        self.fresh={}
    def evaluate(self,rows,modes,seeds):
        jobs=[(r['x'],m,s,N) for r in rows for m in modes for s in seeds]
        keys=[hashv(j) for j in jobs];assert len(set(keys))==len(keys)
        receipts={};missing=[]
        for k,j in zip(keys,jobs):
            path=self.d/f'{k}.json'
            self.asked+=1
            if k not in self.used and path.exists():self.retry_loaded+=1
            self.used.add(k)
            if path.exists():
                r=json.loads(path.read_text());assert r['binding']==self.bind and serial(r['job'])==serial(j)
                receipts[k]=r['result']
            else:missing.append((k,j))
        for (k,j),r in zip(missing,self.ex.map(base.job,[j for _,j in missing],chunksize=1)):
            atomic(self.d/f'{k}.json',dict(binding=self.bind,job=j,result=r))
            receipts[k]=r;self.new+=1
            if self.new%16==0:print('NEW_HELPER_CALLS',self.new,'LOGICAL_REQUESTS',self.asked,flush=True)
        assert len(receipts)==len(keys)
        rec=[receipts[k] for k in keys]
        for j,r in zip(jobs,rec):
            if r['valid']:
                s=j[2];h=r['tape']
                assert h not in OLDTAPES
                if s in self.tapes:assert self.tapes[s]==h
                else:
                    assert h not in self.tapes.values()
                    self.tapes[s]=h
        out=[]
        n=len(modes)*len(seeds)
        for i,r in enumerate(rows):
            rr=rec[i*n:(i+1)*n]
            a=copy.deepcopy(r);a['records']=rr;a['valid']=all(z['valid'] for z in rr)
            if a['valid']:
                zz=np.array([z['metric'] for z in rr]).reshape(len(modes),len(seeds),3)
                a['mode_seed_metrics']=zz.tolist()
                pi=[modes.index(m) for m in PRIMARY]
                val=zz[pi].min((0,1));o=np.r_[a['area'],val-THR]/SCALE
                a.update(raw=bool((val>=THR).all()),violation=float(np.maximum(-o[1:],0).sum()),objective=o.tolist(),worst_metrics=val.tolist())
            else:a.update(raw=False,violation=1e9,objective=[-1e9]*4)
            out.append(a)
        return out
def policy_metrics(rows,modes,seeds,area_floor=None):
    valid=[r for r in rows if r['valid']]
    assert len(valid)==len(rows)
    z=np.array([r['mode_seed_metrics'] for r in rows]);ar=np.array([r['area'] for r in rows]);pi=[modes.index(m) for m in PRIMARY]
    raw=(z>=THR).all(-1);strict=(z>=STRICT).all(-1);pr=raw[:,pi,:].all(1);fixed=pr.all(1)
    best=np.where(pr,ar[:,None],0).max(0)
    margin=z[:,pi,:,:2].min((1,2,3))
    comparable=fixed&(ar>=area_floor-1e-12) if area_floor is not None else fixed
    return dict(count=len(rows),valid=len(valid),raw_joint_by_tape=pr.sum(0).tolist(),
        coverage=int(pr.any(0).sum()),fixed_raw_all_preferred=int(fixed.sum()),best_fixed_area_pct=float(np.where(fixed,ar,0).max()),
        best_area_by_tape_pct=best.tolist(),worst_best_area_pct=float(best.min()),
        comparable_min_margin_max_mV=float(margin[comparable].max()) if comparable.any() else None,
        comparable_rows=int(comparable.sum()),
        preferred_strict_with_area=int((strict[:,pi,:].all((1,2))&(ar>=2.5-1e-12)).sum()),
        all_mode_strict_count=int(strict.all((1,2)).sum()),all_mode_raw_count=int(raw.all((1,2)).sum()),
        old_guard_count=int((strict.all((1,2))&(ar>=2.5-1e-12)).sum()) if len(modes)==3 else None,
        raw_naive_counts=raw[:,[i for i,m in enumerate(modes) if m not in PRIMARY],:].sum(0).tolist() if len(modes)==3 else None)
def compare(policies,modes,seeds,holdout=False):
    stats={k:policy_metrics(v,modes,seeds) for k,v in policies.items()}
    area_floor=max(stats[k]['best_fixed_area_pct'] for k in ('anchors','sobol'))
    stats={k:policy_metrics(v,modes,seeds,area_floor) for k,v in policies.items()}
    a=stats['pareto'];refs=[stats[k] for k in ('anchors','sobol')]
    cov=a['coverage']>=max(r['coverage'] for r in refs)
    no_loss=a['best_fixed_area_pct']>=area_floor-1e-12
    area_gain=a['best_fixed_area_pct']>=area_floor+.25-1e-12
    ss=[r['comparable_min_margin_max_mV'] for r in stats.values()]
    slack_gain=all(v is not None for v in ss) and a['comparable_min_margin_max_mV']>=max(r['comparable_min_margin_max_mV'] for r in refs)+2-1e-12
    strict_nonregress=not holdout or a['all_mode_strict_count']>=max(r['all_mode_strict_count'] for r in refs)
    gate=bool(a['fixed_raw_all_preferred']>0 and cov and strict_nonregress and (area_gain or (no_loss and slack_gain)))
    return dict(policies=stats,area_floor_pct=area_floor,coverage_nonregress=bool(cov),area_nonregress=bool(no_loss),
        area_gain_pass=bool(area_gain),slack_gain_pass=bool(slack_gain),strict_nonregress=bool(strict_nonregress),gate=gate)
def safe_line(rows):
    return base.line(rows)
def main():
    start=time.monotonic();files=setup();before=[sha(f) for f in files]
    c=[]
    for i in range(5):
        r,why=decode(np.r_[(i+.5)/5,np.full(10,.5)])
        assert why is None and np.array_equal(np.array(r['x']),ANC[i]);c.append(r)
    q=iter(qmc.Sobol(11,scramble=True,seed=SOBOL).random_base2(13))
    seen=set(tuple(r['x']) for r in c);st=dict(proposed=0,accepted=0)
    c+=proposal(q,3,seen,st)
    ss=st.copy();ps=st.copy();sseen=seen.copy();pseen=seen.copy()
    sob=proposal(q,24,sseen,ss)
    print('INPUT_WARM_START_LOCKED',flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        cache=Cache(ex)
        initial=cache.evaluate(c,PRIMARY,DEV);print('COMMON8',safe_line(initial),flush=True)
        sb=copy.deepcopy(initial)+cache.evaluate(sob,PRIMARY,DEV);print('SOBOL32',safe_line(sb),flush=True)
        pa=copy.deepcopy(initial);pop=list(range(POP));rng=np.random.default_rng(EVOL)
        for g in range(NGEN):
            new=proposal(evol(pa,pop,rng),POP,pseen,ps);i=len(pa)
            pa+=cache.evaluate(new,PRIMARY,DEV)
            pop=environmental(pa,pop+list(range(i,i+POP)))
            print('PARETO',len(pa),safe_line(pa),flush=True)
        assert len(sb)==len(pa)==TOTAL and all(a['x']==b['x'] for a,b in zip(sb[:8],pa[:8]))
        sel=dict(anchors=list(range(5)),sobol=base.choose(sb),pareto=base.choose(pa))
        rows=dict(anchors=sb[:5],sobol=sb,pareto=pa)
        private=dict(rows=rows,selected=sel,prefilter=dict(sobol=ss,pareto=ps),binding=BIND)
        if (HERE/'PRIVATE_DISCOVERY.json').exists():assert json.loads((HERE/'PRIVATE_DISCOVERY.json').read_text())==private
        else:atomic(HERE/'PRIVATE_DISCOVERY.json',private)
        pp={name:[rows[name][i] for i in I] for name,I in sel.items()}
        actual_dev=len(cache.used)
        crossarm=len(set(map(lambda r:tuple(r['x']),sb))&set(map(lambda r:tuple(r['x']),pa)))
        assert actual_dev==4*(2*TOTAL-crossarm) and len(cache.tapes)==2
        summary=dict(scope='same-budget full2000 warm-start local constrained MOEA; exploratory frozen-model decision only; no new training or official score or adoption',
            charged_rows_each=TOTAL,charged_helper_calls_each=TOTAL*4,common_initial=8,exact_H5h_anchors=5,crossarm_overlap=crossarm,
            actual_discovery_helper_calls=actual_dev,actual_discovery_draw_memberships=N*actual_dev,development_fresh_tapes=2,
            old_guard_changed=False,adopted=False,prefilter=dict(sobol=ss,pareto=ps),discovery_curves={k:{str(n):safe_line(v[:n]) for n in (8,16,24,32)} for k,v in rows.items() if k!='anchors'},
            invalid_discovery_calls=sum(not json.loads((cache.d/f'{k}.json').read_text())['result']['valid'] for k in cache.used),confirmation=None)
        if summary['invalid_discovery_calls']:
            summary['gate']='HOLD_INVALID_AND_STOP'
        else:
            cmp=compare(pp,PRIMARY,DEV);summary.update(discovery=cmp,gate='HOLD_DEVELOPMENT_STOP')
            lock={k:[r['x'] for r in v] for k,v in pp.items()}
            if (HERE/'PRIVATE_SELECTION.json').exists():assert json.loads((HERE/'PRIVATE_SELECTION.json').read_text())==lock
            else:atomic(HERE/'PRIVATE_SELECTION.json',lock)
            print('DISCOVERY_GATE',json.dumps(cmp),flush=True)
            atomic(HERE/'public_summary.json',summary)
            if cmp['gate']:
                union=[];mp={};idx={}
                for k,v in pp.items():
                    idx[k]=[]
                    for r in v:
                        x=tuple(r['x'])
                        if x not in mp:mp[x]=len(union);union.append(r)
                        idx[k].append(mp[x])
                hh=cache.evaluate(union,MODES,HOLD)
                atomic(HERE/'PRIVATE_HOLDOUT.json',dict(rows=hh,indices=idx))
                h=dict(unique_rows=len(union),helper_calls=len(union)*12,draw_memberships=len(union)*12*N,
                    invalid=sum(not a['valid'] for a in hh))
                assert len(cache.tapes)==6
                if h['invalid']:summary['gate']='HOLD_INVALID_CONFIRMATION'
                else:
                    cc=compare({k:[hh[i] for i in ix] for k,ix in idx.items()},MODES,HOLD,True)
                    h.update(confirmation=cc);summary['gate']='PASS_CONDITIONAL_ONLY' if cc['gate'] else 'HOLD_CONFIRMATION_STOP'
                summary['confirmation']=h
        assert before==[sha(f) for f in files]
        summary.update(prior_inputs_unchanged=True,new_completed_calls=cache.new,unique_completed_receipts=len(cache.used),resume_cache_loaded=cache.retry_loaded,wall_seconds=time.monotonic()-start)
        atomic(HERE/'public_summary.json',summary)
        print('FINAL',json.dumps(summary,allow_nan=False),flush=True)
if __name__=='__main__':main()
