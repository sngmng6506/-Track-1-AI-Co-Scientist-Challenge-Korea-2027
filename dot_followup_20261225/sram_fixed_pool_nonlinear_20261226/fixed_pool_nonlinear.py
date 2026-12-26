"""Exact supplied-helper screen, immutable previously defined 282-row pool."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,copy,time
import numpy as np
HERE=Path(__file__).resolve().parent; B=HERE.parent
sys.path[:0]=[str(B/k) for k in ('sram_supported_pool','sram_nonlinear_mc','task1_vt_offset')]
import evaluate as old
from pool import DEV_KEYS,AREAS,BOUNDS,setup_nn,nn_ratio,A0,valid_geometry,sram_area
import offset_checkpoint_export as ck
from mbcfet_kit.compact import sram_metrics
from mbcfet_kit.variation import sram_mc,mean_minus_6sigma,MC_MAX
POL=('n','n','p','n','p')
PSEED=2026122607; HSEEDS=(2026122608,2026122609,2026122610,2026122611)
NPILOT=256; NH=2000
FULL='full_geometry_residual'; KIT='kit_area'; UPPER='upper_marginal_nested_bc_p95_scenario'; MODES=(FULL,KIT,UPPER)
STRICT=np.array([8.,8.,31.]); RAW=np.array([0.,0.,30.]); SCALES=np.array([3.,3.,1.])
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(d,w,r): return hashlib.sha256(b'ASK2027-fixed-nonlinear-v1'+np.ascontiguousarray(np.r_[d,w,r],dtype='<f8').tobytes()).hexdigest()
def score(a):return np.min((np.asarray(a)-STRICT)/SCALES,axis=-1)
def passing(a,t=STRICT):return bool(np.all(np.asarray(a)>=t))
def stat(v):
    z=np.asarray(v,float)
    if not z.size:return None
    assert np.isfinite(z).all()
    return dict(mean=float(z.mean()),min=float(z.min()),median=float(np.median(z)),max=float(z.max()))
def metrics_summary(v):
    v=np.asarray(v,float)
    return {key:stat(v[:,j]) if len(v) else None for j,key in enumerate(('RM6_mV','WM6_mV','Iread_uA'))}
def write_private(obj): (HERE/'PRIVATE_results.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
class Audit:
    def __init__(self,model,n):
        self.m=model;self.n=n;self.calls=0;self.h=hashlib.sha256();self.mask=np.zeros(n,bool)
    def __call__(self,d,typ,var):
        assert typ==POL[self.calls];self.calls+=1
        for k in ('dLg','dTsh','dW','dTis','zvt'):
            z=np.ascontiguousarray(var[k],dtype='<f8');assert z.shape==(self.n,) and np.isfinite(z).all()
            self.h.update(z.tobytes())
        for k in ('Lg','Tsh','W','Tis'):
            v=d[k]+var['d'+k];lo,hi=BOUNDS[k];self.mask|=(v<lo)|(v>hi)
        return self.m(d,typ,var)
def main():
    now=time.monotonic();inputhash={}
    assert not (HERE/'public_summary.json').exists() and not (HERE/'PRIVATE_results.json').exists()
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1)
        assert sha(HERE/p)==h,p;inputhash[p]=h
    assert len(set((PSEED,*HSEEDS)))==5 and MC_MAX==NH
    groups,G,W,R,geo=old.setup();N=len(W);X=np.column_stack([G[k] for k in DEV_KEYS]);assert N==282
    prior=json.loads((B/'sram_supported_pool'/'aggregate.json').read_text());assert geo==prior['geometry_summary']
    assert np.allclose(1-sram_area(W[:,2],W[:,1],W[:,0])/A0,R,atol=1e-12,rtol=0)
    assert (R>=.025-1e-12).all() and np.array_equal(W[:,1],W[:,3]) and np.array_equal(W[:,2],W[:,4])
    bounds,proc=valid_geometry(X);assert (bounds&proc).all()
    lo,hi=BOUNDS['W'];assert ((W>=lo)&(W<=hi)).all()
    raw,params=setup_nn()
    nn_ratios=np.column_stack([nn_ratio(X,W[:,j],p,params) for j,p in enumerate(POL)])
    eligible=(nn_ratios<=1+1e-12).all(axis=1)
    assert np.array_equal(eligible,np.concatenate([z['support_nn_both'] for z in groups.values()]))
    area_id=np.argmin(abs(R[:,None]-AREAS[None,:]),axis=1);assert np.max(abs(R-AREAS[area_id]))<1e-12
    areas=[str(float(a)) for a in AREAS]
    d=[digest(X[i],W[i],R[i]) for i in range(N)];assert len(set(d))==N
    source,meta,checkpoint=ck.load(B/'task1_vt_offset'/'checkpoint_private')
    A={m:prior['results'][m]['avt_V_um'] for m in MODES};assert A[KIT]==source.kit_area
    models={}
    for m in MODES:
        b=copy.copy(source);b.avt_mode=m;b.avt=A[m].copy();models[m]=b
    ds=[dict(G,W=W[:,i]) for i in range(5)]
    base=[source(a,p) for a,p in zip(ds,POL)];nom=sram_metrics(*base)
    base_full=[models[FULL](a,p) for a,p in zip(ds,POL)]
    assert all(np.array_equal(a[k],b[k]) for a,b in zip(base,base_full) for k in a)
    geom=old.calc(source,ds,base,list(range(4)));zvt=old.calc(models[FULL],ds,base_full,[4])
    m6={m:nom[m]-6*np.linalg.norm(np.concatenate((geom[m],zvt[m]),axis=2).reshape(N,25),axis=1) for m in ('rm','wm')}
    fd=np.column_stack([m6['rm']*1e3,m6['wm']*1e3,nom['iread']*1e6])
    assert np.isfinite(fd).all()
    fd_pass=np.all(fd>=STRICT,axis=1)
    parity=0.0
    for name,v in groups.items():
        j=v['newidx'];arch=prior['results'][FULL]['arms'][name]
        assert int(fd_pass[j].sum())==arch['strict'] and int((fd_pass[j]&eligible[j]).sum())==arch['strict_both_nn_supported']
        for i,k in enumerate(('rm6_mV','wm6_mV','nominal_iread_uA')):
            new=old.summary(fd[j,i])
            parity=max(parity,max(abs(new[a]-arch[k][a]) for a in new))
    assert parity<=1e-8 and fd_pass.sum()==5 and (fd_pass&eligible).sum()==5
    historical=np.load(B/'sram_supported_pool'/'private_full_residual_fd_passes.npz',allow_pickle=False)
    J=np.flatnonzero(fd_pass);assert np.array_equal(X[J],historical['geometry']) and np.array_equal(W[J],historical['widths'])
    assert np.max(abs(fd[J]-historical['full_fd_metrics']*np.array([1e3,1e3,1e6])))<=1e-8
    private={'scope':'PRIVATE aggregate source rows by old index only; no coordinates','N':N,'fd':fd.tolist(),'eligible':eligible.tolist(),'area_id':area_id.tolist(),'source_hash':sha(__file__),'lock_hash':sha(HERE/'LOCK.md'),'pilot':{},'shortlist':None,'confirmation':[],'state':'SCREEN_STARTED'}
    write_private(private)
    print('READY',N,'eligible',int(eligible.sum()),'old fd strict',int(fd_pass.sum()),'max parity',parity,'wall',time.monotonic()-now,flush=True)
    tape={};attempt={'pilot':0,'confirm_full':0,'confirm_kit_area':0,'confirm_upper':0};invalid=[]
    def call(i,m,seed,n,stage):
        attempt[stage]+=1
        rec={'index':int(i),'mode':m,'seed':int(seed),'n':n,'stage':stage,'valid':False}
        try:
            au=Audit(models[m],n);des=dict(zip(DEV_KEYS,X[i].tolist()));w=W[i]
            M=sram_mc(au,des,float(w[2]),float(w[1]),float(w[0]),n,np.random.default_rng(seed))
            assert au.calls==5 and all(np.asarray(z).shape==(n,) and np.isfinite(z).all() for z in M.values())
            assert np.array_equal(M['wm'],M['vm']-M['vw']) and np.array_equal(M['rm'],M['vm']-M['v0'])
            assert np.all(M['iread']>=0)
            h=au.h.hexdigest();key=(seed,n)
            if key in tape: assert h==tape[key]
            else:tape[key]=h
            v=np.array([1e3*mean_minus_6sigma(M['rm']),1e3*mean_minus_6sigma(M['wm']),1e6*np.median(M['iread'])]);assert np.isfinite(v).all()
            rec.update(valid=True,metrics=v.tolist(),strict=passing(v),raw=passing(v,RAW),support_exit_count=int(au.mask.sum()))
        except (ValueError,AssertionError,FloatingPointError,OverflowError) as exc:
            rec['invalid_reason']=type(exc).__name__;invalid.append({'stage':stage,'kind':type(exc).__name__})
        return rec
    pilot_idx=np.flatnonzero(eligible);pilot_v=np.full((N,3),np.nan)
    for k,i in enumerate(pilot_idx):
        r=call(i,FULL,PSEED,NPILOT,'pilot');private['pilot'][str(i)]=r
        if not r['valid']:
            private['state']='HOLD_INVALID_PILOT';write_private(private)
            (HERE/'public_summary.json').write_text(json.dumps({'scope':'locked partial run; fail closed on invalid row','gate':'HOLD_INVALID','stage_attempts':attempt,'invalid':invalid,'selected':0},indent=2)+'\n');return
        pilot_v[i]=r['metrics']
        if (k+1)%40==0:print('PILOT',k+1,'/',len(pilot_idx),'wall',time.monotonic()-now,flush=True)
    def choose(indices,scorearr):
        return sorted(map(int,indices),key=lambda j:(-float(scorearr[j]),d[j],j))[:2]
    pv=score(pilot_v);fv=score(fd)
    direct={a:choose(np.flatnonzero(eligible&~fd_pass&(area_id==j)),pv) for j,a in enumerate(areas)}
    comparator={a:choose(np.flatnonzero(eligible&(area_id==j)),fv) for j,a in enumerate(areas)}
    arms={'direct_fd_reject':sum(direct.values(),[]),'fd_comparator':sum(comparator.values(),[])}
    U=sorted(set(arms['direct_fd_reject']+arms['fd_comparator']));assert len(U)<=12 and all(eligible[U]) and not fd_pass[arms['direct_fd_reject']].any()
    locked={'direct':direct,'comparator':comparator,'union':U,'score_formula':'min((RM6−8)/3,(WM6−8)/3,(Iread−31)/1)','confirmation_seeds':HSEEDS}
    pp=HERE/'PRIVATE_SHORTLIST_LOCK.json';assert not pp.exists();pp.write_text(json.dumps(locked,sort_keys=True,indent=2)+'\n')
    private['shortlist']=locked;private['shortlist_sha256']=sha(pp);private['state']='SHORTLIST_FROZEN';write_private(private)
    print('SHORTLIST_FROZEN','direct',len(arms['direct_fd_reject']),'fd',len(arms['fd_comparator']),'unique',len(U),'overlap',len(set(arms['direct_fd_reject'])&set(arms['fd_comparator'])),'wall',time.monotonic()-now,flush=True)
    conf={i:{m:[] for m in MODES} for i in U}
    def save_conf(rec):
        private['confirmation'].append(rec);write_private(private)
    abort=False
    survivors=[];admitted=[]
    for i in U:
        for seed in HSEEDS:
            r=call(i,FULL,seed,NH,'confirm_full');conf[i][FULL].append(r);save_conf(r)
            if not r['valid']:abort=True;break
        if abort:break
        if len(conf[i][FULL])==4 and all(r['strict'] for r in conf[i][FULL]):survivors.append(i)
    if not abort:
        for i in survivors:
            okay=True
            for mode,stage in [(KIT,'confirm_kit_area'),(UPPER,'confirm_upper')]:
                for seed in HSEEDS:
                    r=call(i,mode,seed,NH,stage);conf[i][mode].append(r);save_conf(r)
                    if not r['valid']:abort=True;okay=False;break
                    if not r['strict']:okay=False;break
                if not okay:break
            if okay:admitted.append(i)
            if abort:break
    private['state']='HOLD_INVALID' if abort else 'COMPLETE';write_private(private)
    private_hash=sha(HERE/'PRIVATE_results.json')
    def summarize_arm(indices):
        I=list(indices)
        ps=[private['pilot'][str(i)] for i in I]
        def stage(mode):
            rows=[r for i in I for r in conf[i][mode]]; good=[r for r in rows if r['valid']]
            return {'attempted':len(rows),'valid':len(good),'strict_seed_rows':sum(r['strict'] for r in good),'raw_seed_rows':sum(r['raw'] for r in good),
                    'all_four_strict':sum(len(conf[i][mode])==4 and all(r.get('strict',False) for r in conf[i][mode]) for i in I),
                    'all_four_raw':sum(len(conf[i][mode])==4 and all(r.get('raw',False) for r in conf[i][mode]) for i in I),
                    'none_evaluated':sum(not conf[i][mode] for i in I),'metrics':metrics_summary([r['metrics'] for r in good])}
        wm_diff=[r['metrics'][1]-fd[i,1] for i in I for r in conf[i][FULL] if r['valid']]
        pp_diff=[r['metrics'][1]-pilot_v[i,1] for i in I for r in conf[i][FULL] if r['valid']]
        return {'selected_count':len(I),'fd_strict_selected_count':int(fd_pass[I].sum()),'pilot_strict':sum(r['strict'] for r in ps),'pilot_raw':sum(r['raw'] for r in ps),
                'selection_counts_by_area':{a:sum(area_id[i]==j for i in I) for j,a in enumerate(areas)},
                'full_residual':stage(FULL),'kit_area':stage(KIT),'upper_adverse':stage(UPPER),
                'confirmation_full_residual_WM6_minus_FD_mV':stat(wm_diff),'confirmation_full_residual_WM6_minus_pilot_mV':stat(pp_diff),
                'full_residual_survivors':sum(i in survivors for i in I),'strict_all_modes_and_tapes':sum(i in admitted for i in I)}
    ep=pilot_v[pilot_idx];p_pass=np.all(ep>=STRICT,axis=1);p_raw=np.all(ep>=RAW,axis=1)
    pp_fd=fd_pass[pilot_idx]
    cost={k:int(v*(NPILOT if k=='pilot' else NH)) for k,v in attempt.items()};assert sum(cost.values())<=360192
    result={'scope':'Unchanged historical 282-row pool, filtered by nominal all-role support. Direct exact supplied nonlinear helper screening and independent fixed confirmation tapes, model conditional not physical validation or global feasibility. No fitting, new geometry, promotion or actual yield claim.',
            'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'input_hashes':{Path(p).name:h for p,h in inputhash.items()},
            'checkpoint_validation':{'strict_loader_passed':True,'no_model_fit':True,'max_fd_history_abs_delta_mV_or_uA':parity,'five_exact_prior_fd_passes':True},
            'total_legal':N,'eligible_nominal_support':int(eligible.sum()),'excluded_support':int((~eligible).sum()),'eligible_by_area':{a:int((eligible&(area_id==j)).sum()) for j,a in enumerate(areas)},
            'pilot_seed':PSEED,'holdout_seeds':HSEEDS,'pilot_n':NPILOT,'holdout_n':NH,
            'pilot':{'all_eligible':len(pilot_idx),'strict':int(p_pass.sum()),'raw':int(p_raw.sum()),'fd_strict':int(pp_fd.sum()),'strict_nl_old_fd_reject':int((p_pass&~pp_fd).sum()),'strict_fd_only':int((~p_pass&pp_fd).sum()),
                     'actual_metrics':metrics_summary(ep),'fd_metrics':metrics_summary(fd[pilot_idx])},
            'selection_overlap':len(set(arms['direct_fd_reject'])&set(arms['fd_comparator'])),'unique_confirmation_rows':len(U),
            'arms':{k:summarize_arm(v) for k,v in arms.items()},'union':summarize_arm(U),
            'objects_frozen_before_confirmation':True,'all_strict_gate_pass_rows':len(admitted) if not abort else 0,
            'new_fd_rejected_strict_full_residual_survivors':sum(not fd_pass[i] for i in survivors),
            'new_fd_rejected_strict_all_modes_survivors':sum(not fd_pass[i] for i in admitted) if not abort else 0,
            'fresh_tape_hash_count':len(set(tape.values())),'attempted_helper_calls':attempt,'charged_draws_by_stage':cost,'charged_draws_total':sum(cost.values()),
            'fd_comparator_reconstruction_deterministic_scenarios':N*50,'invalid':invalid,'gate':'HOLD_INVALID' if abort else ('ADMISSIBLE_MODEL_ONLY_FOR_ARCHIVE_CHECK' if admitted else 'HOLD'),
            'wall_seconds':time.monotonic()-now}
    (HERE/'public_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('gate','eligible_nominal_support','pilot','selection_overlap','unique_confirmation_rows','arms','new_fd_rejected_strict_full_residual_survivors','new_fd_rejected_strict_all_modes_survivors','charged_draws_total','wall_seconds')},indent=2),flush=True)
if __name__=='__main__':main()
