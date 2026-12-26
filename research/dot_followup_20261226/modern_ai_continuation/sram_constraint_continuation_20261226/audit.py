import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import copy,importlib.util,sys,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linprog
from scipy.stats import qmc
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'sram_trust_pareto_20261226'
s=importlib.util.spec_from_file_location('cont_trust',PRE/'audit.py');t=importlib.util.module_from_spec(s);sys.modules[s.name]=t;s.loader.exec_module(t)
t.HERE=HERE
DEV=(2026122609130,2026122609131);HOLD=(2026122609133,2026122609134,2026122609135,2026122609136)
from mbcfet_kit.compact import CPP,SPEC

def record(i,u):
    if (np.abs(u)>1).any():return None
    r,_=t.decode(np.r_[(i+.5)/5,(u+1)/2]);return r

def choose5(rows):return [rows[i] for i in t.base.choose(rows)]
def compare(pp,modes,seeds,hold=False,complete=True):
    stats={k:t.policy_metrics(v,modes,seeds) for k,v in pp.items()}
    a=stats['linear'];b=[stats[k] for k in ('anchors','baseline')]
    cov=a['coverage']>=max(z['coverage'] for z in b)
    gain=a['best_fixed_area_pct']>=max(z['best_fixed_area_pct'] for z in b)+.25-1e-12
    strict=not hold or a['all_mode_strict_count']>=max(z['all_mode_strict_count'] for z in b)
    return dict(policies=stats,coverage_nonregress=bool(cov),area_gain_pass=bool(gain),strict_nonregress=bool(strict),budget_complete=complete,gate=bool(complete and a['fixed_raw_all_preferred'] and cov and gain and strict))

def main():
    files=t.setup();extra=[PRE/'audit.py',PRE/'PRIVATE_DISCOVERY.json',PRE/'LOCK.md'];files+=extra
    t.BIND.update({f'trust_{i}':t.sha(p) for i,p in enumerate(extra)});before=[t.sha(p) for p in files]
    old=json.loads((PRE/'PRIVATE_DISCOVERY.json').read_text())
    t.OLDTAPES.update(z['tape'] for rs in old['rows'].values() for r in rs for z in r['records'] if z['valid'])
    shared=[record(i,np.zeros(10)) for i in range(5)];assert all(x is not None for x in shared)
    assert all(np.array_equal(r['x'],t.ANC[i]) for i,r in enumerate(shared))
    with ProcessPoolExecutor(max_workers=6) as ex:
        c=t.Cache(ex);anchor=c.evaluate(shared,t.PRIMARY,DEV)
        summary=dict(scope='constraint-directed local continuation; frozen supplied helper only, local finite differences not predictive training; empirical model-only',dev_seeds_count=2,preferred_mode_count=2,shared_anchors=5,charged_per_arm=18,held=None,old_guard_changed=False,adopted=False)
        def save(gate):
            if 'actual_dev_calls' not in summary:summary.update(actual_dev_calls=len(c.used),dev_draw_memberships=2000*len(c.used))
            summary.update(gate=gate,actual_total_calls=len(c.used),total_draw_memberships=2000*len(c.used),new_call_count=c.new,recovered_calls=c.retry_loaded)
            assert before==[t.sha(p) for p in files];t.atomic(HERE/'public_summary.json',summary);print(json.dumps(summary,indent=2,allow_nan=False),flush=True)
        if not all(r['valid'] for r in anchor) or not any(r['raw'] for r in anchor):return save('HOLD_ANCHOR_STOP')
        i=min([k for k,r in enumerate(anchor) if r['raw']],key=lambda k:(-anchor[k]['area'],-min(anchor[k]['worst_metrics'][:2]),k))
        x=t.ANC[i];dr=t.DR;y=np.array(anchor[i]['mode_seed_metrics']).ravel();thr=np.tile(t.THR,4)
        probes=[];steps=[]
        for k in range(10):
            d=np.zeros(10);d[k]=.5;r=record(i,d)
            if r is None:d[k]=-.5;r=record(i,d)
            if r is None:return save('HOLD_INPUT_PROBE_STOP')
            probes.append(r);steps.append(d[k])
        bp=[];seen={tuple(r['x']) for r in shared}
        for h in (.1,.2,.3,.4,.5):
            for a in range(5):
                d=np.zeros(10);d[-1]=-h/t.DR[-1];r=record(a,d)
                if r is not None and tuple(r['x']) not in seen:
                    bp.append(r);seen.add(tuple(r['x']))
                    if len(bp)==7:break
            if len(bp)==7:break
        assert len(bp)==7
        for q in qmc.Sobol(10,scramble=True,seed=2026122609132).random_base2(12):
            r=record(i,2*q-1)
            if r is not None and tuple(r['x']) not in seen:
                bp.append(r);seen.add(tuple(r['x']))
                if len(bp)==13:break
        assert len(bp)==13
        fd=c.evaluate(probes,t.PRIMARY,DEV);b=c.evaluate(bp,t.PRIMARY,DEV)
        if not all(r['valid'] for r in fd+b):return save('HOLD_INVALID_STOP')
        J=np.column_stack([(np.array(r['mode_seed_metrics']).ravel()-y)/h for r,h in zip(fd,steps)])
        R=[];B=[]
        for z,bb in zip(-J,y-thr):R.append(np.r_[z,0]);B.append(bb)
        for k in (8,9):
            z=np.zeros(11);z[k]=dr[k];z[-1]=-1;R.append(z);B.append(-x[k])
        z=np.zeros(11);z[0]=dr[0];z[3]=2*dr[3];R.append(z);B.append(CPP-2-SPEC['process_rules']['min_contact_length_nm']-x[0]-2*x[3])
        z=np.zeros(11);z[7]=dr[7];z[-1]=1;w0=t.base.WSUM;sp=1.5*t.base.S_SP
        R.extend([z,-z]);B.extend([w0-sp-x[7],x[7]-(.95*w0-sp)])
        l,h=np.r_[t.base.BOX[:,0],[t.base.old.BOUNDS['W'][0]]*3],np.r_[t.base.BOX[:,1],[t.base.old.BOUNDS['W'][1]]*3]
        bounds=list(zip(np.maximum(-1,(l-x)/dr),np.minimum(1,(h-x)/dr)))+[tuple(t.base.old.BOUNDS['W'])]
        ob=np.zeros(11);ob[7]=dr[7];ob[-1]=1
        lp=linprog(ob,A_ub=np.asarray(R),b_ub=B,bounds=bounds,method='highs')
        proposals=[];seen={tuple(r['x']) for r in shared+probes};fractions=[]
        if lp.success:
            for f in (.5,.75,1.):
                r=record(i,f*lp.x[:10])
                if r is not None and tuple(r['x']) not in seen:proposals.append(r);fractions.append(f);seen.add(tuple(r['x']))
        z=c.evaluate(proposals,t.PRIMARY,DEV) if proposals else []
        pools=dict(anchors=anchor,baseline=anchor+b,linear=anchor+fd+z)
        pp={k:choose5(v) for k,v in pools.items()};complete=len(z)==3 and all(r['valid'] for r in z)
        cmp=compare(pp,t.PRIMARY,DEV,complete=complete)
        diag=[]
        for frac,meas in zip(fractions,z):
            if meas['valid']:
                pred=y+J@(frac*lp.x[:10]);true=np.array(meas['mode_seed_metrics']).reshape(-1)
                diag.append(dict(predicted_all4_raw=bool((pred>=thr-1e-10).all()),actual_all4_raw=bool((true>=thr).all()),max_abs_constraint_difference=np.max(np.abs(pred-true).reshape(4,3),axis=0).tolist()))
        n_area=sum(r['area']>shared[min(int(r['q'][0]*5),4)]['area']+1e-12 for r in bp[:7])
        summary.update(probes=10,baseline_additional=13,lp_success=bool(lp.success),linear_proposals_evaluated=len(z),proposal_fractions=fractions,all_measured=complete,baseline_area_changing=n_area,lp_prediction_diagnostic=diag,population={k:t.safe_line(v) for k,v in pools.items()},discovery=cmp,old_full_guard_unknown=True)
        t.atomic(HERE/'PRIVATE_DISCOVERY.json',dict(rows=pools,selected={k:[r['x'] for r in v] for k,v in pp.items()},jacobian=J.tolist(),lp_x=lp.x.tolist() if lp.success else None,anchor_index=i))
        if not cmp['gate']:return save('HOLD_DEVELOPMENT_STOP')
        summary['actual_dev_calls']=len(c.used);summary['dev_draw_memberships']=2000*len(c.used)
        uni=[];ids={};mapx={}
        for k,v in pp.items():
            ids[k]=[]
            for r in v:
                key=tuple(r['x'])
                if key not in mapx:mapx[key]=len(uni);uni.append(r)
                ids[k].append(mapx[key])
        t.atomic(HERE/'PRIVATE_SELECTION.json',dict(rows=uni,indices=ids))
        held=c.evaluate(uni,t.MODES,HOLD);summary['held_calls']=len(held)*3*4
        if not all(r['valid'] for r in held):return save('HOLD_CONFIRMATION_INVALID')
        H={k:[held[j] for j in v] for k,v in ids.items()};cmp=compare(H,t.MODES,HOLD,hold=True)
        t.atomic(HERE/'PRIVATE_HELD.json',dict(rows=held,indices=ids))
        summary['held']=cmp;return save('PASS_CONDITIONAL_ONLY' if cmp['gate'] else 'HOLD_CONFIRMATION_STOP')
if __name__=='__main__':main()
