"""Nested exact-helper finite-tape write-margin rejection, engineering diagnostic only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,hashlib,json,copy,time,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
def forbid(*a,**k):raise RuntimeError('No nominal CSV read or statistical fit in checkpoint-only diagnostic')
pd.read_csv=forbid;Ridge.fit=forbid;StandardScaler.fit=forbid
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path[:0]=[str(BASE/'sram_nonlinear_mc'),str(BASE/'delivery'),str(BASE/'task1_vt_offset')]
from nonlinear_mc import locked_inputs,Audit,SEEDS,NMC,ARMS,POL,DEV_KEYS,BOUNDS,THRESHOLDS,METRICS,sha
from mbcfet_kit.variation import sram_mc,local_var,mean_minus_6sigma,with_w
from mbcfet_kit.compact import VDD,ids
from offset_checkpoint_export import load as load_offset
LEVELS=(8,10,12)
EPS=1e-12
ROLES=('pg','pd','pu','pd2','pu2')
USED=(0,2,3,4)
class Capture(Audit):
    def __init__(self,m):
        super().__init__(m); self.cp=[]
    def __call__(self,d,p,var):
        cp=super().__call__(d,p,var);self.cp.append(cp);return cp
def time_call(fn):
    w=time.perf_counter();z=time.process_time();v=fn()
    return v,time.perf_counter()-w,time.process_time()-z
def full(model,d,w,seed):
    a=Capture(model)
    M=sram_mc(a,d,float(w[2]),float(w[1]),float(w[0]),NMC,np.random.default_rng(seed))
    assert a.n==5 and len(a.cp)==5 and all(np.asarray(v).shape==(NMC,)and np.isfinite(v).all()for v in M.values())
    return M,a
def enclosure(vml,vmh,vwl,vwh):
    L=np.nextafter(vml-vwh,-np.inf);U=np.nextafter(vmh-vwl,np.inf)
    c=(L+U)*.5
    radius=np.nextafter(np.maximum(c-L,U-c),np.inf)
    assert np.isfinite(c).all()and np.isfinite(radius).all()and (radius>=0).all()
    rm=float(radius.mean());rr=float(np.sqrt(np.mean(radius**2)))
    cmean=float(c.mean());csd=float(c.std())
    # Outward engineering numerical cushion on the real-arithmetic inequalities.
    lower=float(np.nextafter(cmean-rm-6*(csd+rr)-EPS,-np.inf))
    upper=float(np.nextafter(cmean+rm-6*max(0.,csd-rr)+EPS,np.inf))
    assert lower<=upper
    return dict(L=L,U=U,lower=lower,upper=upper,rmax=float(radius.max()),width=upper-lower)
def screen(model,d,w,seed):
    rng=np.random.default_rng(seed);shape=(NMC,)
    tape=hashlib.sha256();support=np.zeros(NMC,bool);cp={}
    for j,(typ,width)in enumerate(zip(POL,w)):
        var=local_var(rng,shape);dd=with_w(d,float(width))
        for key in ('dLg','dTsh','dW','dTis','zvt'):
            z=np.asarray(var[key],dtype='<f8');assert z.shape==shape and np.isfinite(z).all()
            tape.update(np.ascontiguousarray(z).tobytes())
        for key in ('Lg','Tsh','W','Tis'):
            z=dd[key]+var['d'+key];l,h=BOUNDS[key];support|=(z<l)|(z>h)
        if j in USED:
            cp[j]=model(dd,typ,var)
            assert all(np.isfinite(v).all()for v in cp[j].values())
    def Fvm(v):return ids(cp[3],v,v)-ids(cp[4],VDD-v,VDD-v)
    def Fvw(v):return ids(cp[0],VDD,v)-ids(cp[2],VDD,VDD-v)
    fs=(Fvm,Fvw);lo=[np.zeros(shape),np.zeros(shape)];hi=[VDD*np.ones(shape),VDD*np.ones(shape)]
    for f,l,h in zip(fs,lo,hi):
        a,b=f(l),f(h)
        assert np.isfinite(a).all()and np.isfinite(b).all()and (a<=0).all()and (b>=0).all(),'initial bracket failure'
    stages={}
    for j in range(1,max(LEVELS)+1):
        for k,f in enumerate(fs):
            mid=.5*(lo[k]+hi[k]);val=f(mid)
            assert np.isfinite(val).all()
            pos=val>0
            hi[k]=np.where(pos,mid,hi[k]);lo[k]=np.where(pos,lo[k],mid)
        if j in LEVELS:
            box=tuple((l.copy(),h.copy())for l,h in zip(lo,hi))
            e=enclosure(box[0][0],box[0][1],box[1][0],box[1][1])
            stages[j]=(box,e)
    return stages,cp,tape.hexdigest(),int(support.sum())
def stat(z):
    a=np.asarray(z,float);assert a.size and np.isfinite(a).all()
    return dict(min=float(a.min()),median=float(np.median(a)),mean=float(a.mean()),max=float(a.max()))
def check_old(M,a,old):
    assert old['valid']and old['support_box_exit_count']==int(a.mask.sum())
    v=np.array([1e3*mean_minus_6sigma(M['rm']),1e3*mean_minus_6sigma(M['wm']),1e6*np.median(M['iread'])])
    extras=np.array([1e3*np.mean(M['rm']),1e3*np.std(M['rm']),1e3*np.mean(M['wm']),1e3*np.std(M['wm'])])
    oldv=np.array([old['metrics'][key]for key in METRICS]);olde=np.array([old[k]for k in ('rm_mean_mV','rm_sd_mV','wm_mean_mV','wm_sd_mV')])
    delta=float(max(np.max(abs(v-oldv)),np.max(abs(extras-olde))))
    assert delta<=1e-9 and bool(np.all(v>=THRESHOLDS['strict']))==old['strict'] and bool(np.all(v>=THRESHOLDS['raw']))==old['raw']
    return delta,v
def main():
    x,A,old_inputs=locked_inputs()
    oldfile=BASE/'sram_nonlinear_mc/PRIVATE_seed_cell_metrics.json';old=json.loads(oldfile.read_text());oldhash=sha(oldfile)
    # Strict existing exact checkpoint loader; no nominal fit or data CSV.
    base,_,_=load_offset(BASE/'task1_vt_offset/checkpoint_private')
    assert base.kit_area==A[ARMS[0]]
    out={};counter=0;same_tapes={};alltimes=[];allcpu=[];allstrict={k:0 for k in LEVELS};allraw={k:0 for k in LEVELS};first={k:0 for k in LEVELS}
    for mode in ARMS:
        model=copy.copy(base);model.avt_mode=mode;model.avt=A[mode].copy()
        tms=[];cpu=[];deltas=[];cp_diff=0.;root_memberships=0;margin_memberships=0;nest_memberships=0
        info={k:{'strict_reject':0,'raw_reject':0,'raw_reference_component_pass':0,'raw_reference_component_fail':0,'false_strict_reject':0,'false_raw_reject':0,'width_mV':[],'upper_slack_mV':[],'maximum_radius_mV':[]}for k in LEVELS}
        for si,seed in enumerate(SEEDS):
            for ci in range(5):
                d=dict(zip(DEV_KEYS,x['geometry'][ci].tolist()));w=x['widths'][ci]
                # Alternate ordering, no repeated benchmark trials or new tapes.
                if counter%2==0:
                    (M,a),tf,cf=time_call(lambda:full(model,d,w,seed))
                    (stages,cps,digest,escape),ts,cs=time_call(lambda:screen(model,d,w,seed))
                else:
                    (stages,cps,digest,escape),ts,cs=time_call(lambda:screen(model,d,w,seed))
                    (M,a),tf,cf=time_call(lambda:full(model,d,w,seed))
                counter+=1
                ref=old[mode][si][ci];assert ref['cell']==ci and ref['seed']==seed
                delta,v=check_old(M,a,ref);deltas.append(delta)
                assert a.h.hexdigest()==digest and a.mask.sum()==escape
                if seed in same_tapes:assert same_tapes[seed]==digest
                else:same_tapes[seed]=digest
                for j in USED:
                    aa,bb=a.cp[j],cps[j];assert set(aa)==set(bb)
                    for k in aa:
                        assert np.array_equal(aa[k],bb[k]),'screen CP mismatch'
                        cp_diff=max(cp_diff,float(np.max(np.abs(np.asarray(aa[k])-np.asarray(bb[k])))))
                exact=float(mean_minus_6sigma(M['wm']))
                prev=None;fstage=None
                for k in LEVELS:
                    box,e=stages[k]
                    for j,key in enumerate(('vm','vw')):
                        l,h=box[j];m=M[key]
                        assert (l<=m).all()and (m<=h).all(),'full root outside nested enclosure'
                        root_memberships+=len(m)
                        if prev is not None:
                            assert (l>=prev[j][0]).all()and (h<=prev[j][1]).all(),'interval not nested'
                            nest_memberships+=len(m)
                    prev=box
                    assert (e['L']<=M['wm']).all()and (M['wm']<=e['U']).all(),'full sample margin outside interval'
                    margin_memberships+=len(M['wm'])
                    assert e['lower']<=exact<=e['upper'],'exact WM6 outside functional enclosure'
                    strict=e['upper']<.008;raw=e['upper']<0.
                    r=info[k];r['strict_reject']+=int(strict);r['raw_reject']+=int(raw)
                    r['raw_reference_component_pass']+=int(exact>=0.);r['raw_reference_component_fail']+=int(exact<0.)
                    fs=bool(strict and exact>=.008);fr=bool(raw and exact>=0.)
                    r['false_strict_reject']+=int(fs);r['false_raw_reject']+=int(fr)
                    assert not fs and not fr
                    if fstage is None and strict:fstage=k
                    r['width_mV'].append(1e3*e['width']);r['upper_slack_mV'].append(1e3*(e['upper']-exact));r['maximum_radius_mV'].append(1e3*e['rmax'])
                if fstage is not None:first[fstage]+=1
                tms.append((tf,ts,1-ts/tf));cpu.append((cf,cs,1-cs/cf))
                print(mode,si,ci,'reuse/parity enclosed',flush=True)
        for k,r in info.items():
            allstrict[k]+=r['strict_reject'];allraw[k]+=r['raw_reject']
            r['strict_unresolved_fallback']=20-r['strict_reject'];r['raw_unresolved_fallback']=20-r['raw_reject']
            for key in ('width_mV','upper_slack_mV','maximum_radius_mV'):r[key]=stat(r[key])
        t=np.array(tms);c=np.array(cpu);alltimes.extend(tms);allcpu.extend(cpu)
        out[mode]={'tapes':20,'archive_metric_max_abs_mV_or_uA':max(deltas),'matched_four_role_CP_bitwise_equal':True,'max_CP_diff':cp_diff,
            'root_enclosure_memberships':root_memberships,'margin_enclosure_memberships':margin_memberships,'nested_root_memberships':nest_memberships,'stages':info,
            'wall_seconds':{'unchanged_helper':stat(t[:,0]),'screen_through_k12':stat(t[:,1]),'paired_fractional_reduction':stat(t[:,2])},
            'cpu_seconds':{'unchanged_helper':stat(c[:,0]),'screen_through_k12':stat(c[:,1]),'paired_fractional_reduction':stat(c[:,2])}}
    assert counter==60 and sha(oldfile)==oldhash
    t=np.array(alltimes);c=np.array(allcpu)
    result={'scope':'Same locked modeled finite tapes; existing checkpoint, no refit/design/new random seeds or hidden oracle. Real-arithmetic enclosure with outward arithmetic and 1e-12V cushion audited, not formal floating-point/physical safety/population proof. Whole screen calibration runs through k12; earliest reject counts descriptive, never accept.', 'tapes':counter,'modeled_memberships':counter*NMC,'matched_same_draw_tapes':True,
            'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'archive_metrics_sha256':oldhash,
            'logical_ids_calls_unchanged_helper':133,'logical_ids_calls_screen_including_endpoint_brackets':{str(k):4*k+8 for k in LEVELS},
            'all_root_enclosure_memberships':sum(v['root_enclosure_memberships']for v in out.values()),'all_margin_enclosure_memberships':sum(v['margin_enclosure_memberships']for v in out.values()),
            'all_nested_root_memberships':sum(v['nested_root_memberships']for v in out.values()),
            'all_mode_strict_reject_by_stage':allstrict,'all_mode_raw_reject_by_stage':allraw,'first_strict_rejection_stage_counts':first,'strict_unresolved_by_k12':60-allstrict[12],'raw_unresolved_by_k12':60-allraw[12],
            'false_strict_or_raw_rejections':0,
            'wall_seconds':{'unchanged_helper':stat(t[:,0]),'screen_through_k12':stat(t[:,1]),'paired_fractional_reduction':stat(t[:,2]),'sum_seconds_full':float(t[:,0].sum()),'sum_seconds_screen':float(t[:,1].sum())},
            'cpu_seconds':{'unchanged_helper':stat(c[:,0]),'screen_through_k12':stat(c[:,1]),'paired_fractional_reduction':stat(c[:,2]),'sum_seconds_full':float(c[:,0].sum()),'sum_seconds_screen':float(c[:,1].sum())},
            'practical_gate':{'required_strict_rejects_by_k12':60,'zero_false_rejections':True,'all_exact_nesting_and_reference_parity':True,'paired_median_wall_reduction_min':.25,'pass':bool(allstrict[12]==60 and np.median(t[:,2])>=.25)},
            'by_mode':out,'candidate_adopted':False,'submitted':False,'new_model_fit':False}
    with (HERE/'aggregate.json').open('x')as z:json.dump(result,z,indent=2,allow_nan=False);z.write('\n')
    print(json.dumps({k:result[k]for k in ('all_mode_strict_reject_by_stage','all_mode_raw_reject_by_stage','first_strict_rejection_stage_counts','wall_seconds','practical_gate')},allow_nan=False),flush=True)
if __name__=='__main__':main()
