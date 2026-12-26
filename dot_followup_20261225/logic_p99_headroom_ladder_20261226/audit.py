"""Two fixed geometries, one common Vth0 per arm, private model-only ladder."""
from pathlib import Path
import os,sys,json,hashlib,time,subprocess,contextlib
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;P=HERE.parent
sys.path[:0]=[str(P/k) for k in ('practical','latent_kernel','task1_vt_offset','delivery','logic_risk_engine','logic_supported_search','logic_fixed_shortlist_mc')]
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import hybrid_checkpoint_export as hck,offset_checkpoint_export as ock
from search import lock_ns,nodes,KEYS,CLASSES
from engine import cache,risks_cached,c,G
from fixed_mc import support
from mbcfet_kit import logic_mc,CP_KEYS,process_ok,SPEC
from mbcfet_kit.variation import MC_MAX
TARGETS=(2.05,2.2,2.3,2.4,2.55)
PILOT=271301;QS=(271302,271303);MS=(271304,271305,271306,271307);N=2000
FACTORS=(1.13*1.08,1/(.87*.92))
CAPS={'raw':3e-9,'stress':3e-9/1.35,'old_scenario':2.645e-9,'factor_plus':3e-9/FACTORS[0],'factor_underestimate':3e-9/FACTORS[1]}
LIMS={k:(.001090908 if k=='stress' else .01) for k in CAPS}
MODES=('B_RBF','offset_RBF')
PRIOR=P/'logic_priority_candidate';SHORT=P/'logic_supported_search';OLD=P/'logic_fixed_shortlist_mc'
def need(x,msg):
    if not bool(x):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
REPLAY='--replay-fresh' in sys.argv
def native(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def dump(path,obj):
    body=json.dumps(obj,indent=2,allow_nan=False,sort_keys=True,default=native)+'\n'
    if path.exists() and REPLAY and path.name in ('SELECTION_PRIVATE.json','ROOT_LOCK_PRIVATE.json'):
        need(path.read_text()==body,'locked pre-fresh receipt mismatch')
        return
    need(not path.exists(),'output already exists')
    path.write_text(body)
def check_inputs():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True,capture_output=True)
def unpack(x,v):
    d=dict(zip(KEYS,map(float,x)));wn=d.pop('Wn');wp=d.pop('Wp');d['Vth0']=float(v)
    need(all(c.BOUNDS[k][0]<=a<=c.BOUNDS[k][1] for k,a in d.items()) and all(c.BOUNDS['W'][0]<=a<=c.BOUNDS['W'][1] for a in (wn,wp)) and process_ok(d),'nominal geometry bounds/process')
    return d,wn,wp
def select():
    check_inputs()
    z=np.load(PRIOR/'private_frozen_candidate.npz',allow_pickle=False)
    need(list(z['keys'])==KEYS and z['x'].shape==(1,8) and z['Vth0'].shape==(1,),'priority shape')
    priority=(np.asarray(z['x'][0],float),float(z['Vth0'][0]),str(z['class_label'].item()))
    sc,dc=CLASSES[priority[-1]]
    need(float(z['support_cap'].item())==sc and float(z['speed_cap_ps'].item())==dc,'priority class')
    need(support(*unpack(*priority[:2]))<=sc,'priority archived support')
    shapes={'priority':priority};sel={'priority_class':priority[-1],'conservative_rule':'class B archived helper max both models and old 4 seeds, minimum then original row order'}
    try:
        old=json.loads((OLD/'public_summary.json').read_text());hist=json.loads((OLD/'PRIVATE_MC_METRICS.json').read_text())
        with np.load(SHORT/'private_shortlist.npz',allow_pickle=False) as f:
            need(list(f['keys'])==KEYS and f['x'].shape==(16,8) and f['Vth0'].shape==(16,),'shortlist schema')
            X=f['x'].copy();V=f['Vth0'].copy()
        need(old['seeds']==[271230,271231,271232,271233] and old['nmc']==N and old['source_sha256']==sha(OLD/'fixed_mc.py'),'archived runner contract')
        S=np.array([support(*unpack(x,v)) for x,v in zip(X,V)])
        B=S<=CLASSES['B'][0];need(B.sum()==12 and (S<=CLASSES['A'][0]).sum()==16,'archive support counts')
        D=np.array([[[r['p99_fo3_ps'] for r in row]for row in hist[m]['rows']]for m in MODES])
        need(D.shape==(2,4,16) and np.isfinite(D).all() and (D>0).all(),'archive delays')
        for m in MODES:
            for j in range(4):
                need(all(r['tape_sha256']==hist[m]['refs'][j]['tape_sha256'] for r in hist[m]['rows'][j]),'archive ordering tape')
        idx=np.flatnonzero(B);worst=D.max((0,1))
        pick=int(idx[np.argmin(worst[idx])])
        need(float(worst[pick])==old['joint']['B']['best_worst_case_p99_delay_ps'],'archived B minimax parity')
        shapes['conservative']=(X[pick],float(V[pick]),'B')
        need(not np.array_equal(shapes['conservative'][0],priority[0]),'priority and conservative duplicate')
        sel.update(conservative_archive_row=pick,conservative_class='B',archive_minimax_parity=True,archive_supported_count=int(B.sum()))
    except (ValueError,KeyError,OSError,AssertionError,IndexError) as e:
        sel.update(conservative_hold_reason=type(e).__name__,archive_minimax_parity=False)
    dump(HERE/'SELECTION_PRIVATE.json',sel)
    print('SELECTION locked',list(shapes),'archive parity',sel.get('archive_minimax_parity'),flush=True)
    return shapes,sel
def check_cp(cp):
    need(all(np.isfinite(cp[k]).all() and (cp[k]>0).all() for k in CP_KEYS) and (cp['n']>1).all(),'invalid CP')
class Checked:
    def __init__(self,m):self.m=m
    def __call__(self,d,p,var=None):
        cp=self.m(d,p,var);check_cp(cp);return cp
def fingerprint(m):
    h=hashlib.sha256()
    def a(v):h.update(np.asarray(v).dtype.str.encode()+str(np.asarray(v).shape).encode()+np.asarray(v).tobytes(order='C'))
    for p in 'np':
        z=m.m[p]
        for i in (0,2,3):
            for k in ('mean_','scale_','var_'):a(getattr(z[i],k))
        a(z[1].powers_);a(z[4].coef_);a(z[4].intercept_);a(z[5])
        s,r=m.off_m[p]
        for k in ('mean_','scale_','var_'):a(getattr(s,k))
        a(r.coef_);a(r.intercept_)
        if hasattr(m,'kernel_m'):
            for v in m.kernel_m[p]:a(v)
        else:
            s,r,*K=m.offset_m[p]
            for k in ('mean_','scale_','var_'):a(getattr(s,k))
            a(r.coef_);a(r.intercept_)
            for v in K:a(v)
        a(m.avt[p]);a(m.kit_area[p])
    return h.hexdigest()
def no_fit(*a,**kw):raise RuntimeError('blocked statistical fit/CSV read in fixed checkpoint ladder')
def tail(ch,cap,fast=True):
    r=risks_cached(ch,cap,fast)
    need(r.shape==(1,) and np.isfinite(r).all() and 0<=r[0]<=1,'risk validity')
    return float(r[0])
def between(a,b,c):
    # Decreasing values a>=b>=c with existing relative tolerance.
    return (a-b>=-1e-6*np.maximum(np.abs(a),np.abs(b))).all() and (b-c>=-1e-6*np.maximum(np.abs(b),np.abs(c))).all()
def pilot_roots(models,nss,x,old):
    z=nodes(11,PILOT)
    grid=np.linspace(.25,.50,17)
    R=np.empty((2,len(grid),len(TARGETS)));D=np.empty((2,len(grid)))
    def at(v,caps):
        rr=[];dd=[]
        for name in MODES:
            X=x[None,:];V=np.array([v]);ch=cache(models[name],X,V,z)
            rr.append([tail(ch,i*1e-9)for i in caps]);dd.append(float(nss[name]['delay'](X,V)[0]))
        return np.array(rr),np.array(dd)
    for i,v in enumerate(grid):R[:,i],D[:,i]=at(v,TARGETS)
    need(np.isfinite(D).all() and np.isfinite(R).all(),'grid validity')
    need(all(between(R[:,i],R[:,i+1],R[:,i+1]) and between(D[:,i+1],D[:,i],D[:,i]) for i in range(len(grid)-1)),'grid nonmonotone')
    out={};pr={}
    for j,t in enumerate(TARGETS):
        passed=R[:,:,j].max(0)<=.01
        if not passed.any() or passed[0]:
            pr[str(t)]={'status':'HOLD_NO_INTERIOR_BRACKET'};continue
        ix=int(np.flatnonzero(passed)[0]);lo=float(grid[ix-1]);hi=float(grid[ix])
        fl=R[:,ix-1,j].copy();fh=R[:,ix,j].copy();dl=D[:,ix-1].copy();dh=D[:,ix].copy()
        try:
            for it in range(16):
                m=.5*(lo+hi);r,d=at(m,[t]);r=r[:,0]
                need(between(fl,r,fh) and between(dh,d,dl),'root midpoint nonmonotone')
                if r.max()<=.01:hi=m;fh=r;dh=d
                else:lo=m;fl=r;dl=d
            need(fl.max()>.01 and fh.max()<=.01 and hi>lo,'root fail/pass bracket')
            rr,dd=at(hi,[t]);need(np.array_equal(rr[:,0],fh) and np.array_equal(dd,dh),'root replay parity')
            out[str(t)]=hi
            pr[str(t)]={'status':'OK','bracket_width_uV':(hi-lo)*1e6,'worst_pilot_probability_at_lower':float(fl.max()),'worst_pilot_probability_at_upper':float(fh.max()),'delta_from_old_Vth_mV':(hi-old)*1e3}
        except (ValueError,AssertionError):pr[str(t)]={'status':'HOLD_ROOT_ORDER_OR_VALIDITY'}
    need(all(a>=b for a,b in zip(out.values(),list(out.values())[1:])),'root ladder nonmonotone')
    return out,pr
def quantile(ch):
    lo=1e-12;hi=30e-9;fl=tail(ch,lo);fh=tail(ch,hi)
    need(fl>.01 and fh<=.01,'q99 cap bracket')
    for i in range(24):
        mid=.5*(lo+hi);r=tail(ch,mid)
        need(fl+1e-12>=r>=fh-1e-12,'q99 cap midpoint order')
        if r>.01:lo=mid;fl=r
        else:hi=mid;fh=r
    need(fl>.01 and fh<=.01,'q99 cap final bracket')
    return hi*1e9,(hi-lo)*1e9
def qmc_arm(models,nss,x,v,target):
    out={};maxpar=0.;flips=0
    cc=CAPS.copy()
    if target is not None:cc['ladder_target']=target*1e-9
    for m in MODES:
        X=x[None,:];V=np.array([v]);de=float(nss[m]['delay'](X,V)[0]);need(np.isfinite(de) and de>0,'FD delay')
        rows=[]
        for seed in QS:
            ch=cache(models[m],X,V,nodes(13,seed));r={}
            for k,cap in cc.items():
                f=tail(ch,cap);s=tail(ch,cap,False)
                diff=abs(f-s);maxpar=max(maxpar,diff)
                lim=LIMS.get(k,.01);flips+=int((f<=lim)!=(s<=lim));need(diff<=1e-12 and flips==0,'fresh original vs fast risk parity')
                r[k]=f
            q,width=quantile(ch);rows.append({'caps':r,'p99_upper_nA':q,'bracket_width_nA':width})
        out[m]={'fd_delay_ps':de,'rows':rows}
    return out,maxpar,flips
def mc_arm(model,dev,wn,wp,seed,speed):
    roles=[];hh=hashlib.sha256();boxes=[];proc=[]
    def wrap(g,p,var):
        roles.append(p)
        for k in ('dLg','dTsh','dW','dTis','dVt'):
            a=np.asarray(var[k],dtype='<f8');hh.update(a.tobytes())
        cp=model(g,p,var);need(all(np.asarray(cp[k]).shape==(N,)for k in CP_KEYS),'CP shape')
        shifted={k:np.asarray(g[k])+np.asarray(var.get(hck.hybrid.b.GEO_SHIFTS[k],0.)) if k in hck.hybrid.b.GEO_SHIFTS else np.asarray(g[k]) for k in hck.hybrid.b.GEO}
        box=np.zeros(N,bool)
        for k,a in shifted.items():
            lo,hi=SPEC['bounds'][k];box|=(a<lo)|(a>hi)
        boxes.append(box);proc.append(int((~np.broadcast_to(process_ok(shifted),(N,))).sum()))
        return cp
    y=logic_mc(wrap,dev,wn,wp,N,np.random.default_rng(seed));need(roles==['n','p'],'MC roles')
    for k in ('leak','tpd','cl','energy'):
        a=np.asarray(y[k]);need(a.shape==(N,) and np.isfinite(a).all() and (a>0).all(),'MC positivity')
    return {'leak':float(np.quantile(y['leak'],.99)*1e9),'delay':float(np.quantile(y['tpd'],.99)*1e12),'counts':{k:int((y['leak']>cap).sum())for k,cap in CAPS.items()},'speed_exceed':int((y['tpd']>speed*1e-12).sum()),'tape':hh.hexdigest(),'box_exit':int((boxes[0]|boxes[1]).sum()),'process_violation_counts':proc}
def desc(a):
    a=np.asarray(a);return {'min':float(a.min()),'mean':float(a.mean()),'max':float(a.max())}
def summarized(Q,M,ref,cap,sl,ss,target):
    qraw={k:np.array([[z['caps'][k]for z in Q[m]['rows']]for m in MODES]) for k in CAPS}
    qdelay=np.array([Q[m]['fd_delay_ps']for m in MODES])
    q99=np.array([[z['p99_upper_nA']for z in Q[m]['rows']]for m in MODES])
    raw=np.array([[z['leak']for z in M[m]]for m in MODES]);d=np.array([[z['delay']for z in M[m]]for m in MODES])
    r=np.array([[z['delay']for z in ref[m]]for m in MODES])
    rt=100*(1-d/r)
    count={k:np.array([[z['counts'][k]for z in M[m]]for m in MODES]) for k in CAPS}
    speed=(d<=cap);sufficient=ss<=sl
    qjoint={k:bool((v<=LIMS[k]).all() and (qdelay<=cap).all() and sufficient)for k,v in qraw.items()}
    # The linear quantile test (actual helper) is not substituted by counts here.
    mp={'raw':raw<=3,'stress':count['stress']/N<=LIMS['stress'],'old_scenario':raw<=CAPS['old_scenario']*1e9,'factor_plus':raw*FACTORS[0]<=3,'factor_underestimate':raw*FACTORS[1]<=3}
    out={'status':'OK','support_probability':ss,'old_support_pass':sufficient,'old_speed_cap_ps':cap,
         'qmc':{'p99_upper_nA':desc(q99),'fd_delay_ps':desc(qdelay),'old_fd_speed_both_pass':bool((qdelay<=cap).all()),'caps':{k:{'probability':desc(v),'all_cap_pass':bool((v<=LIMS[k]).all()),'all_cap_and_speed_and_support':qjoint[k]}for k,v in qraw.items()}},
         'mc':{'p99_leak_nA':desc(raw),'p99_delay_ps':desc(d),'reference_relative_speed_reduction_pct':desc(rt),'raw_speed_support_all':bool((mp['raw']&speed).all()and sufficient),'old_speed_all':bool(speed.all()),'speed_pass_memberships':int(speed.sum()),'speed_exceed_fraction':desc(np.array([[z['speed_exceed']/N for z in M[m]]for m in MODES])),'caps':{k:{'pass_memberships':int(v.sum()),'all_pass':bool(v.all()),'all_pass_and_speed_and_support':bool((v&speed).all()and sufficient),'pooled_count_each_model':count[k].sum(1).tolist()}for k,v in mp.items()},
               'box_exit_fraction':desc(np.array([[z['box_exit']/N for z in M[m]]for m in MODES]))}}
    if target is not None:
        t=np.array([[z['caps']['ladder_target']for z in Q[m]['rows']]for m in MODES])
        out['qmc']['ladder_target_nA']=target;out['qmc']['target_tail_probability']=desc(t);out['qmc']['target_all_pass']=bool((t<=.01).all());out['qmc']['target_pass_memberships']=int((t<=.01).sum())
    return out
def main():
    need(MC_MAX==N,'provided helper draw limit')
    shapes,selection=select()
    pd.read_csv=no_fit;Ridge.fit=no_fit;StandardScaler.fit=no_fit
    hp=P/'latent_kernel/checkpoint_private';op=P/'task1_vt_offset/checkpoint_private'
    h,hm,hd=hck.load(hp);o,om,od=ock.load(op)
    need(hm['train_sha256']==om['train_sha256'] and h.avt_mode==o.avt_mode=='kit_area','checkpoint provenance mismatch')
    before={m:fingerprint(x)for m,x in zip(MODES,(h,o))}
    models={m:Checked(x)for m,x in zip(MODES,(h,o))}
    nss={m:lock_ns(x)for m,x in models.items()}
    roots={};pilot={};root_values={}
    if REPLAY:
        # First run completed all computations; JSON serialization failed on a NumPy boolean.
        # Reuse immutable root receipts from before initial fresh bank; no additional root search.
        saved=json.loads((HERE/'ROOT_LOCK_PRIVATE.json').read_text())
        need(saved['frozen_before_fresh'] is True and set(saved['Vth0_by_geometry'])==set(shapes),'pre-fresh root receipt')
        for name,(x,old,cls) in shapes.items():
            src=saved['Vth0_by_geometry'][name];pr=saved['pilot'][name]
            need(src['anchor']==old and set(src)-{'anchor'}=={k for k,v in pr.items() if v['status']=='OK'},'locked anchor/target receipt')
            roots[name]=dict(src);pilot[name]=pr;root_values[name]=dict(src)
            for a,v in src.items():unpack(x,v)
            print('REPLAY locked roots',name,'count',len(src)-1,flush=True)
    else:
        for name,(x,old,cls) in shapes.items():
            try:r,pr=pilot_roots(models,nss,x,old)
            except (ValueError,AssertionError):r={};pr={str(t):{'status':'HOLD_GRID_OR_LADDER_INVALID'}for t in TARGETS}
            roots[name]={'anchor':old,**r};pilot[name]=pr;root_values[name]=roots[name].copy()
            print('PILOT',name,'root count',len(r),'of',len(TARGETS),flush=True)
    dump(HERE/'ROOT_LOCK_PRIVATE.json',{'frozen_before_fresh':True,'Vth0_by_geometry':root_values,'pilot':pilot})
    check_inputs()
    # Fresh reference and all fixed roots/anchors, never tune after fresh tape.
    rdict={**SPEC['reference_device'],**{k:SPEC['reference_logic'][k]for k in ('Wn','Wp','Vth0')}}
    refx=np.array([rdict[k]for k in KEYS]);refv=float(rdict['Vth0'])
    d,wn,wp=unpack(refx,refv)
    ref={m:[mc_arm(models[m],d,wn,wp,s,6.6)for s in MS]for m in MODES};calls=8
    tapes=[ref[MODES[0]][j]['tape']for j in range(4)];need(len(set(tapes))==4 and all(ref[m][j]['tape']==tapes[j]for m in MODES for j in range(4)),'distinct paired reference RNG')
    qref,qpar,flips=qmc_arm(models,nss,refx,refv,None)
    dump(HERE/'PRIVATE_REFERENCE.json',{'qmc':qref,'mc':ref})
    reports={};metrics={};qp=qpar;nf=flips
    for name,(x,old,cls) in shapes.items():
        sl,dc=CLASSES[cls];ss=support(*unpack(x,old))
        reports[name]={'original_class':cls,'arms':{}};metrics[name]={}
        labels=('anchor',)+tuple(str(t)for t in TARGETS)
        for a in labels:
            if a not in roots[name]:
                reports[name]['arms'][a]=pilot[name][a];continue
            v=roots[name][a];d,wn,wp=unpack(x,v);tar=None if a=='anchor' else float(a)
            try:
                Q,p,f=qmc_arm(models,nss,x,v,tar);qp=max(qp,p);nf+=f
                M={}
                for m in MODES:
                    M[m]=[]
                    for j,s in enumerate(MS):
                        calls+=1;z=mc_arm(models[m],d,wn,wp,s,dc);need(z['tape']==tapes[j],'exact paired RNG')
                        M[m].append(z)
                reports[name]['arms'][a]=summarized(Q,M,ref,dc,sl,ss,tar)
                if a!='anchor':reports[name]['arms'][a]['pilot']=pilot[name][a]
                metrics[name][a]={'qmc':Q,'mc':M}
                # Private per-seed aggregate (not raw draws or coordinates), persisted immediately.
                dump(HERE/('PRIVATE_ARM_'+name+'_'+a+'.json'),{'summary':reports[name]['arms'][a],'qmc':Q,'mc':M})
                print('FRESH',name,a,'raw+speed',reports[name]['arms'][a]['mc']['raw_speed_support_all'],'old strict proxy',reports[name]['arms'][a]['qmc']['caps']['stress']['all_cap_and_speed_and_support'],flush=True)
            except (ValueError,AssertionError):
                reports[name]['arms'][a]={'status':'HOLD_FRESH_INVALID_NO_REPLACEMENT'}
        if 'anchor' in metrics[name]:
            base=np.array([[z['delay']for z in metrics[name]['anchor']['mc'][m]]for m in MODES])
            for a,row in metrics[name].items():
                dt=np.array([[z['delay']for z in row['mc'][m]]for m in MODES]);reports[name]['arms'][a]['paired_helper_delay_reduction_from_anchor_pct']=desc(100*(1-dt/base))
    after={m:fingerprint(x)for m,x in zip(MODES,(h,o))}
    need(before==after and calls<=104 and nf==0,'model mutation/budget/parity')
    check_inputs()
    refsummary={'mc_p99_leak_nA':desc([[z['leak']for z in ref[m]]for m in MODES]),'mc_p99_delay_ps':desc([[z['delay']for z in ref[m]]for m in MODES]),'qmc_p99_upper_nA':desc([[z['p99_upper_nA']for z in qref[m]['rows']]for m in MODES]),'fd_delay_ps':desc([qref[m]['fd_delay_ps']for m in MODES])}
    out={'scope':'fixed-geometry shared Vth input scenario ladder; checkpoint-only; model-only, not official scoring or actual physical safety','status':'COMPLETE','candidate_geometry_count':len(shapes),'archive_selection_verified':selection.get('archive_minimax_parity',False),'no_refit_no_raw_csv':True,'loaded_parameter_state_unchanged':True,'source_inputs_unchanged':True,'pilot_seed':PILOT,'fresh_qmc_seeds':QS,'fresh_mc_seeds':MS,'qmc_fresh_size_each':8192,'mc_n_each':N,'mc_helper_calls':calls,'mc_modeled_memberships':calls*N,'mc_distinct_seed_hash_count':4,'mc_tapes_paired':True,'fresh_quantile_cap_precision_nA':(30-.001)/2**24,'qmc_original_solver_max_abs_probability_difference':qp,'qmc_guard_flips':nf,'targets_nA':TARGETS,'hypothetical_factors':FACTORS,'hypothetical_adjusted_caps_nA':[3/f for f in FACTORS],'caps_nA':{k:v*1e9 for k,v in CAPS.items()},'tail_targets':LIMS,'reference':refsummary,'geometries':reports,'decision':'No adoption, original gates unchanged; no physical guarantee, test result is conditional on frozen models.'}
    dump(HERE/'aggregate.json',out)
    print('COMPLETE calls',calls,'parity',qp,flush=True)
if __name__=='__main__':main()
