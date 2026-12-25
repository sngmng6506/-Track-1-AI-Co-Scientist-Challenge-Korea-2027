"""Primary prelocked held WAC composition-anchor ablation. Private, not submission."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path[:0]=[str(P/x)for x in ('nominal_composition_head_20261226','wac_offset_transfer','wac_restricted','wac_depth_hold','task1_vt_offset','delivery')]
import head as sh
import wac_offset_transfer as wt
from wac_restricted import b,c,KEYS,GEO,encode,decode,metrics,mask,anchor_features
import wac_depth as wd
import offset_checkpoint_export as oc
import frozen_b_task1 as bc
from offset_circuit_model import OffsetCircuitModel
from smooth_leakage_circuit_model import SmoothLeakageCircuitModel
KIT=b.KIT
PANELS=('low','high','random','random_new')
COMPONENTS=sh.BUDGET
SPLIT={k for v in COMPONENTS.values()for k in v}
OUT=('Ion','Ioff')
OTHER=[k for k in KEYS if k not in SPLIT]
NOISE_METRICS=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
DIRECT_CONTROLS=('direct_CP','direct_cubic','direct_RBF')
DIR='PRIVATE_FROZEN_CONTEXTS_NOT_SUBMISSION'
def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,obj):
    with Path(path).open('x',encoding='utf8')as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def compare(old,new,tolerance,msg):
    need(set(old)==set(new),msg+' metric keys')
    d=max(abs(old[k]-new[k])for k in old)
    need(d<=tolerance,msg+f' max abs {d:g}')
    return float(d)
def frame(f,ids):
    return {k:f[k].to_numpy(float)for k in ids}
def geom(d):return set(map(tuple,d[GEO].to_numpy(float)))
def predict_anchor(model,x,p):
    cp=model(frame(x,GEO),p)
    need(all(np.isfinite(cp[k]).all()and (cp[k]>0).all()for k in KEYS),'nominal nonpositive CP')
    need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2)&(cp['n']>1)),'invalid nominal threshold/ideality')
    return cp
def frozen_arg():
    raise RuntimeError('nominal refit forbidden')
# Guard accidental nominal fit initializer. Existing checkpoint loads via __new__.
def blocked(*a,**kw):raise RuntimeError('nominal refit forbidden')
SmoothLeakageCircuitModel.__init__=blocked;OffsetCircuitModel.__init__=blocked
def parse_geometry():
    snap={};inputs={}
    for p in 'np':
        npath=KIT/'data'/f'device_train_{p}.csv';wpath=KIT/'data'/f'wac_train_{p}.csv'
        # input-only read in original order; no response fields loaded at this stage.
        nom=pd.read_csv(npath,usecols=['design_id','type',*GEO])
        W=pd.read_csv(wpath,usecols=['design_id','type',*GEO,'wac']).copy()
        need(len(nom)==1200 and len(W)==800 and nom.design_id.is_unique and W.design_id.is_unique,'row/ID schema')
        need(nom.type.eq(p).all() and W.type.eq(p).all(),'polarity')
        need(len(geom(nom))==1200 and len(geom(W))==800 and W.wac.between(0,1).all(),'exact geometry uniqueness/depth')
        need(not set(nom.design_id)&set(W.design_id) and not geom(nom)&geom(W),'nominal/WAC overlap')
        hs={q:mask(W,q,p)for q in PANELS}
        for q,h in hs.items():
            need(h.sum()==160 and (~h).sum()==640,'archived mask counts')
            need(not geom(W.loc[h])&geom(W.loc[~h]) and not set(W.design_id[h])&set(W.design_id[~h]),'held exact overlap')
        gx=sh.feature(nom[GEO].to_numpy(float));wx=sh.feature(W[GEO].to_numpy(float));sd=gx.std(0)
        need(np.isfinite(gx).all()and np.isfinite(wx).all()and (sd>0).all(),'input support invalid')
        # Input-only diagnostics, no filtering/reweighting.
        from scipy.spatial.distance import cdist
        gd=(gx-gx.mean(0))/sd;wdx=(wx-gx.mean(0))/sd
        dl=cdist(gd,gd);np.fill_diagonal(dl,np.inf)
        rad=float(np.quantile(dl.min(1),.9));near=cdist(wdx,gd).min(1)
        snap[p]={'nominal_rows':len(nom),'WAC_rows':len(W),'nominal_WAC_ID_overlap':0,'nominal_WAC_geometry_overlap':0,
          'WAC_outside_nominal_empirical_box_count':int(((wx<gx.min(0))|(wx>gx.max(0))).any(1).sum()),
          'WAC_above_nominal_NN_q90_count':int((near>rad).sum()),'nominal_NN_q90':rad,'max_WAC_NN':float(near.max()),
          'folds':{q:{'train':640,'held':160,'held_ID_sha256':hashlib.sha256('\n'.join(sorted(W.design_id[h].astype(str))).encode()).hexdigest()}for q,h in hs.items()}}
        inputs[p]=(nom,W,hs)
    return snap,inputs
def split_read(wpath,W,h,cols):
    # Read only row subset by skipping complement (header line 0 is retained).
    idx=np.flatnonzero(~h)+1
    t=pd.read_csv(wpath,usecols=['design_id','type',*GEO,'wac',*cols],skiprows=idx.tolist())
    ref=W.loc[h].reset_index(drop=True)
    need(t[['design_id','type']].equals(ref[['design_id','type']]) and np.array_equal(t[GEO+['wac']].to_numpy(float),ref[GEO+['wac']].to_numpy(float)),'geometry subset read mismatch')
    return t
def allocate(A,nom,W):
    # ONLY supplied nominal TRAIN reported CP component labels in this head.
    xtr=sh.feature(nom[GEO].to_numpy(float));xte=sh.feature(W[GEO].to_numpy(float))
    ans={k:np.asarray(v).copy() for k,v in A.items()}
    check={}
    for total,parts in COMPONENTS.items():
        raw=nom[parts].to_numpy(float);need(np.isfinite(raw).all()and (raw>0).all(),'positive reported nominal component labels')
        f=raw/raw.sum(1)[:,None]
        est=sh.fit_then_predict(xtr,xte,f,2)
        comp,diag=sh.oracle_components(est,np.asarray(A[total])) # here *predicted* immutable total; not observed WAC total.
        for j,k in enumerate(parts):ans[k]=comp[:,j]
        need(np.array_equal(ans[total],A[total]) and diag['max_abs_relative_sum_error']<=1e-15,'aggregate invariant')
        check[total]={**diag,'immutable_total_bitwise_preserved':True}
    need(all(np.array_equal(A[k],ans[k])for k in A if k not in SPLIT),'non-split nominal difference')
    F=c.finalize({k:ans[k] for k in KEYS},W.W.to_numpy())
    for total in COMPONENTS:
        err=float(np.max(np.abs(F[total]/A[total]-1)))
        need(err<=1e-15,'re-finalize aggregate')
        check[total]['refinalize_max_rel_sum_error']=err
    return ans,check
def check_zero(A,B,W):
    decA=decode(encode(A),W.W.to_numpy());decB=decode(encode(B),W.W.to_numpy())
    ds={}
    for x,y,key in [(decA,A,'A'),(decB,B,'B')]:
        errs=[float(np.max(np.abs(x[k]/y[k]-1)))for k in ('Rs','Cside',*OTHER)]
        need(max(errs)<=1e-13,'zero-depth decoded coordinates')
        ds[key+'_zero_decoded_max_rel']=max(errs)
    e={k:float(np.max(np.abs(decA[k]/decB[k]-1)))for k in ('Rs','Cside',*OTHER)}
    need(max(e.values())<=1e-13,'zero-depth A/B aggregate/core identity')
    ds['zero_A_B_max_rel']=max(e.values())
    return ds
def validcp(cp):
    need(all(np.isfinite(cp[k]).all()and (cp[k]>0).all()for k in KEYS),'invalid CP outputs')
    need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2)&(cp['n']>1)),'strict threshold/domain')
    e=c.extract(cp)
    need(all(np.isfinite(e[k]).all()and (e[k]>0).all()for k in ('Ion','Ioff','Ieff')),'invalid current')
    return e
def end_metrics(te,cp):
    z=validcp(cp)
    return wd.score(te[list(OUT)].to_numpy(float),np.column_stack([z[k]for k in OUT]))
def direct_cp(zt,X,w,h,Wheld):
    # Exact direct_WAC source formulation in wac_restricted, input-only X and held depth.
    t=~h;sx=StandardScaler().fit(X[t]);x=sx.transform(X)
    xx=np.column_stack([x,w]);sw=StandardScaler().fit(xx[t]);xx=sw.transform(xx)
    poly=PolynomialFeatures(3,include_bias=False).fit(xx[t]);f=poly.transform(xx);sf=StandardScaler().fit(f[t]);f=sf.transform(f)
    sy=StandardScaler().fit(zt);md=Ridge(alpha=.1).fit(f[t],sy.transform(zt))
    return decode(sy.inverse_transform(md.predict(f[h])),Wheld)
def transfer_pol(p,nomgeo,W,hs,old,oldr,olddepth,art):
    # Nominal checkpoints loaded with source/linked metadata checks, no carrier refit.
    A0,_,dig=oc.load(P/'task1_vt_offset/checkpoint_private')
    legacy,_,_=bc.load_checkpoint(P/'delivery/artifacts/frozen_b_checkpoint.npz')
    A=predict_anchor(A0,W,p);L=predict_anchor(legacy,W,p)
    nom=pd.read_csv(KIT/'data'/f'device_train_{p}.csv', usecols=['design_id','type',*GEO,*[k for v in COMPONENTS.values()for k in v]])
    need(nom[['design_id','type']].equals(nomgeo[['design_id','type']]) and np.array_equal(nom[GEO].to_numpy(float),nomgeo[GEO].to_numpy(float)),'nominal fit input parity')
    B,partition=allocate(A,nom,W);zero=check_zero(A,B,W);del nom
    x=b.feature_raw(W[GEO]);depth=W.wac.to_numpy(float)
    za,zb,zl=encode(A),encode(B),encode(L)
    non=[i for i,k in enumerate(KEYS)if k not in SPLIT]
    need(np.array_equal(za[:,non],zb[:,non]),'encoded nominal nonsplit coordinates changed')
    polout={};input_path=KIT/'data'/f'wac_train_{p}.csv'
    for lab in PANELS:
        h=hs[lab];t=~h;name=p+'_'+lab
        tegeo=W.loc[h].copy()
        # No held WAC response has been parsed for this cell. Read train labels only.
        tr=split_read(input_path,W,t,[*KEYS,*OUT]);zt=encode(frame(tr,KEYS))
        z={}
        for arm,z0 in [('A',za),('B',zb),('legacy',zl)]:
            z[arm]=wt.apply_wac(z0[t],z0[h],zt,x[t],x[h],depth[t],depth[h])
        FROZEN=wt.FROZEN;ci=KEYS.index('Cint')
        need(np.array_equal(z['A'][:,FROZEN],z['B'][:,FROZEN]),'depth frozen core changed')
        core_max=float(np.max(np.abs(z['A'][:,ci]-z['B'][:,ci])))
        need(core_max<=1e-13,'depth Cint head changed')
        cp={k:decode(v,tegeo.W.to_numpy(float))for k,v in z.items()}
        cp['direct_CP']=direct_cp(zt,x,depth,h,tegeo.W.to_numpy(float))
        for v in cp.values():validcp(v)
        # Endpoint controls operate on exactly same held geometry, sorted like old depth archive.
        ord_idx=np.argsort(tegeo.design_id.to_numpy(),kind='stable');inv=np.argsort(ord_idx)
        tesort=tegeo.iloc[ord_idx].copy()
        ends,enddiag=wd.direct(tr,tesort)
        ends={k:v[inv]for k,v in zip(('direct_cubic','direct_RBF'),ends)}
        need(all(np.isfinite(v).all()and(v>0).all()for v in ends.values()),'invalid direct endpoint predictions')
        # Store frozen private held-row prediction CPs and anchor details before reading held labels.
        dt={'held_indices':np.flatnonzero(h),'held_depth':depth[h]}
        for arm,v in [('A',A),('B',B)]:
            for k,q in v.items():dt[f'{arm}_anchor_{k}']=np.asarray(q)[h].copy()
        for arm,v in cp.items():
            for k,q in v.items():dt[f'{arm}_depth_{k}']=np.asarray(q).copy()
        for arm,arr in ends.items():dt[f'{arm}_endpoints_Ion_Ioff']=arr.copy()
        npz=art/(name+'.npz')
        np.savez_compressed(npz,**dt)
        fixed_prediction_sha=sha(npz)
        # The next read is WAC held labels, only after predictions are fixed in the private evidence file.
        te=split_read(input_path,W,h,[*KEYS,*OUT])
        truth=c.finalize(frame(te,KEYS),te.W.to_numpy());validcp(truth)
        oldm=old['cells'][name]['metrics'];orig=oldr['cells'][name]['metrics']
        m={k:metrics(v,te,truth)for k,v in cp.items()}
        ep={k:end_metrics(te,v)for k,v in cp.items()}
        for arm,arr in ends.items():ep[arm]=wd.score(te[list(OUT)].to_numpy(float),arr)
        need(all(v['invalid_currents']==0 for v in ep.values()),'invalid endpoints')
        parity={'A_restricted_offset':compare(oldm['restricted_offset'],m['A'],1e-13,name+' offset parity'),
                'legacy_restricted_B':compare(oldm['restricted_B'],m['legacy'],1e-13,name+' archived legacy parity'),
                'legacy_restricted_B_old':compare(orig['restricted_B'],m['legacy'],1e-13,name+' restricted parity'),
                'direct_CP':compare(orig['direct_WAC'],m['direct_CP'],1e-10,name+' direct CP parity')}
        pg={k:bool(m['A'][k]<=(.95 if k=='ioff_log_mae' else 1.05)*m['legacy'][k])for k in m['A']}
        need(pg==old['cells'][name]['gates_vs_restricted_B'],'archived 56 gates parity')
        if lab in ('low','high'):
            oldname=p+'_'+lab+'Depth'
            # Prior endpoint direct recipe scored rows sorted by ID; use same order for exact fingerprint.
            truth_sort=te.iloc[ord_idx][list(OUT)].to_numpy(float)
            for arm,prevname in [('direct_cubic','cubic'),('direct_RBF','cubic_RBF')]:
                prior=olddepth['cells'][oldname]['models'][prevname]; q=wd.score(truth_sort,ends[arm][ord_idx])
                # integer rows/invalid are compared numerically too
                need(olddepth['cells'][oldname]['held']==len(te) and olddepth['cells'][oldname]['group_extra']==0,'prior depth membership differing')
                parity['prior_'+arm]=compare(prior,q,1e-10,name+' previous endpoint direct parity')
        # A actual nonzero residual correction, componentwise multiplier spread; no outcome subgroup.
        diff=z['A']-za[h]
        acct={}
        for total,parts in COMPONENTS.items():
            ix=[KEYS.index(k)for k in parts];spread=np.ptp(diff[:,ix],axis=1)
            delta=cp['B'][total]/cp['A'][total]-1
            acct[total]={'unequal_multiplier_memberships':int(np.sum(spread>np.log1p(1e-12))),
                         'held_nonzero_depth_memberships':int(np.sum(depth[h]>0)),
                         'post_depth_relative_change_gt1e_12_count':int(np.sum(np.abs(delta)>1e-12)),
                         'post_depth_max_abs_rel_change':float(np.max(np.abs(delta))),
                         'post_depth_mean_abs_rel_change':float(np.mean(np.abs(delta)))}
        # Gate 1 per-cell exact predeclared nonincrease for direct labels both means and tails.
        mean_gate={k:bool(m['B'][k]<=m['A'][k]+1e-12)for k in ('ion_mare','ioff_log_mae')}
        tail_gate={k:bool(ep['B'][k]<=ep['A'][k]+1e-12)for k in ('Ion_p95_abs_log','Ioff_p95_abs_log','Ioff_p95_optimistic_log')}
        prior_guards={k:bool(m['B'][k]<=(.95 if k=='ioff_log_mae' else 1.05)*m['legacy'][k])for k in m['B']}
        noise_guard={k:bool(m['B'][k]<=1.05*m['A'][k])for k in NOISE_METRICS}
        compguards={arm:{k:bool(ep['B'][k]<=1.05*ep[arm][k])for k in ('Ion_MARE','Ioff_log_MAE')}for arm in DIRECT_CONTROLS}
        c_truth={k:te[k].to_numpy(float)for k in SPLIT}
        component_mare={arm:{k:float(np.mean(np.abs(cp[arm][k]/v-1)))for k,v in c_truth.items()}for arm in cp}
        need(sha(npz)==fixed_prediction_sha,'pre-output held prediction file changed')
        polout[name]={'train':640,'held':160,'old_archive_parity':parity,'old_gate_count':sum(pg.values()),'Cint_log_diff_max_abs':core_max,
                      'parasitic_change_accounting':acct,'legacy_7_metrics':m,'direct_endpoint_metrics':ep,'noisy_component_MARE':component_mare,
                      'G1_cell_means':mean_gate,'G1_cell_tails':tail_gate,'G2_legacy_guards':prior_guards,'G2_fixed_A_secondary_guard':noise_guard,
                      'G3_direct_comparator_per_cell':compguards}
        print(name,json.dumps({'parity':parity,'G1_cell_means':mean_gate,'G1_tails':tail_gate,'G2_prior':sum(prior_guards.values()),'G2_secondary':sum(noise_guard.values()),'G3':compguards,'accounting':acct},allow_nan=False),flush=True)
    return polout,{'allocation':partition,'zero_depth_compatibility':zero,'checkpoint_loaded_source_checked':True}
def summary(cells):
    groups={'depth4':[k for k in cells if k.endswith(('_low','_high'))],
            'hash4':[k for k in cells if k.endswith(('_random','_random_new'))],
            'n_depth2':['n_low','n_high'],'p_depth2':['p_low','p_high']}
    results={}
    for g,ks in groups.items():
        eqm={a:{k:float(np.mean([cells[n]['legacy_7_metrics'][a][k]for n in ks]))for k in cells[ks[0]]['legacy_7_metrics'][a]}for a in ('A','B','legacy','direct_CP')}
        eqep={a:{k:float(np.mean([cells[n]['direct_endpoint_metrics'][a][k]for n in ks]))for k in cells[ks[0]]['direct_endpoint_metrics'][a]if k not in ('rows','invalid_currents')}for a in ('A','B','legacy',*DIRECT_CONTROLS)}
        ion_red=1-eqm['B']['ion_mare']/eqm['A']['ion_mare']
        out={'cells':len(ks),'memberships':sum(cells[k]['held']for k in ks),'equal_cell_7_metrics':eqm,
             'equal_cell_direct_endpoint_metrics':eqep,'Ion_MARE_reduction_vs_A':float(ion_red),'Ion_5pct_reduction_gate':bool(ion_red>=.05),
             'G3_equal_cell_endpoint_guards':{arm:{k:bool(eqep['B'][k]<=eqep[arm][k])for k in ('Ion_MARE','Ioff_log_MAE')}for arm in DIRECT_CONTROLS}}
        results[g]=out
    gate0=dict(all_invariants_and_prior_parity_pass=True,unequal_multiplier_pathway=any(v['unequal_multiplier_memberships']>0for o in cells.values()for v in o['parasitic_change_accounting'].values()))
    g1=dict(all_5pct_reduction_groups=all(v['Ion_5pct_reduction_gate']for v in results.values()),cell_means_pass=sum(sum(v['G1_cell_means'].values())for v in cells.values()),cell_tails_pass=sum(sum(v['G1_cell_tails'].values())for v in cells.values()))
    g2=dict(legacy_guard_pass=sum(sum(v['G2_legacy_guards'].values())for v in cells.values()),A_secondary_guard_pass=sum(sum(v['G2_fixed_A_secondary_guard'].values())for v in cells.values()))
    g3=dict(equal_group_guard_pass=sum(sum(sum(g.values())for g in results[q]['G3_equal_cell_endpoint_guards'].values())for q in ('depth4','hash4')),cell_guard_pass=sum(sum(sum(g.values())for g in v['G3_direct_comparator_per_cell'].values())for v in cells.values()))
    g1['pass']=g1['all_5pct_reduction_groups']and g1['cell_means_pass']==16 and g1['cell_tails_pass']==24
    g2['pass']=g2['legacy_guard_pass']==56 and g2['A_secondary_guard_pass']==40
    g3['pass']=g3['equal_group_guard_pass']==12 and g3['cell_guard_pass']==48
    gates=dict(G0=gate0,G1=g1,G2=g2,G3=g3)
    return results,gates,bool(all(gate0.values())and g1['pass']and g2['pass']and g3['pass'])
def main():
    need(not (HERE/'aggregate.json').exists(),'output exists; no repeat')
    need(sha(HERE/'LOCK.md')=='08cca98b035d4329bf452b35a1ed2e818310033b2a4a34b53ff15819e8f72cf1','pre-output lock changed')
    shold=json.loads((P/'nominal_composition_head_20261226/aggregate.json').read_text())
    need(shold['quad_primary_cells_passing']==4 and shold['quad_primary_folds_noninferior']==20,'share head primary gate')
    need(shold['source_sha256']==sha(sh.__file__)and shold['lock_sha256']==sha(P/'nominal_composition_head_20261226/LOCK.md'),'nominal share source')
    old=json.loads((P/'wac_offset_transfer/aggregate.json').read_text())
    oldr=json.loads((P/'wac_restricted/aggregate.json').read_text())
    olddepth=json.loads((P/'wac_depth_hold/wac_depth_aggregate.json').read_text())
    stage=json.loads((P/'wac_stage_reuse_20261226/aggregate.json').read_text())
    need(old['source_sha256']==sha(wt.__file__) and old['prior_wac_restricted_source_sha256']==sha(P/'wac_restricted/wac_restricted.py')and olddepth['source_sha256']==sha(wd.__file__) and stage['aggregate']['cells']==8 and stage['aggregate']['metric_max_abs_delta']<=1e-13,'prior source/replay provenance')
    srcs=[HERE/'LOCK.md',Path(__file__),P/'nominal_composition_head_20261226/LOCK.md',Path(sh.__file__),P/'nominal_composition_head_20261226/aggregate.json',Path(wt.__file__),P/'wac_restricted/wac_restricted.py',Path(wd.__file__),P/'wac_offset_transfer/aggregate.json',P/'wac_restricted/aggregate.json',P/'wac_depth_hold/wac_depth_aggregate.json',P/'wac_stage_reuse_20261226/aggregate.json',P/'delivery/artifacts/frozen_b_checkpoint.npz',P/'task1_vt_offset/checkpoint_private'/oc.BASE_NAME,P/'task1_vt_offset/checkpoint_private'/oc.OFFSET_NAME,*[KIT/'data'/f'{file}_{p}.csv'for file in ('device_train','wac_train')for p in 'np']]
    hashes={str(p):sha(p)for p in srcs}
    snap,inputs=parse_geometry()
    dump(HERE/'INPUT_ONLY_FOLD_LOCK.json',snap)
    dump(HERE/'PRIVATE_INPUT_SHA.json',hashes)
    art=HERE/DIR;art.mkdir(exist_ok=False)
    # All held masks now locked before any outcome parsing.
    cells={};checks={}
    for p in 'np':
       cs,chk=transfer_pol(p,*inputs[p],old,oldr,olddepth,art)
       cells.update(cs);checks[p]=chk
    need(all(sha(Path(p))==h for p,h in hashes.items()),'input/source artifact changed')
    groups,gates,passed=summary(cells)
    agg={'scope':'prelocked WAC held observed direct endpoints and noisy CP comparison; no official FO3/depth regret, candidate/optimizer/score. Same nominal aggregate checkpoint; train-only composition and separate restricted WAC residual.', 'lock_sha256':sha(HERE/'LOCK.md'),'code_sha256':sha(Path(__file__)),
          'input_only_fold_support':{p:{k:v for k,v in d.items()if k!='folds'}for p,d in snap.items()},'nominal_checks':checks,'cells':cells,'groups':groups,'gates':gates,'all_pass':passed,'adoption':False}
    dump(HERE/'aggregate.json',agg);print('GATES',json.dumps(gates,indent=2),flush=True)
if __name__=='__main__':main()
