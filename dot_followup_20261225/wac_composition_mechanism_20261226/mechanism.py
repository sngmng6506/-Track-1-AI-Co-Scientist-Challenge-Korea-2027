"""Algebraic attribution of frozen WAC A/B residual outputs only; no fit/labels."""
from pathlib import Path
import hashlib,json,os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
PRIMARY=HERE.parent/'wac_composition_anchor_transfer_20261226'
NPZDIR=PRIMARY/'PRIVATE_FROZEN_CONTEXTS_NOT_SUBMISSION'
BUDGETS={'Rs':['Rc','Rv','Rx'],'Cside':['Cgc','Cfr','Cis']}
CP=['Vt0','dibl','n','K','Rc','Rv','Rx','Cint','Cgc','Cfr','Cis','Rs','Cside','Cj','SS']
SPLIT=sum(BUDGETS.values(),[])
CELLS=['low','high','random','random_new']
EPS_PP=1e-10
EPS_LOG=1e-12
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ls(a):return (a[:,0]+a[:,1])+a[:,2]
def stats(a):
    a=np.asarray(a,float);need(np.isfinite(a).all() and a.size>0,'invalid aggregate values')
    return {'mean_signed':float(a.mean()),'mean_abs':float(np.abs(a).mean()),
            'p95_abs':float(np.quantile(np.abs(a),.95)),'max_abs':float(np.abs(a).max())}
def pack(z,arm,stage):
    cp={k:np.asarray(z[f'{arm}_{stage}_{k}'],float) for k in CP}
    need(all(a.shape==(160,) and np.isfinite(a).all() and (a>0).all() for a in cp.values()),'invalid fixed CP')
    return cp
def gather(cp,names):return np.column_stack([cp[k] for k in names])
def relsum(parts,t):
    return float(np.max(np.abs(ls(parts)/t-1)))
def nominal_metrics(a,b,names,budget):
    pa=gather(a,names);pb=gather(b,names)
    fa=pa/a[budget][:,None];fb=pb/b[budget][:,None]
    return (100*(fb-fa))
def decompose(a,b,x,y,budget,names):
    a0=gather(a,names);b0=gather(b,names);x0=gather(x,names);y0=gather(y,names)
    need(np.array_equal(a[budget],b[budget]),'anchor immutable aggregate mismatch')
    ar=max(relsum(a0,a[budget]),relsum(b0,b[budget]));dr=max(relsum(x0,x[budget]),relsum(y0,y[budget]))
    need(ar<=1e-15 and dr<=1e-12,'invalid frozen component sums')
    ma=x0/a0;mb=y0/b0
    den=ls(x0)
    # Original and refitted residual multipliers are defined by the already
    # evaluated arrays. Mixed terms below are only arithmetic, not model calls.
    delta=ls(y0-x0)/den*100
    pa=ls((b0-a0)*ma)/den*100
    rb=ls(b0*(mb-ma))/den*100
    ra=ls(a0*(mb-ma))/den*100
    pb=ls((b0-a0)*mb)/den*100
    sy=.5*(pa+pb);sr=.5*(ra+rb)
    it=ls((b0-a0)*(mb-ma))/den*100
    e=np.max(np.abs(np.column_stack([delta-pa-rb,delta-ra-pb,delta-sy-sr,it-(pb-pa),it-(rb-ra)])))
    direct=np.max(np.abs(delta-100*(y[budget]/x[budget]-1)))
    need(e<=1e-10 and direct<=1e-10,'algebraic closure failed')
    la=np.log(b0/a0);lm=np.log(mb/ma);lf=np.log(y0/x0)
    le=np.max(abs(lf-la-lm));need(le<=1e-12,'log arithmetic closure failed')
    return {'terms':{'total_shift':delta,'share_at_A_multiplier':pa,'refit_at_B_partition':rb,'refit_at_A_partition':ra,'share_at_B_multiplier':pb,
                     'symmetric_share':sy,'symmetric_refit':sr,'interaction':it},
            'log':{'anchor':la,'multiplier':lm,'final':lf},
            'A_nonuniform':ma.max(1)/ma.min(1)>1+1e-12,'B_nonuniform':mb.max(1)/mb.min(1)>1+1e-12,
            'snap':{'anchor_max_rel_sum_error':ar,'postdepth_max_rel_sum_error':dr,'attribution_max_abs_pp_error':float(e),
                    'direct_total_delta_max_abs_pp_error':float(direct),'component_log_identity_max_abs_error':float(le)}}
def summarize(vv):
    tt={k:np.concatenate([v['terms'][k] for v in vv]) for k in vv[0]['terms']}
    lg={k:np.concatenate([v['log'][k] for v in vv],axis=0) for k in vv[0]['log']}
    n=len(tt['total_shift'])
    pa=tt['share_at_A_multiplier'];rb=tt['refit_at_B_partition'];delta=tt['total_shift']
    mag=abs(pa)+abs(rb)
    ok=mag>EPS_PP
    oppose=(abs(pa)>EPS_PP)&(abs(rb)>EPS_PP)&(pa*rb<0)
    ratio=np.abs(delta[ok])/mag[ok]
    la,lm,lf=(lg[k] for k in ('anchor','multiplier','final'))
    def log_summary(a,b,c):
        mat=(abs(a)>EPS_LOG)&(abs(b)>EPS_LOG)
        opposed=mat&(a*b<0)
        att=(abs(c)+EPS_LOG<abs(a))
        return {'memberships':int(a.size),'mean_abs_anchor_log':float(abs(a).mean()),'mean_abs_multiplier_log':float(abs(b).mean()),
                'mean_abs_final_log':float(abs(c).mean()),
                'mean_abs_final_over_anchor':float(abs(c).mean()/abs(a).mean()) if abs(a).mean()>0 else None,
                'opposed_material_log_count':int(opposed.sum()),'material_both_log_count':int(mat.sum()),
                'smaller_final_abs_than_anchor_count':int(att.sum())}
    return {'held_memberships':n,'terms_percent_of_A_postdepth_total':{k:stats(a) for k,a in tt.items()},
            'share_first_compensation':{'opposite_non_negligible_count':int(oppose.sum()),'denominator_above_floor_count':int(ok.sum()),
                'zero_or_below_denominator_floor_count':int((~ok).sum()),
                'remaining_ratio_mean':float(ratio.mean()) if len(ratio) else None,
                'remaining_ratio_median':float(np.median(ratio)) if len(ratio) else None,
                'remaining_ratio_max':float(ratio.max()) if len(ratio) else None},
            'nonuniform_A_count':sum(int(v['A_nonuniform'].sum()) for v in vv),
            'nonuniform_B_count':sum(int(v['B_nonuniform'].sum()) for v in vv),
            'log_component_all':log_summary(la,lm,lf),
            'log_component_by_position':[log_summary(la[:,i],lm[:,i],lf[:,i]) for i in range(3)],
            'closure_max':{k:max(v['snap'][k] for v in vv) for k in vv[0]['snap']}}
def main():
    need((HERE/'LOCK.md').exists() and not (HERE/'aggregate.json').exists(),'lock missing/output exists')
    ag=PRIMARY/'aggregate.json'
    j=json.loads(ag.read_text())
    need(j['lock_sha256']==sha(PRIMARY/'LOCK.md') and j['code_sha256']==sha(PRIMARY/'run_locked.py'),'primary source hash mismatch')
    need(j['gates']['G0']['all_invariants_and_prior_parity_pass'] and j['adoption'] is False,'primary gate0/reuse constraint failed')
    paths={p+'_'+s:NPZDIR/(p+'_'+s+'.npz') for p in 'np' for s in CELLS}
    need(all(p.is_file() for p in paths.values()) and len(j['cells'])==8,'missing fixed arrays')
    frozen={k:sha(p) for k,p in paths.items()};prior_hash=sha(ag)
    # Input-only archive index identities used to deduplicate the anchor
    # subset. No coordinates/label data reopened nor any model loaded.
    seen={p:{} for p in 'np'};acct={};rows={}
    for p in 'np':
        for s in CELLS:
            cell=p+'_'+s
            with np.load(paths[cell],allow_pickle=False) as z:
                ix=z['held_indices'];w=z['held_depth']
                need(ix.shape==(160,) and np.issubdtype(ix.dtype,np.integer) and len(np.unique(ix))==160 and np.all((ix>=0)&(ix<800)),
                     'fixed held indices')
                need(w.shape==(160,) and np.isfinite(w).all() and ((w>=0)&(w<=1)).all(),'invalid observed depth input')
                a,b,x,y=(pack(z,arm,stage) for arm,stage in (('A','anchor'),('B','anchor'),('A','depth'),('B','depth')))
            need(j['cells'][cell]['held']==160 and j['cells'][cell]['train']==640,'primary split counts')
            need(all(np.array_equal(a[k],b[k]) for k in CP if k not in SPLIT),'nonpartition anchor altered')
            need(all(np.array_equal(x[k],y[k]) for k in ('Vt0','dibl','n','K','Cj','SS')),'unchanged depth core mismatch')
            need(np.max(np.abs(np.log(x['Cint']/y['Cint'])))<=1e-13,'depth Cint changed above permitted roundoff')
            for i,idx in enumerate(ix):
                v=np.array([cp[k][i] for cp in (a,b) for k in CP])
                old=seen[p].get(int(idx))
                if old is None:seen[p][int(idx)]=v
                else:need(np.array_equal(v,old),'anchor repeated membership mismatch')
            acct[cell]={};rows[cell]={}
            for bu,names in BUDGETS.items():
                v=decompose(a,b,x,y,bu,names);rows[cell][bu]=v;acct[cell][bu]=summarize([v])
    need(sum(a['Rs']['held_memberships'] for a in acct.values())==1280,'held membership count')
    anchor={}
    # Only held-union nominal context subset retained. Full primary all-1600 aggregate
    # invariance counts are copied separately (not full composition array analysis).
    for p in 'np':
        vals=np.stack([v for _,v in sorted(seen[p].items())])
        aa={k:vals[:,i] for i,k in enumerate(CP)}
        bb={k:vals[:,i+len(CP)] for i,k in enumerate(CP)}
        anchor[p]={'unique_retained_nominal_contexts':len(vals),'full_primary_WAC_contexts':800,'overlap_repeated_anchors_exact':True}
        for b,ns in BUDGETS.items():
            sh=nominal_metrics(aa,bb,ns,b)
            anchor[p][b]={'share_shift_pp':stats(sh),'component_share_shift_pp':{k:stats(sh[:,i]) for i,k in enumerate(ns)},
                           'original_aggregate_exact':bool(np.array_equal(aa[b],bb[b]))}
    groups={}
    for panel,ss in [('depth4',CELLS[:2]),('hash4',CELLS[2:]),('all8',CELLS)]:
        groups[panel]={}
        for pset in ('n','p','pooled'):
            keys=[p+'_'+s for p in ('np' if pset=='pooled' else pset)for s in ss]
            groups[panel][pset]={b:summarize([rows[k][b] for k in keys]) for b in BUDGETS}
    need(frozen=={k:sha(p) for k,p in paths.items()} and prior_hash==sha(ag),'primary arrays/aggregate changed')
    res={'scope':'algebraic mechanism attribution on primary frozen WAC A/B nominal anchors and held post-depth components; no labels/fit/model/simulation or physical causality',
         'primary_gate_status':j['gates'],'primary_all_pass':j['all_pass'],'primary_adoption':j['adoption'],
         'primary_full_1600_anchor_invariants_from_existing_aggregate':j['nominal_checks'],
         'held_nominal_anchor_subset_only':anchor,'cells':acct,'groups':groups,
         'nominal_full_contexts_no_raw_full_arrays':1600,'held_memberships':1280,
         'primary_data_manifest_private_sha256':frozen,'primary_aggregate_sha256':prior_hash,
         'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),
         'decision':'primary direct endpoint gate failure preserved; algebraic mechanism only, no candidate or carrier promotion'}
    (HERE/'aggregate.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    brief={'scope':res['scope'],'primary_all_pass':res['primary_all_pass'],
           'unique_anchor_subset':{p:v['unique_retained_nominal_contexts'] for p,v in anchor.items()},
           'all8_pooled':{b:groups['all8']['pooled'][b] for b in BUDGETS},
           'depth4_hash4_pooled':{k:{b:{
               'total_shift':groups[k]['pooled'][b]['terms_percent_of_A_postdepth_total']['total_shift'],
               'share_first':groups[k]['pooled'][b]['terms_percent_of_A_postdepth_total']['share_at_A_multiplier'],
               'refit_after_share':groups[k]['pooled'][b]['terms_percent_of_A_postdepth_total']['refit_at_B_partition'],
               'compensation':groups[k]['pooled'][b]['share_first_compensation'],
               'log_component':groups[k]['pooled'][b]['log_component_all']
               }for b in BUDGETS}for k in ('depth4','hash4')}}
    (HERE/'compact.json').write_text(json.dumps(brief,indent=2,allow_nan=False)+'\n')
    print(json.dumps(brief,indent=2,allow_nan=False))
if __name__=='__main__':main()

