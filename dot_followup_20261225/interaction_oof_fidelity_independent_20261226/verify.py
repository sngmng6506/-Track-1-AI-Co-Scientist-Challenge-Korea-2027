"""Independent coarse interaction fidelity scoring on existing primary OOF arrays."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
from freeze_bins import P, KIT, OLD, GEO, PAIRS, get, digest,sha
HERE=Path(__file__).resolve().parent
PRIMARY=P/'task1_oof_endpoint_handoff_20261227'
CSV=PRIMARY/'PRIVATE_HELD_ENDPOINTS_NOT_SUBMISSION.csv'
COLS=['logId_vd0.65_vg0.00','Id_vg0.325_vd0.650','Id_vg0.65_vd0.650','Cgg_vd0_vg0.65']
SUFFIX=['logIoff','Id_lowgate_A','Ion_A','Cgg_F']
NAMES=['log_off','log_low','log_high','Cgg_fF']
MODELS=['B_RBF','offset_RBF']
COEFS={'main_x':[-.5,-.5,.5,.5],'main_y':[-.5,.5,-.5,.5],'interaction':[1.,-1.,-1.,1.]}
def need(c,msg): 
    if not bool(c):raise RuntimeError(msg)
def transform(v):
    v=np.array(v,float,copy=True)
    need(v.ndim==2 and v.shape[1]==4 and np.isfinite(v).all()and (v[:,1:]>0).all(),'invalid endpoint inputs')
    v[:,1]=np.log10(v[:,1]);v[:,2]=np.log10(v[:,2]);v[:,3]*=1e15
    return v
def group_stats(v,g):
    # Independent groupby, not prior np mask-vector implementation.
    q=pd.DataFrame({'g':g,'v':v}).groupby('g',sort=True).v.agg(['count','mean','var'])
    need(q.index.tolist()==[0,1,2,3]and (q['count']>=100).all(),'unsupported group')
    return [(int(x['count']),float(x['mean']),float(x['var']))for _,x in q.iterrows()]
def calc(v,g,sd):
    s=group_stats(v,g);n=[x[0]for x in s];out={}
    for k,cs in COEFS.items():
        est=math.fsum(c*x[1]for c,x in zip(cs,s))
        terms=[c*c*x[2]/x[0]for c,x in zip(cs,s)];varest=math.fsum(terms)
        denom=math.fsum(x*x/(z-1)for x,z in zip(terms,n));need(varest>0 and denom>0 and sd>0,'conditional variance invalid')
        df=varest*varest/denom;se=math.sqrt(varest)
        # Fixed 120-family nominal and Bonferroni, just pattern diagnostic for predictions.
        nominal=se*float(t.ppf(.975,df));bonf=se*float(t.ppf(1-.05/(2*120),df))
        out[k]={'estimate':est,'standardized':est/sd,'SE':se,'df':df,
                'nominal_CI95':[est-nominal,est+nominal],'bonf_CI95':[est-bonf,est+bonf],
                'nominal_CI95_standardized':[(est-nominal)/sd,(est+nominal)/sd],
                'bonf_CI95_standardized':[(est-bonf)/sd,(est+bonf)/sd]}
    D=out['interaction'];mx=out['main_x']['estimate'];my=out['main_y']['estimate']
    ex=bool(D['bonf_CI95'][0]>0 or D['bonf_CI95'][1]<0)
    return out, bool(abs(D['standardized'])>=.10 and abs(D['estimate'])>=.25*max(abs(mx),abs(my)) and ex)
def compare_actual(a,b):
    vals=[]
    for k,v in a.items():
        for field,x in v.items():
            w=b[k][field]
            if isinstance(x,list):vals.extend(abs(k1-k2)for k1,k2 in zip(x,w))
            else:vals.append(abs(x-w))
    return max(vals)
def residual_est(v,g,coef):
    means=[float(z)for z in pd.DataFrame({'v':v,'g':g}).groupby('g',sort=True).v.mean()]
    return math.fsum(a*b for a,b in zip(coef,means))
def stats(errors):
    a=np.asarray(errors,float);need(len(a)>0,'empty summary')
    return {'count':len(a),'MAE':float(np.abs(a).mean()),'RMSE':float(np.sqrt(np.mean(a*a))),'max_abs':float(np.max(np.abs(a)))}
def flatten(records):
    a=[]
    for pol,o in records.items():
        for pair,r in o.items():
            for outcome,v in r.items():
                for k,est in v['observed_contrasts'].items():
                    pred={arm:v['models'][arm]['contrasts'][k]for arm in MODELS}
                    a.append({'polarity':pol,'pair':pair,'outcome':outcome,'kind':k,'observed':est,'material_original':v['original_observed_material']if k=='interaction'else False,'models':pred})
    return a
def summaries(flat):
    grp={'all120':flat,'mains80':[q for q in flat if q['kind']!='interaction'],'interactions40':[q for q in flat if q['kind']=='interaction'],'prior_material4':[q for q in flat if q['kind']=='interaction'and q['material_original']],'prior_nonmaterial36':[q for q in flat if q['kind']=='interaction'and not q['material_original']]}
    for p in 'np':
        for sub in ('mains80','interactions40'):
            grp[p+'_'+sub]=[q for q in grp[sub]if q['polarity']==p]
    out={}
    for k,vs in grp.items():
        z={arm:stats([q['models'][arm]['error_observed_SD']for q in vs])for arm in MODELS}
        u=[abs(q['models']['B_RBF']['error_observed_SD'])for q in vs];v=[abs(q['models']['offset_RBF']['error_observed_SD'])for q in vs]
        out[k]={'error_SD':z,'offset_relative_MAE_change_vs_B_RBF':z['offset_RBF']['MAE']/z['B_RBF']['MAE']-1,'offset_abs_error_improves':sum(a>b for a,b in zip(u,v)),'offset_abs_error_worsens':sum(a<b for a,b in zip(u,v)),'offset_abs_error_exact_ties':sum(a==b for a,b in zip(u,v))}
    raw={}
    for response in NAMES:
        for kind in COEFS:
            vs=[q for q in flat if q['outcome']==response and q['kind']==kind]
            raw[response+'/'+kind]={arm:stats([q['models'][arm]['error_raw']for q in vs])for arm in MODELS}
    return out,raw
def json_native(q):
    if isinstance(q,np.generic):return q.item()
    raise TypeError(type(q).__name__)
def main():
    need(CSV.is_file(),'primary CSV not ready')
    primary_manifest=json.loads((PRIMARY/'PRIVATE_HANDOFF_MANIFEST.json').read_text())
    primary_agg=json.loads((PRIMARY/'aggregate.json').read_text())
    primary_sha=sha(CSV)
    need(primary_sha==primary_manifest['file_sha256'] and primary_manifest['row_count']==2400 and primary_manifest['fit_archive_parity'],'primary manifest parity')
    need(primary_agg['archive_parity']['max_abs_difference']==0 and primary_agg['exact_truth_and_fold_alignment'] and primary_agg['numeric_roundtrip_exact'],'primary archive replay failed')
    need(all(sha(path)==digest0 for path,digest0 in primary_manifest['source_inputs_sha256'].items()),'primary source/input hash mismatch')
    d=pd.read_csv(CSV,dtype={'design_id':str,'type':str},float_precision='round_trip')
    need(d.columns.tolist()==primary_manifest['columns'],'primary schema mismatch')
    need(len(d)==2400 and not d.duplicated(['type','design_id']).any(),'OOF IDs duplicate')
    old=json.loads((OLD/'aggregate.json').read_text());frozen=json.loads((HERE/'INPUT_ONLY_BIN_LOCK.json').read_text())
    need(frozen['observed_archive_sha256']==sha(OLD/'aggregate.json'),'observed archive changed')
    record={};truth_err=0.;max_old=0.;max_residual_err=0.
    for pol in 'np':
        path=KIT/'data'/f'device_train_{pol}.csv';need(sha(path)==old['provided_input_sha256'][pol],'observed input changed')
        obs=pd.read_csv(path,usecols=['design_id','type',*GEO,*COLS],dtype={'design_id':str,'type':str})
        q=d[d.type==pol].set_index('design_id')
        need(len(q)==1200 and q.index.is_unique and set(q.index)==set(obs.design_id),'primary ID membership')
        q=q.loc[obs.design_id].reset_index();need(q.design_id.equals(obs.design_id),'exact input ID order')
        fold,groups=get(obs,pol);need(np.array_equal(q.fold.to_numpy(int),fold),'primary fold alignment')
        y=transform(obs[COLS].to_numpy(float))
        tru=transform(q[['true_'+k for k in SUFFIX]].to_numpy(float))
        truth_err=max(truth_err,float(np.max(np.abs(y-tru))))
        need(truth_err<1e-10,'primary supplied response alignment')
        ys={arm:transform(q[[arm+'_'+k for k in SUFFIX]].to_numpy(float))for arm in MODELS}
        sds=y.std(0,ddof=1);need(np.isfinite(sds).all()and (sds>0).all(),'observed SD')
        record[pol]={}
        for pair,g in groups.items():
            expected=frozen['polarities'][pol]['cells'][pair]
            need(expected['group_fold_ID_digest']==digest(obs.design_id.tolist(),fold,g),'frozen bin/fold digest')
            counts=np.bincount(g,minlength=4).tolist();need(counts==expected['counts'],'frozen bin counts')
            v0=old['per_polarity'][pol][pair];need(v0['supported'],'prior unsupported pair')
            record[pol][pair]={}
            for j,response in enumerate(NAMES):
                arch=v0['responses'][response];sd=sds[j]
                a,am=calc(y[:,j],g,sd)
                dd=max(compare_actual(a,arch['contrasts']),abs(sd-arch['response_sd']))
                max_old=max(max_old,dd);need(dd<=1e-10 and am==arch['material_gate'],'observed contrast archive mismatch')
                z={}
                for arm,yp in ys.items():
                    b,bm=calc(yp[:,j],g,sd);co={}
                    for k,v in b.items():
                        err=v['estimate']-a[k]['estimate']
                        re=residual_est(yp[:,j]-y[:,j],g,COEFS[k])
                        max_residual_err=max(max_residual_err,abs(err-re))
                        need(abs(err-re)<=1e-10,'paired delta contrast closure')
                        co[k]={'prediction_estimate':v['estimate'],'prediction_standardized':v['estimate']/sd,'error_raw':err,'error_observed_SD':err/sd,
                               'same_sign_as_observed':bool(np.sign(v['estimate'])==np.sign(a[k]['estimate']))}
                        if k=='interaction':co[k].update(predicted_material=bm,predicted_bonf_pattern_interval=v['bonf_CI95'])
                    z[arm]={'contrasts':co}
                record[pol][pair][response]={'observed_SD':float(sd),'observed_contrasts':a,'original_observed_material':am,'models':z}
    f=flatten(record);need(len(f)==120,'contrast family count')
    groups,raw=summaries(f)
    interact=[q for q in f if q['kind']=='interaction'];oldmat=[q for q in interact if q['material_original']];oldnon=[q for q in interact if not q['material_original']]
    need(len(oldmat)==4 and len(oldnon)==36,'fixed discoveries count')
    matrows=[dict(polarity=q['polarity'],pair=q['pair'],outcome=q['outcome'],observed=q['observed']['estimate'],models=q['models'])for q in oldmat]
    pattern={}
    for arm in MODELS:
        q=lambda x:x['models'][arm]
        same_sign=lambda x:q(x)['same_sign_as_observed']
        same_material=lambda x:q(x)['predicted_material']
        bilateral=[]
        for pair in {v['pair']for v in oldmat}:
            vv=[x for x in oldmat if x['pair']==pair]
            if len(vv)==2 and all(same_material(v)and same_sign(v)for v in vv):bilateral.append(pair)
        new=[dict(polarity=r['polarity'],pair=r['pair'],outcome=r['outcome'],predicted_D=q(r)['prediction_estimate'],observed_D=r['observed']['estimate'])for r in oldnon if same_material(r)]
        pattern[arm]={'observed_material_sign_retained':sum(same_sign(x)for x in oldmat),'observed_material_flag_retained':sum(same_material(x)for x in oldmat),'observed_same_sign_material_retained':sum(same_sign(x)and same_material(x)for x in oldmat),'bilateral_same_sign_material_retained':sorted(bilateral),'new_model_only_material_flags':new,'all40_same_sign_count':sum(same_sign(x)for x in interact),'nonmaterial36_same_sign_count':sum(same_sign(x)for x in oldnon)}
    need(sha(CSV)==primary_sha,'frozen primary file changed')
    result={'scope':'Direct observed fixed median-bin 120 contrast fidelity on prior held OOF arrays, no fit/selection; predicted material pattern is descriptive mimic not independent uncertainty or causality.',
            'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(__file__),'primary_input_SHA_verified_unchanged':True,'primary_input_sha256':primary_sha,
            'truth_alignment_max_abs_transformed':truth_err,'archived_observed_stats_max_abs_error':max_old,'paired_residual_contrast_max_abs_error':max_residual_err,
            'summary':groups,'raw_units_summary_by_outcome_contrast':raw,'patterns':pattern,'four_prior_material':matrows,'per_polarity':record}
    with (HERE/'aggregate.json').open('x')as h:json.dump(result,h,indent=2,allow_nan=False,default=json_native);h.write('\n')
    print(json.dumps({'summary':groups,'patterns':pattern,'old_obs_max_abs':max_old,'delta_closure':max_residual_err},indent=2,allow_nan=False,default=json_native))
if __name__=='__main__':main()
