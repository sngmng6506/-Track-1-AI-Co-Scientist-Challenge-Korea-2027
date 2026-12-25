"""Private Task2 diagnostic replay using exact previously archived Task1 checkpoints only."""
import os,sys,csv,json,hashlib,math
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=BASE.parent
PREV=BASE/'frozen_task2_delivery_20261226'
KIT=next((ROOT/'track1_in/extracted').iterdir()).resolve()
DATA=KIT/'data'
CKDIR={'B':BASE/'delivery/artifacts','B_RBF':BASE/'latent_kernel/checkpoint_private','offset_RBF':BASE/'task1_vt_offset/checkpoint_private'}
FILES={'B':['frozen_b_checkpoint.npz'],'B_RBF':['hybrid_base_B_checkpoint.npz','hybrid_B_RBF_kernel.npz'],'offset_RBF':['offset_base_B_checkpoint.npz','offset_Vt0_scalar_kernel.npz']}
MODELS=tuple(FILES)
ALLOW_NPZ={str((CKDIR[m]/f).resolve()) for m,fl in FILES.items()for f in fl}
COUNTS={'data_spec_open':0,'checkpoint_np_load':0,'polynomial_zero_dummy_fit':0}
def audit(event,args):
    if event!='open' or not args or isinstance(args[0],int):return
    try:p=Path(os.fsdecode(args[0])).resolve()
    except (TypeError,ValueError,OSError):return
    if p.is_relative_to(DATA):
        if p!=DATA/'spec.json':raise RuntimeError('BLOCKED external kit data-file access')
        COUNTS['data_spec_open']+=1
sys.addaudithook(audit)
def forbid(*a,**k):raise RuntimeError('BLOCKED data-frame load or statistical estimator fit in checkpoint-only replay')
pd.read_csv=forbid
Ridge.fit=forbid;StandardScaler.fit=forbid
origpoly=PolynomialFeatures.fit
def polycheck(self,x,*a,**k):
    assert self.degree==3 and not self.include_bias and np.array_equal(x,np.zeros((1,8))),'only existing zero-dummy combinatorics permitted'
    COUNTS['polynomial_zero_dummy_fit']+=1
    return origpoly(self,x,*a,**k)
PolynomialFeatures.fit=polycheck
origload=np.load
def loadcheck(file,*a,**k):
    if str(Path(file).resolve()) not in ALLOW_NPZ or k.get('allow_pickle') is not False:raise RuntimeError('BLOCKED unapproved NPZ/pickle')
    COUNTS['checkpoint_np_load']+=1
    return origload(file,*a,**k)
np.load=loadcheck
sys.path[:0]=[str(BASE/'task2_vt_offset'),str(BASE/'latent_kernel'),str(BASE/'task1_vt_offset'),str(BASE/'delivery')]
from task2_offset_replay import compare,root_compare
from task2_iso_replay import SPEC,replay,metrics
import frozen_b_task1 as f,hybrid_checkpoint_export as h,offset_checkpoint_export as o

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def readj(p):return json.loads(p.read_text())
def verify_old_manifest():
    manifest=(PREV/'MANIFEST.sha256').read_text().splitlines()
    for line in manifest:
        expected,name=line.split('  ',1);assert sha(PREV/name)==expected,'old package changed'
    return sha(PREV/'MANIFEST.sha256')
def diff(a,b):
    assert type(a)==type(b),(type(a),type(b))
    if isinstance(a,dict):
        assert set(a)==set(b),(set(a),set(b))
        return max((diff(a[k],b[k])for k in a),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((diff(x,y)for x,y in zip(a,b)),default=0.)
    if type(a)==float:
        assert math.isfinite(a)and math.isfinite(b)
        return abs(a-b)
    assert a==b
    return 0.
def load_model(name):
    d=CKDIR[name]
    fit=readj(d/'fit_and_check.json')
    exp=readj(d/'export_only.json')
    if name=='B':
        model,meta,digest=f.load_checkpoint(d/FILES[name][0])
        ckhash=sha(d/FILES[name][0]);assert ckhash==fit['checkpoint_sha256']==exp['checkpoint_sha256']
        assert digest==fit['canonical_array_sha256']==exp['canonical_array_sha256']
        assert meta==fit['meta']
        digest_info={'file_sha256':ckhash,'canonical_array_sha256':digest}
        first='alternate_b_task1_curves.csv';other='alternate_b_task1_curves_replay.csv'
    else:
        mod=h if name=='B_RBF' else o
        model,meta,digest_info=mod.load(d)
        assert digest_info==fit['digests']==exp['digests'] and meta==fit['metadata']
        first=mod.CURVES_NAME;other=mod.REPLAY_NAME
    assert sha(d/first)==fit['task1']['sha256']==exp['task1']['sha256']==sha(d/other)
    return model,dict(checkpoint_digests=digest_info,previous_fit_receipt_sha256=sha(d/'fit_and_check.json'),previous_task1_checkpoint_export_receipt_sha256=sha(d/'export_only.json'),previous_both_Task1_csv_match=True,
                      loader_metadata_sha256=hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()).hexdigest(),source_hash_contract_verified=True,archived_train_provenance_bound_not_reread=True)
def run(name):
    initial=COUNTS.copy()
    model,provenance=load_model(name)
    s,rows,checks=replay(model)
    s['max_grid_log_leak_diff']=max(q['max_grid_log_leak_diff']for q in checks)
    ref=dict(SPEC['reference_device'],W=20.)
    d=dict(ref);d['Tsh']+=next(q['step']for q in SPEC['knob_steps']if q['knob']=='Tsh')
    edge=SPEC['bounds']['Vth0'][1];base=metrics(model,ref);endpoint=metrics(model,dict(d,Vth0=edge))
    tsh=next(q for q in checks if q['knob']=='Tsh')
    s['Tsh_upper_edge']={'root_minus_upper_V':float(tsh['root']-edge),'endpoint_leak_pct':float(100*(endpoint['leak']/base['leak']-1)),'within_nominal':bool(tsh['in_nominal'])}
    p=PREV/f'TASK2_{name}_PRIVATE_DIAGNOSTIC_NOT_SUBMISSION.csv'
    with p.open(newline='',encoding='utf8')as z:
        rd=csv.DictReader(z);cols=rd.fieldnames;oldrows=list(rd)
    assert len(oldrows)==len(rows)==7
    assert all(a['knob']==b['knob']and int(a['rank'])==b['rank']for a,b in zip(oldrows,rows))
    assert cols==['rank','knob','Ieff','Ioff','Cgg','Rs','tpd_iso_pct']
    rowdiff=max(abs(float(a[k])-b[k])for a,b in zip(oldrows,rows)for k in cols[2:])
    side=readj(PREV/f'TASK2_{name}_PRIVATE_DIAGNOSTIC_CHECKS.json')
    assert side['csv_sha256']==sha(p)
    summarydiff=diff(s,side['model_aggregate'])
    labelmap={z['label']:z['knob']for z in SPEC['knob_steps']}
    ckmap={q['knob']:q for q in checks}
    detailed=[dict(label=r['knob'],rank=r['rank'],tpd_iso_pct=r['tpd_iso_pct'],**ckmap[labelmap[r['knob']]])for r in rows]
    checkdiff=diff(detailed,side['rows'])
    assert max(rowdiff,summarydiff,checkdiff)<=1e-8
    assert all(set(q)==set(cols) and all(math.isfinite(q[k])for k in cols[2:])for q in rows)
    assert [q['rank']for q in rows]==list(range(1,8))
    assert all(rows[i]['tpd_iso_pct']<=rows[i+1]['tpd_iso_pct']for i in range(6))
    assert s['engineering_gate']=='PASS'and s['numerical_pass']==7 and s['nominal_range_gate']=='HOLD'and s['nominal_range_pass']==6
    assert [q['knob']for q in checks if not q['in_nominal']]==['Tsh']
    increments={k:COUNTS[k]-initial[k]for k in COUNTS}
    assert increments['checkpoint_np_load']==len(FILES[name]) and increments['polynomial_zero_dummy_fit']==2
    return dict(summary=s,rows=rows,checks=checks,detailed=detailed,prior_row_max_abs_diff=rowdiff,prior_summary_max_abs_diff=summarydiff,prior_check_max_abs_diff=checkdiff,all_old_labels_ranks_match=True,provenance=provenance,guard_counts=increments)
def writej(p,x):
    with p.open('x',encoding='utf8')as z:json.dump(x,z,indent=2,allow_nan=False);z.write('\n')
def main():
    old_manifest=verify_old_manifest()
    prior_archive=readj(BASE/'task2_vt_offset/aggregate.json')
    assert all(sha(BASE/k)==v for k,v in prior_archive['source_sha256'].items())
    with (KIT/'submission_templates/task2_knob.csv').open(encoding='utf8')as z:
        columns=next(csv.reader(z))
    assert columns==['rank','knob','Ieff','Ioff','Cgg','Rs','tpd_iso_pct']
    with ProcessPoolExecutor(max_workers=3)as pool:result=dict(zip(MODELS,pool.map(run,MODELS)))
    prevdiff={}
    for m in ('B','B_RBF'):
        c=compare(result['offset_RBF']['rows'],result[m]['rows']);c.update(root_compare(result['offset_RBF']['checks'],result[m]['checks']))
        prevdiff['offset_vs_'+m]=diff(c,prior_archive['comparison_offset_vs_baselines'][m])
    prevdiff['B_RBF_vs_B']=diff(compare(result['B_RBF']['rows'],result['B']['rows']),prior_archive['previous_B_RBF_vs_B_replay'])
    assert max(prevdiff.values())<=1e-8
    scope='PRIVATE NON-SUBMISSION. Exact Task1 saved checkpoint reuse. No training CSV/MC/WAC/test labels or statistical fit; numerical PASS 7/7 but internal nominal HOLD 6/7 Tsh. No adoption, source scorer or hidden score.'
    aggregate={}
    for m,res in result.items():
        p=HERE/f'TASK2_{m}_PRIVATE_CHECKPOINT_ONLY_DIAGNOSTIC_NOT_SUBMISSION.csv'
        with p.open('x',newline='',encoding='utf8')as z:
            w=csv.DictWriter(z,fieldnames=columns,lineterminator='\n');w.writeheader()
            for r in res['rows']:w.writerow({k:format(v,'.17g')if type(v)==float else v for k,v in r.items()})
        with p.open(newline='',encoding='utf8')as z:rd=csv.DictReader(z);assert rd.fieldnames==columns;reload=list(rd)
        assert len(reload)==7 and all(int(a['rank'])==b['rank']and a['knob']==b['knob']and all(float(a[k])==b[k]for k in columns[2:])for a,b in zip(reload,res['rows']))
        side=HERE/f'TASK2_{m}_PRIVATE_CHECKPOINT_ONLY_CHECKS.json'
        writej(side,dict(scope=scope,model=m,csv=p.name,csv_sha256=sha(p),model_summary=res['summary'],rows=res['detailed'],provenance=res['provenance'],guard_counts=res['guard_counts']))
        aggregate[m]=dict(rows=7,columns=7,exact_template=True,double_roundtrip=True,all_finite=True,numerical_pass=7,nominal_range_pass=6,nominal_gate='HOLD',
                          prior_row_max_abs_diff=res['prior_row_max_abs_diff'],prior_summary_max_abs_diff=res['prior_summary_max_abs_diff'],prior_check_max_abs_diff=res['prior_check_max_abs_diff'],prior_rank_labels_exact=True,
                          source_loader_verified=True,checkpoint_receipts_matched=True,prior_task1_exports_hash_matched=True,guard_counts=res['guard_counts'],private_csv_sha256=sha(p),private_checks_sha256=sha(side))
    assert old_manifest==verify_old_manifest()
    writej(HERE/'aggregate.json',dict(scope=scope,original_refit_manifest_verified_unchanged=True,original_refit_manifest_sha256=old_manifest,prior_source_hashes_all_match=True,prior_comparison_numeric_max_abs_difference=prevdiff,template_sha256=sha(KIT/'submission_templates/task2_knob.csv'),model_outputs=aggregate,entry_source_sha256=sha(Path(__file__)),lock_sha256=sha(HERE/'LOCK.md')))
    with (HERE/'MANIFEST.sha256').open('x')as z:z.writelines(f'{sha(p)}  {p.name}\n'for p in sorted(HERE.iterdir())if p.is_file()and p.name!='MANIFEST.sha256')
    print(json.dumps({m:{k:v for k,v in x.items()if not k.endswith('sha256')}for m,x in aggregate.items()},allow_nan=False))
    print('comparison maximum discrepancy:',max(prevdiff.values()),'previous refit archive intact')
if __name__=='__main__':main()
