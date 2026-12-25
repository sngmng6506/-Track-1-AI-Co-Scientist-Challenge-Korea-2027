"""Synthetic data fixtures only; no kit, real labels, candidate inputs, or weights."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from staged_guard import audit,GuardError,sha,contract_digest,canonical_numeric_digest,FEATURES,UNITS

def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False),encoding='utf-8')
def art(root,p):
    return {'path':str(p.relative_to(root)),'sha256':sha(p),'bytes':p.stat().st_size}
def ck(root,path,meta,x):
    arr={'fixture':np.asarray(x,dtype=np.float64)}
    digest=canonical_numeric_digest(arr)
    np.savez_compressed(path,**arr,metadata_json=np.asarray(json.dumps(meta,sort_keys=True)),array_sha256=np.asarray(digest))
    return {**art(root,path),'array_sha256':digest}
def fixture(root):
    root=Path(root)
    src={};train={}
    for k in ('kit_spec.json','kit_compact.py','frozen_b_task1.py','offset_checkpoint_export.py'):
        p=root/k;p.write_text('synthetic contract '+k);src[k]=art(root,p)
    for k in ('n','p'):
        p=root/f'train_{k}.csv';p.write_text('synthetic no data');train[k]=art(root,p)
    base_meta={'features':FEATURES,'source_sha256':{k:v['sha256'] for k,v in src.items() if not k.startswith('offset')},'train_sha256':{k:v['sha256'] for k,v in train.items()}}
    base=ck(root,root/'base.npz',base_meta,[1,2])
    hm={'base_checkpoint_sha256':base['sha256'],'train_sha256':base_meta['train_sha256'],
        'source_sha256':{'offset_checkpoint_export.py':src['offset_checkpoint_export.py']['sha256']}}
    head=ck(root,root/'head.npz',hm,[3,4])
    digests={k:{q:a[q] for q in ('sha256','array_sha256')} for k,a in (('base',base),('head',head))}
    depdigest=contract_digest({'metadata_sources':{k:v['sha256'] for k,v in src.items()},'training_inputs':base_meta['train_sha256'],'features':FEATURES,'units':UNITS})
    st=[]
    for t,shape in [(1,[600,70]),(2,[7,7]),(3,[40,4])]:
        p=root/f'res_{t}.csv';p.write_text('synthetic fixture, not structural CSV proof')
        s={'task':t,'status':'PRIVATE_CHECKPOINT_VALIDATION_NOT_ADOPTED','nominal_mode':'checkpoint_only',
           'carrier_family':'offset_RBF','carrier_checkpoints':copy.deepcopy(digests),
           'dependency_contract_sha256':depdigest,'output':art(root,p),'claimed_output_shape':shape}
        st.append(s)
    side=root/'task2hold.json';write(side,{'output_sha256':st[1]['output']['sha256'],'numerical_pass':7,
                                         'nominal_range_pass':6,'nominal_range_gate':'HOLD','no_clamp':True})
    st[1]['task2_guard_sidecar']=art(root,side)
    log=root/'runtime2.json';write(log,{
        'schema':'staged-runtime-evidence-v1','task':2,'checkpoints_loaded':digests,'dependency_contract_sha256':depdigest,
        'output_sha256':st[1]['output']['sha256'],'run_mode':'checkpoint_only',
        'guards':{'nominal_fit_calls':0,'nominal_refit_constructor_calls':0,'nominal_train_csv_reads':0,
                  'hidden_label_reads':0,'mc_train_csv_reads':0,'nominal_fit_blocked':True,
                  'nominal_refit_constructor_blocked':True,'training_read_policy_enforced':True},
        'live_nominal_state_sha256_before':'a'*64,'live_nominal_state_sha256_after':'a'*64,
        'live_nominal_arrays_sha256':{k:v['array_sha256'] for k,v in digests.items()}})
    st[1]['runtime_trace']=art(root,log)
    cal=root/'separate_calibration.json';write(cal,{'synthetic':True})
    method=root/'method.py';method.write_text('# synthetic method')
    st[2]['variation_attachment']={'nominal_carrier_checkpoints':copy.deepcopy(digests),
         'scope':'separate_variation_calibration_not_nominal_refit','calibration':art(root,cal),'method_source':art(root,method)}
    st.extend({'task':i,'status':'MISSING_ORIGINAL','reason':'synthetic not run'} for i in [4,5,6])
    return {'schema':'ask-staged-identity-v1','purpose':'PRIVATE_VALIDATION_NOT_SUBMISSION',
            'adopted':False,'official_score_verified':False,'submission_ready':False,
            'carrier':{'family':'offset_RBF','feature_names':FEATURES.copy(),'feature_units':UNITS.copy(),
                       'checkpoints':{'base':base,'head':head},'metadata_source_artifacts':src,
                       'training_artifacts':train,'dependency_contract_sha256':depdigest},
            'stages':st}

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.m=fixture(self.root)
    def tearDown(self):self.tmp.cleanup()
    def assertReject(self,code):
        with self.assertRaisesRegex(GuardError,code):audit(self.root,self.m)
    def rewrite(self,stage,field,k,value):
        a=stage[field];p=self.root/a['path'];d=json.loads(p.read_text());d[k]=value
        write(p,d);stage[field]=art(self.root,p)
    def test_partial_not_adopted(self):
        r=audit(self.root,self.m);self.assertEqual(r['complete_stage_artifacts'],3)
        self.assertEqual(r['reported_guarded_execution_stages'],1);self.assertEqual(r['missing_or_held_archives'],3)
        self.assertEqual(r['stages'][1]['task2_nominal_gate'],'HOLD')
        self.assertFalse(r['submission_ready']);self.assertFalse(r['runtime_evidence_is_authentication'])
        self.assertTrue(r['stages'][1]['live_canonical_array_match_reported'])
        self.assertFalse(r['stages'][0]['execution_authenticity_proven'])
    def test_tampered_checkpoint(self):
        p=self.root/'head.npz';p.write_bytes(p.read_bytes()+b'alter')
        self.assertReject('FILE_DIGEST_MISMATCH')
    def test_rehashed_bad_array(self):
        p=self.root/'head.npz';a=self.m['carrier']['checkpoints']['head']
        with np.load(p,allow_pickle=False) as z: vals={k:z[k] for k in z.files}
        vals['fixture'][0]=5.;np.savez_compressed(p,**vals)
        a.update(art(self.root,p))
        self.assertReject('CHECKPOINT_ARRAY_DIGEST_MISMATCH')
    def test_head_wrong_base(self):
        p=self.root/'head.npz';a=self.m['carrier']['checkpoints']['head']
        with np.load(p,allow_pickle=False) as z: vals={k:z[k] for k in z.files}
        meta=json.loads(str(vals['metadata_json'].item()));meta['base_checkpoint_sha256']='f'*64
        vals['metadata_json']=np.asarray(json.dumps(meta));np.savez_compressed(p,**vals)
        a.update(art(self.root,p));self.assertReject('HEAD_BASE_LINK_MISMATCH')
    def test_source_tamper(self):
        (self.root/'kit_spec.json').write_text('tamper')
        self.assertReject('FILE_DIGEST_MISMATCH')
    def test_feature_units(self):
        self.m['carrier']['feature_units'][0]='meter'; self.assertReject('FEATURE_CONTRACT_MISMATCH')
    def test_mixed_family(self):
        self.m['stages'][1]['carrier_family']='B_RBF';self.assertReject('MIXED_STAGE_CARRIER')
    def test_mixed_head_digest(self):
        self.m['stages'][1]['carrier_checkpoints']['head']['sha256']='f'*64;self.assertReject('MIXED_STAGE_CARRIER')
    def test_refit_disallowed(self):
        self.m['stages'][1]['nominal_mode']='deterministic_refit';self.assertReject('REFIT_OR_NONCHECKPOINT_STAGE')
    def test_missing_stage_record(self):
        self.m['stages'].pop();self.assertReject('STAGE_DUPLICATE_OR_MISSING_TASK')
    def test_missing_stage_fake_artifact(self):
        self.m['stages'][3]['output']=self.m['stages'][0]['output'];self.assertReject('MISSING_STAGE_FALSE_IDENTITY')
    def test_hold_not_pass(self):
        self.rewrite(self.m['stages'][1],'task2_guard_sidecar','nominal_range_gate','PASS')
        self.assertReject('TASK2_INTERNAL_HOLD_NOT_PRESERVED')
    def test_bad_guard_attempt(self):
        p=self.root/'runtime2.json';d=json.loads(p.read_text());d['guards']['nominal_fit_calls']=1
        write(p,d);self.m['stages'][1]['runtime_trace']=art(self.root,p)
        self.assertReject('RUNTIME_FORBIDDEN_ACTIVITY')
    def test_live_state_mutation(self):
        self.rewrite(self.m['stages'][1],'runtime_trace','live_nominal_state_sha256_after','b'*64)
        self.assertReject('LIVE_NOMINAL_STATE_MUTATED_OR_UNOBSERVED')
    def test_live_array_mutation(self):
        self.rewrite(self.m['stages'][1],'runtime_trace','live_nominal_arrays_sha256',{'base':'f'*64})
        self.assertReject('LIVE_CANONICAL_ARRAY_DIGEST_MISMATCH')
    def test_mc_read_not_task2(self):
        p=self.root/'runtime2.json';d=json.loads(p.read_text());d['guards']['mc_train_csv_reads']=1
        write(p,d);self.m['stages'][1]['runtime_trace']=art(self.root,p)
        self.assertReject('RUNTIME_MC_READ_NOT_ALLOWED')
    def test_separate_variation(self):
        self.m['stages'][2]['variation_attachment']['nominal_carrier_checkpoints']['base']['sha256']='f'*64
        self.assertReject('VARIATION_WRONG_NOMINAL_CARRIER')
    def test_wac_without_attachment(self):
        self.m['stages'][5]=copy.deepcopy(self.m['stages'][0]);s=self.m['stages'][5]
        s['task']=6;s['claimed_output_shape']=[15,4]
        self.assertReject('WAC_ATTACHMENT_MISSING')
    def test_path_traversal(self):
        a=self.m['carrier']['checkpoints']['base'];a['path']='../base.npz';self.assertReject('INVALID_ARTIFACT_PATH')
    def test_self_adoption(self):
        self.m['submission_ready']=True;self.assertReject('IMPROPER_ADOPTION_OR_SCORING')

if __name__=='__main__':unittest.main(verbosity=2)
