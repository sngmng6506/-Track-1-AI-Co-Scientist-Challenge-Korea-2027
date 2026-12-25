"""Read-only staged nominal-carrier provenance guard, ASK Track1.

Artifact and claim consistency validation, NOT a proof a runtime trace is true,
NOT an evaluator or submission readiness tool. Outputs only named statuses and
aggregate counts; does not expose actual hashes, paths, values or input IDs.
Treat manifest as an independently recorded lock (check its known trusted digest
externally). Changing both the data and a self-authored lock can fool a hash
contract. Execution claims should be independently replayed and reviewed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np

FEATURES=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
UNITS=['nm','nm','nm','nm','dimensionless','log10_cm^-3','V','nm']
FAMILIES={'B':{'base'},'B_RBF':{'base','head'},'offset_RBF':{'base','head'}}
STATUS_MISSING={'MISSING_ORIGINAL','HOLD_NO_AUTHORIZED_EVAL','HOLD_NOT_RUN'}
SHAPE={1:[600,70],2:[7,7],3:[40,4],4:[5,12],5:[5,14],6:[15,4]}

class GuardError(ValueError): pass

def need(ok,code):
    if not ok: raise GuardError(code)

def is_sha(s): return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024*1024): h.update(chunk)
    return h.hexdigest()

def parse_json(path):
    # Duplicate keys and NaN are invalid for an identity-bearing manifest/log.
    def obj(pairs):
        out={}
        for k,v in pairs:
            need(k not in out,'DUPLICATE_JSON_KEY')
            out[k]=v
        return out
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=obj,
                      parse_constant=lambda _:(_ for _ in ()).throw(GuardError('NONFINITE_JSON')))

def get_path(root,rel):
    need(isinstance(rel,str) and rel and '\\' not in rel,'INVALID_ARTIFACT_PATH')
    p=Path(rel)
    need(not p.is_absolute() and not any(s in ('..','.') for s in p.parts),'INVALID_ARTIFACT_PATH')
    abs_path=root/p
    need(abs_path.is_file(),'ARTIFACT_MISSING')
    need(abs_path.resolve().is_relative_to(root.resolve()),'ARTIFACT_OUTSIDE_ROOT')
    # For clear declared identity, reject symbolic links in the specified path.
    need(not any((root.joinpath(*p.parts[:i])).is_symlink() for i in range(1,len(p.parts)+1)),
         'ARTIFACT_SYMLINK')
    return abs_path

def verify_artifact(root,a):
    need(isinstance(a,dict) and is_sha(a.get('sha256')),'INVALID_FILE_DIGEST')
    p=get_path(root,a.get('path'))
    need(sha(p)==a['sha256'],'FILE_DIGEST_MISMATCH')
    if 'bytes' in a:
        need(type(a['bytes']) is int and a['bytes']==p.stat().st_size,'BYTE_COUNT_MISMATCH')
    return p

def canonical_numeric_digest(arrays):
    """Existing frozen_b_task1 canonical algorithm (not compressed container SHA).
    Excludes metadata_json and array_sha256; metadata/source identity bound separately.
    """
    h=hashlib.sha256()
    for k in sorted(set(arrays)-{'metadata_json','array_sha256'}):
        a=np.asarray(arrays[k])
        need(a.dtype.kind in 'biufc' and np.isfinite(a).all(),'NONNUMERIC_OR_NONFINITE_ARRAY')
        a=np.ascontiguousarray(a.astype(a.dtype.newbyteorder('<'),copy=False))
        h.update(k.encode()+b'\0');h.update(str(a.dtype).encode()+b'\0')
        h.update(json.dumps(a.shape,separators=(',',':')).encode()+b'\0');h.update(a.tobytes(order='C'))
    return h.hexdigest()

def inspect_checkpoint(root,a):
    p=verify_artifact(root,a)
    need(p.suffix=='.npz','CHECKPOINT_NOT_NPZ')
    with np.load(p,allow_pickle=False) as z:
        need(len(z.files)==len(set(z.files)) and {'metadata_json','array_sha256'}<=set(z.files),
             'CHECKPOINT_METADATA_KEYS')
        arrays={k:z[k] for k in z.files}
    need(len(arrays)>2 and arrays['metadata_json'].ndim==arrays['array_sha256'].ndim==0,
         'CHECKPOINT_METADATA_SHAPE')
    d=canonical_numeric_digest(arrays)
    need(is_sha(a.get('array_sha256')) and d==a['array_sha256']==str(arrays['array_sha256'].item()),
         'CHECKPOINT_ARRAY_DIGEST_MISMATCH')
    meta=json.loads(str(arrays['metadata_json'].item()))
    need(isinstance(meta,dict),'CHECKPOINT_METADATA_NOT_OBJECT')
    return meta,{'sha256':a['sha256'],'array_sha256':d}

def contract_digest(mapping):
    return hashlib.sha256(json.dumps(mapping,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def validate_trace(artifact,root,task,carrier_digests,dependency_digest,output_digest=None):
    """Cross-check actual trace JSON on disk. Trace flags are *reported evidence*."""
    p=verify_artifact(root,artifact);e=parse_json(p)
    need(e.get('schema')=='staged-runtime-evidence-v1' and e.get('task')==task,
         'RUNTIME_TRACE_SCHEMA_OR_TASK')
    need(e.get('checkpoints_loaded')==carrier_digests,'RUNTIME_CARRIER_MISMATCH')
    need(e.get('dependency_contract_sha256')==dependency_digest,'RUNTIME_SOURCE_CONTRACT_MISMATCH')
    if output_digest is not None: need(e.get('output_sha256')==output_digest,'RUNTIME_OUTPUT_MISMATCH')
    need(e.get('run_mode')=='checkpoint_only','RUNTIME_NOT_CHECKPOINT_ONLY')
    guard=e.get('guards')
    need(isinstance(guard,dict),'RUNTIME_GUARDS_MISSING')
    for key in ('nominal_fit_calls','nominal_refit_constructor_calls','nominal_train_csv_reads','hidden_label_reads'):
        need(type(guard.get(key)) is int and guard[key]==0,'RUNTIME_FORBIDDEN_ACTIVITY')
    for key in ('nominal_fit_blocked','nominal_refit_constructor_blocked','training_read_policy_enforced'):
        need(guard.get(key) is True,'RUNTIME_GUARD_NOT_ENABLED')
    if task in (1,2):
        need(type(guard.get('mc_train_csv_reads')) is int and guard['mc_train_csv_reads']==0,
             'RUNTIME_MC_READ_NOT_ALLOWED')
    else:
        need(type(guard.get('mc_train_csv_reads')) is int and guard['mc_train_csv_reads']>=0,
             'RUNTIME_MC_READ_POLICY_UNSTATED')
        if guard['mc_train_csv_reads']:
            need(guard.get('mc_train_reads_separately_calibrated') is True,
                 'RUNTIME_MC_READ_POLICY_UNSTATED')
    before=e.get('live_nominal_state_sha256_before');after=e.get('live_nominal_state_sha256_after')
    need(is_sha(before) and before==after,'LIVE_NOMINAL_STATE_MUTATED_OR_UNOBSERVED')
    # State fingerprint may be a separate algorithm over live model objects; do not
    # equate it to NPZ canonical array hashes unless matching role arrays supplied.
    live=e.get('live_nominal_arrays_sha256')
    if live is not None:
        need(live=={k:v['array_sha256'] for k,v in carrier_digests.items()},
             'LIVE_CANONICAL_ARRAY_DIGEST_MISMATCH')
    return {
        'runtime_trace_hash_bound':True,
        'guarded_no_fit_reported':True,  # actual execution must be independently reviewed
        'live_nominal_state_stability_reported':True,
        'live_canonical_array_match_reported':live is not None,
        'execution_authenticity_proven':False
    }

def audit(root,m):
    root=Path(root).resolve()
    need(m.get('schema')=='ask-staged-identity-v1','MANIFEST_SCHEMA')
    need(m.get('purpose')=='PRIVATE_VALIDATION_NOT_SUBMISSION','MANIFEST_PURPOSE')
    need(all(m.get(k) is False for k in ('adopted','official_score_verified','submission_ready')),
         'IMPROPER_ADOPTION_OR_SCORING')
    c=m.get('carrier')
    need(isinstance(c,dict) and c.get('family') in FAMILIES,'UNKNOWN_CARRIER')
    need(c.get('feature_names')==FEATURES and c.get('feature_units')==UNITS,'FEATURE_CONTRACT_MISMATCH')
    ck=c.get('checkpoints')
    need(isinstance(ck,dict) and set(ck)==FAMILIES[c['family']],'CHECKPOINT_ROLE_MISMATCH')
    meta={};digests={}
    for k,a in ck.items(): meta[k],digests[k]=inspect_checkpoint(root,a)
    if 'head' in ck:
        need(meta['head'].get('base_checkpoint_sha256')==digests['base']['sha256'],
             'HEAD_BASE_LINK_MISMATCH')
        need(meta['head'].get('train_sha256')==meta['base'].get('train_sha256'),
             'HEAD_BASE_TRAIN_PROVENANCE_MISMATCH')
    need(meta['base'].get('features')==FEATURES,'CHECKPOINT_FEATURE_ORDER_MISMATCH')
    # All source and train digests declared by existing checkpoint metadata must
    # bind actual input bytes (read-only SHA; not parsing nominal train labels).
    deps=c.get('metadata_source_artifacts');train=c.get('training_artifacts')
    need(isinstance(deps,dict) and isinstance(train,dict),'DEPENDENCIES_MISSING')
    want={}
    for md in meta.values():
        src=md.get('source_sha256')
        need(isinstance(src,dict) and bool(src) and all(is_sha(v) for v in src.values()),
             'CHECKPOINT_SOURCE_METADATA_MISSING')
        for name,h in src.items():
            need(name not in want or want[name]==h,'CHECKPOINT_SOURCE_CONFLICT')
            want[name]=h
    need(set(deps)==set(want),'SOURCE_ARTIFACT_NAMES_MISMATCH')
    for name,a in deps.items():
        verify_artifact(root,a);need(a['sha256']==want[name],'SOURCE_METADATA_DIGEST_MISMATCH')
    t=meta['base'].get('train_sha256')
    need(isinstance(t,dict) and set(t)=={'n','p'} and all(is_sha(v) for v in t.values()),
         'CHECKPOINT_TRAIN_METADATA_MISSING')
    need(set(train)==set(t),'TRAIN_ARTIFACT_NAMES_MISMATCH')
    for name,a in train.items():
        verify_artifact(root,a);need(a['sha256']==t[name],'TRAIN_METADATA_DIGEST_MISMATCH')
    depdigest=contract_digest({'metadata_sources':want,'training_inputs':t,'features':FEATURES,'units':UNITS})
    need(c.get('dependency_contract_sha256')==depdigest,'DEPENDENCY_CONTRACT_MISMATCH')
    st=m.get('stages');need(isinstance(st,list),'STAGES_NOT_ARRAY')
    need(all(isinstance(s,dict) and type(s.get('task')) is int for s in st),'STAGE_TASK_INVALID')
    need(sorted(s['task'] for s in st)==list(range(1,7)),'STAGE_DUPLICATE_OR_MISSING_TASK')
    out={}
    for s in st:
        task=s['task'];r={'task':task,'nominal_checkpoint_artifacts_verified':False,
                          'nominal_identity_claim_consistent':False,'runtime_trace_hash_bound':False,
                          'guarded_no_fit_reported':False,'live_nominal_state_stability_reported':False,
                          'live_canonical_array_match_reported':False,'execution_authenticity_proven':False,
                          'official_score_verified':False,'adopted':False}
        out[task]=r
        if s.get('status') in STATUS_MISSING:
            need(isinstance(s.get('reason'),str) and bool(s['reason']),'MISSING_STAGE_REASON')
            need(not any(k in s for k in ('runtime_trace','output','carrier_checkpoints','variation_attachment','wac_attachment','source_evidence')),
                 'MISSING_STAGE_FALSE_IDENTITY')
            r['status']=s['status'];continue
        need(s.get('status')=='PRIVATE_CHECKPOINT_VALIDATION_NOT_ADOPTED',
             'INVALID_STAGE_STATUS')
        need(s.get('nominal_mode')=='checkpoint_only','REFIT_OR_NONCHECKPOINT_STAGE')
        need(s.get('carrier_family')==c['family'] and s.get('carrier_checkpoints')==digests,
             'MIXED_STAGE_CARRIER')
        need(s.get('dependency_contract_sha256')==depdigest,'STAGE_SOURCE_CONTRACT_MISMATCH')
        r.update(nominal_checkpoint_artifacts_verified=True,nominal_identity_claim_consistent=True)
        evidence=s.get('source_evidence',[])
        need(isinstance(evidence,list),'SOURCE_EVIDENCE_NOT_ARRAY')
        for a in evidence: verify_artifact(root,a)
        r['source_evidence_artifacts_hash_bound']=len(evidence)
        output_digest=None
        if 'output' in s:
            verify_artifact(root,s['output']);output_digest=s['output']['sha256']
            need(s.get('claimed_output_shape')==SHAPE[task],'OUTPUT_SHAPE_CLAIM_MISMATCH')
        else:
            need(task>=4,'EARLY_STAGE_OUTPUT_MISSING')
        if task==2:
            # Evidence for numerical/nominal guard kept separate from file shape.
            a=s.get('task2_guard_sidecar')
            need(isinstance(a,dict),'TASK2_SIDECAR_MISSING')
            side=parse_json(verify_artifact(root,a))
            need(side.get('output_sha256')==output_digest,'TASK2_SIDECAR_OUTPUT_MISMATCH')
            need(side.get('nominal_range_gate')=='HOLD' and side.get('nominal_range_pass')==6
                 and side.get('numerical_pass')==7 and side.get('no_clamp') is True,
                 'TASK2_INTERNAL_HOLD_NOT_PRESERVED')
            r['task2_nominal_gate']='HOLD'
        if task in (3,4,5):
            v=s.get('variation_attachment')
            need(isinstance(v,dict),'VARIATION_ATTACHMENT_MISSING')
            need(v.get('nominal_carrier_checkpoints')==digests,'VARIATION_WRONG_NOMINAL_CARRIER')
            need(v.get('scope')=='separate_variation_calibration_not_nominal_refit',
                 'VARIATION_SCOPE_UNDECLARED')
            verify_artifact(root,v['calibration'])
            verify_artifact(root,v['method_source'])
            r['variation_attachment_hash_bound']=True
        elif 'variation_attachment' in s: raise GuardError('UNEXPECTED_VARIATION_ATTACHMENT')
        if task==6:
            w=s.get('wac_attachment')
            need(isinstance(w,dict),'WAC_ATTACHMENT_MISSING')
            need(w.get('nominal_carrier_checkpoints')==digests,'WAC_WRONG_NOMINAL_ANCHOR')
            need(w.get('scope')=='separate_wac_head_on_frozen_nominal_carrier','WAC_SCOPE_UNDECLARED')
            verify_artifact(root,w['residual_head'])
            verify_artifact(root,w['method_source'])
            r['wac_attachment_hash_bound']=True
        elif 'wac_attachment' in s: raise GuardError('UNEXPECTED_WAC_ATTACHMENT')
        if 'runtime_trace' in s:
            if 'output' not in s:
                need(s.get('validation_evidence') is not None,'NO_OUTPUT_VALIDATION_EVIDENCE_MISSING')
                verify_artifact(root,s['validation_evidence'])
                output_digest=s['validation_evidence']['sha256']
            r.update(validate_trace(s['runtime_trace'],root,task,digests,depdigest,output_digest))
            r['status']='ARTIFACT_IDENTITY_AND_GUARDED_EXECUTION_REPORTED'
        else:
            r['status']='ARTIFACT_IDENTITY_ONLY_NO_RUNTIME_PROOF'
        if task>=4:
            # Partial engineering validation is not enough to assert a final
            # candidate file, official independent oracle, or true optimizer.
            r['downstream_independent_evaluation']='UNVERIFIED'
        if s.get('independent_runtime_replay'):
            art=s['independent_runtime_replay']
            q=validate_trace(art,root,task,digests,depdigest,output_digest)
            need(r['runtime_trace_hash_bound'],'INDEPENDENT_REPLAY_WITHOUT_PRIMARY_TRACE')
            need(art['sha256']!=s['runtime_trace']['sha256'],'DUPLICATED_RUNTIME_TRACE')
            r['distinct_independent_replay_trace_reported']=True
            r['independent_runtime_replay_cryptographically_authenticated']=False
    return {'status':'LOCAL_PROVENANCE_AUDIT_NOT_SUBMISSION','complete_stage_artifacts':sum(
               r['nominal_checkpoint_artifacts_verified'] for r in out.values()),
            'reported_guarded_execution_stages':sum(r['guarded_no_fit_reported'] for r in out.values()),
            'missing_or_held_archives':sum(s.get('status') in STATUS_MISSING for s in st),
            'stages':[out[k] for k in sorted(out)],
            'official_score_verified':False,'adopted':False,'submission_ready':False,
            'runtime_evidence_is_authentication':False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path,help='Authorized artifact subtree, read only.')
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--expected-manifest-sha256',help='Optional independently recorded lock SHA.')
    arg=p.parse_args()
    try:
        if arg.expected_manifest_sha256 is not None:
            need(sha(arg.manifest)==arg.expected_manifest_sha256,'TRUSTED_MANIFEST_DIGEST_MISMATCH')
        r=audit(arg.root,parse_json(arg.manifest));print(json.dumps(r,indent=2));return 0
    except GuardError as e:
        print(json.dumps({'status':'REJECT_LOCAL_PROVENANCE','reason_code':str(e),
                          'submission_ready':False,'adopted':False}));return 2
    except (OSError,ValueError,TypeError,KeyError,AttributeError,EOFError):
        print(json.dumps({'status':'REJECT_LOCAL_PROVENANCE','reason_code':'INVALID_OR_MISSING_ARTIFACT',
                          'submission_ready':False,'adopted':False}));return 2
if __name__=='__main__':raise SystemExit(main())
