"""Work-function-anchored threshold model transfer to unchanged Task2 engineering replay."""
import os,sys,json,hashlib
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'latent_kernel'),str(ROOT/'delivery'),str(ROOT/'task1_vt_offset')]
from task2_hybrid_replay import replay_or_hold,compare,metrics,SPEC,SmoothLeakageCircuitModel,HybridCircuitModel
from offset_circuit_model import OffsetCircuitModel

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def arm(name):
    ctor={'B':SmoothLeakageCircuitModel,'B_RBF':HybridCircuitModel,'offset_RBF':OffsetCircuitModel}[name]
    model=ctor()
    s,r,c=replay_or_hold(model)
    if c:
        s['max_grid_log_leak_diff']=max(q['max_grid_log_leak_diff'] for q in c)
        ref=dict(SPEC['reference_device'],W=20.)
        d=dict(ref)
        d['Tsh']+=next(q['step']for q in SPEC['knob_steps']if q['knob']=='Tsh')
        edge=SPEC['bounds']['Vth0'][1]
        root=next(q['root'] for q in c if q['knob']=='Tsh')
        base=metrics(model,ref);endpoint=metrics(model,dict(d,Vth0=edge))
        s['Tsh_upper_edge']={
            'root_minus_upper_V':float(root-edge),
            'endpoint_leak_pct':float(100*(endpoint['leak']/base['leak']-1)),
            'within_nominal':bool(next(q['in_nominal'] for q in c if q['knob']=='Tsh')),
        }
    return s,r,c

def root_compare(a,b):
    ar={q['knob']:q['root'] for q in a};br={q['knob']:q['root'] for q in b}
    d=np.array([ar[k]-br[k]for k in ar])
    return {'mean_abs_root_shift_V':float(np.mean(abs(d))),'max_abs_root_shift_V':float(np.max(abs(d)))}

def fingerprint(s,arch):
    for k in ('numerical_pass','nominal_range_pass','engineering_gate','nominal_range_gate'):
        assert s[k]==arch[k],(k,s[k],arch[k])
    assert len(s['outside_nominal'])==len(arch['outside_nominal'])
    for a,b in zip(s['outside_nominal'],arch['outside_nominal']):
        assert a['knob']==b['knob']
        for k in ('out_of_nominal_V','endpoint_leak_pct'):
            assert abs(a[k]-b[k])<1e-8,(k,a[k],b[k])
    return max(abs(s[k]-arch[k])for k in ('max_abs_self_leak_pct','max_abs_bisection_delta_pp','max_grid_log_leak_diff'))

def main():
    arch=json.loads((HERE/'baseline_fingerprint.json').read_text())
    arms={}
    with ProcessPoolExecutor(max_workers=3)as pool:
        tasks={pool.submit(arm,k):k for k in ('B','B_RBF','offset_RBF')}
        for fut in as_completed(tasks):
            k=tasks[fut];arms[k]=fut.result()
            print('ARM',k,json.dumps(arms[k][0],allow_nan=False),flush=True)
    fp={k:fingerprint(arms[k][0],arch[k]) for k in ('B','B_RBF')}
    assert max(fp.values())<1e-8,fp
    original=compare(arms['B_RBF'][1],arms['B'][1])
    old=arch['comparison']['B']
    assert all(abs(original[k]-old[k])<1e-8 for k in old),(original,old)
    comps={}
    if arms['offset_RBF'][1] is not None:
        for name in ('B','B_RBF'):
            comps[name]=compare(arms['offset_RBF'][1],arms[name][1])
            comps[name].update(root_compare(arms['offset_RBF'][2],arms[name][2]))
    d={
        'scope':'Fixed Task2, each arm iso-matched to own predicted reference; participant surrogate only; no actual circuit oracle/hidden score/adoption/new MC.',
        'models':{k:arms[k][0] for k in ('B','B_RBF','offset_RBF')},
        'comparison_offset_vs_baselines':comps,
        'previous_baseline_fingerprint_max_abs':fp,
        'previous_B_RBF_vs_B_replay':original,
        'source_sha256':{
            str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'LOCK.md',HERE/'baseline_fingerprint.json',ROOT/'delivery/task2_iso_replay.py',ROOT/'latent_kernel/task2_hybrid_replay.py',ROOT/'task1_vt_offset/offset_circuit_model.py')
        },
    }
    (HERE/'aggregate.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('AGGREGATE',json.dumps(d,indent=2,allow_nan=False))
if __name__=='__main__':main()
