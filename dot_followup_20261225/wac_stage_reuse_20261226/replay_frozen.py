"""Checkpoint-only nominal Stage 1 reuse on fixed observed WAC contexts.

No new WAC role/depth search or candidate generation. Refit only the exact
already-defined WAC residual per old holdout cell; compare previously saved
metrics. No new nominal fit or test/MC CSV reads.
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[k]="1"
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery')]
import wac_offset_transfer as w
import offset_checkpoint_export as oc
import frozen_b_task1 as bc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask

def need(cond,msg):
    if not bool(cond): raise ValueError(msg)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    old_path=P/'wac_offset_transfer'/'aggregate.json'
    old = json.loads(old_path.read_text())
    b_path=P/'delivery'/'artifacts'/'frozen_b_checkpoint.npz'
    oo=P/'task1_vt_offset'/'checkpoint_private'
    ob_path=oo/oc.BASE_NAME; ok_path=oo/oc.OFFSET_NAME
    src_paths=[P/'wac_offset_transfer'/'wac_offset_transfer.py',P/'wac_restricted'/'wac_restricted.py',
               P/'task1_vt_offset'/'offset_checkpoint_export.py',P/'delivery'/'frozen_b_task1.py',P/'task1_vt_offset'/'offset_circuit_model.py']
    wac_paths={p:b.KIT/'data'/f'wac_train_{p}.csv' for p in 'np'}
    private_inputs=[old_path,b_path,ob_path,ok_path,*src_paths,*wac_paths.values()]
    init_digest={str(p.relative_to(P) if P in p.parents else p.relative_to(b.KIT)):sha(p) for p in private_inputs}
    need(sha(b_path)==sha(ob_path),'underlying B checkpoint file mismatch')
    need(sha(src_paths[0])==old['source_sha256'],'prior WAC transfer source differs')
    need(sha(src_paths[1])==old['prior_wac_restricted_source_sha256'],'prior WAC restricted source differs')
    need(sha(src_paths[4])==old['offset_circuit_model_sha256'],'prior nominal offset source differs')
    # Checkpoints validate source hashes/semantic digests. CSV guard prevents accidental nominal
    # re-fit and protects official test data, variation data or new label reads.
    original_read=pd.read_csv; reads=[]
    allow={p.resolve() for p in wac_paths.values()}
    def guarded_read(path,*args,**kwargs):
        pp=Path(path).resolve();need(pp in allow,'unexpected CSV read')
        reads.append(pp.name);return original_read(path,*args,**kwargs)
    pd.read_csv=guarded_read
    try:
        loaded_B,_,_=bc.load_checkpoint(b_path)
        loaded_offset,_,_=oc.load(oo)
        results={}; lineages={}
        for p in 'np':
            d=pd.read_csv(wac_paths[p]);g=d[GEO].copy()
            need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any(),'WAC schema invalid')
            # Geometry-only nominal checkpoint outputs, polarity as separate fit.
            zB=w.predict_nominal(loaded_B,g,p);zO=w.predict_nominal(loaded_offset,g,p)
            need(np.array_equal(zB[:,w.NO_VT],zO[:,w.NO_VT]),'nominal nonthreshold differs')
            lineages[p]={'observed_rows':len(d),'nominal_geometry_only':True,'nonthreshold_exact':True,
                         'nominal_threshold_changed_count':int(np.sum(zB[:,0]!=zO[:,0]))}
            need(lineages[p]['nominal_threshold_changed_count']==old['nominal_checks'][p]['nominal_Vt0_changed_rows'],
                 'nominal changed count mismatch archive')
            X=b.feature_raw(g);depth=d.wac.to_numpy()
            for lab in w.PANELS:
                h=mask(d,lab,p);t=~h;te=d.loc[h];tr=d.loc[t];n=p+'_'+lab
                need(len(te)==160 and len(tr)==640 and set(te.design_id).isdisjoint(tr.design_id),'any held ID leakage')
                need(set(map(tuple,tr[GEO+['wac']].to_numpy())).isdisjoint(map(tuple,te[GEO+['wac']].to_numpy())),
                     'held geometry-depth leakage')
                zt=encode({k:tr[k].to_numpy() for k in KEYS})
                arms={a:w.apply_wac(base[t],base[h],zt,X[t],X[h],depth[t],depth[h])
                      for a,base in [('restricted_B',zB),('restricted_offset',zO)]}
                need(np.array_equal(arms['restricted_B'][:,w.NO_VT],arms['restricted_offset'][:,w.NO_VT]),'restricted nonthreshold differs')
                truth=c.finalize({k:te[k].to_numpy() for k in KEYS},te.W.to_numpy())
                ms={}
                for arm,z in arms.items():
                    cp=decode(z,te.W.to_numpy());obs=c.extract(cp)
                    need(np.all((cp['Vt0']>1e-9)&(cp['Vt0']<2.0)),'nonphysical threshold')
                    need(all(np.isfinite(obs[x]).all() and (obs[x]>0).all() for x in ('Ion','Ioff','Ieff')),'nonphysical endpoints')
                    ms[arm]=metrics(cp,te,truth)
                oldm=old['cells'][n]['metrics']; diffs={a:{k:abs(oldm[a][k]-ms[a][k]) for k in ms[a]} for a in ms}
                maxdiff=max(v for f in diffs.values() for v in f.values())
                exact_count=sum(v==0. for f in diffs.values() for v in f.values())
                need(maxdiff<=1e-13,'old metrics parity failed')
                gate={k:bool(ms['restricted_offset'][k]<=(.95 if k=='ioff_log_mae' else 1.05)*ms['restricted_B'][k]) for k in ms['restricted_B']}
                need(gate==old['cells'][n]['gates_vs_restricted_B'],'old gate classification parity failed')
                results[n]={'train':int(t.sum()),'held':int(h.sum()),'metric_exact_count':int(exact_count),'metric_count':14,
                            'metric_max_abs_delta':float(maxdiff),'nonthreshold_bitwise_equal':True,
                            'old_gate_classification_identical':True,'gates_passed':sum(gate.values()),'gates_total':len(gate)}
        need(sorted(reads)==sorted(p.name for p in wac_paths.values()),'unexpected WAC read count')
        need(init_digest=={str(p.relative_to(P) if P in p.parents else p.relative_to(b.KIT)):sha(p) for p in private_inputs},
             'private input modified during replay')
    finally:
        pd.read_csv=original_read
    out={'scope':'already defined observed WAC held metric replay with loaded Stage1 alternatives; not official depth search or candidate promotion',
         'method':'existing frozen WAC restricted residual, no nominal fit, checkpoint-only nominal inputs',
         'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),
         'B_checkpoint_same_bytes_as_offset_underlying_base':True,'input_unchanged':True,
         'WAC_CSV_reads_only_count':len(reads),'nominal_MC_test_CSV_reads':0,
         'lineage':lineages,'cells':results,
         'aggregate':{'cells':len(results),'metric_exact_count':sum(x['metric_exact_count'] for x in results.values()),
                      'metric_count':sum(x['metric_count'] for x in results.values()),
                      'metric_max_abs_delta':max(x['metric_max_abs_delta'] for x in results.values()),
                      'gate_classifications_identical_count':sum(x['gates_total'] for x in results.values()),
                      'gates_passed':sum(x['gates_passed'] for x in results.values())}}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    (HERE/'PRIVATE_INPUT_SHA.json').write_text(json.dumps(init_digest,indent=2)+'\n')
    print(json.dumps(out['aggregate'],indent=2,allow_nan=False))
if __name__=='__main__':main()
