"""No-fit independent read-only held endpoint alignment and archived leakage parity audit."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
from input_split_audit import HERE,KIT,GEO,fold_by_id
MODEL=('B_RBF','offset_RBF')
SUFFIX=('logIoff','logIon','Ion_A','Id_lowgate_A','Cgg_F','Vtsat_V')
Y={'logIoff':'logId_vd0.65_vg0.00','logIon':'logId_vd0.65_vg0.65','Ion_A':'Id_vg0.65_vd0.650','Id_lowgate_A':'Id_vg0.325_vd0.650','Cgg_F':'Cgg_vd0_vg0.65','Vtsat_V':'Vtsat'}

def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def close(a,b,atol=1.e-10):return bool(abs(a-b)<=atol)
def leak_metrics(y,f):
    out={'p95_Ioff':float(np.quantile(np.abs(y-f),.95)), 'p95_Ioff_optimism':float(np.quantile(np.maximum(y-f,0),.95)), 'thresholds':{}}
    for v in (3e-9,6e-9):
        a=y<=np.log10(v);b=f<=np.log10(v)
        out['thresholds'][str(v)]={'true_safe':int(a.sum()),'predicted_safe':int(b.sum()),'false_safe':int((b&~a).sum()),'false_abstain':int((a&~b).sum())}
    return out

def main(csvpath):
    base=csvpath.parent;man=json.loads((base/'PRIVATE_HANDOFF_MANIFEST.json').read_text());receipt=json.loads((base/'aggregate.json').read_text())
    assert man['fit_archive_parity'] is True and man['row_count']==2400 and man['file_bytes']==csvpath.stat().st_size and sha(csvpath)==man['file_sha256']
    assert sha(base/'replay.py')==receipt['source_sha256'] and sha(base/'LOCK.md')==receipt['lock_sha256']
    P=HERE.parent
    paths=[P/'task1_vt_offset_oof'/x for x in ('vt_offset_oof.py','LOCK.md','aggregate.json')]+[P/'task1_oof'/x for x in ('task1_oof.py','LOCK.md','aggregate.json')]+[P/q for q in ('task1_vt_offset/vt_offset.py','latent_kernel/latent_kernel.py','pilot/root_pilot.py','recovered/cubic_pilot.py','recovered/ioff_inverse_pilot.py','bounded/smooth_interval.py')]+[KIT/'data'/f'device_train_{p}.csv' for p in 'np']
    expected={str(p):sha(p) for p in paths};assert expected==man['source_inputs_sha256'],'manifest source/input mismatch'
    q=pd.read_csv(csvpath,float_precision='round_trip',dtype={'design_id':str})
    assert len(q)==2400 and not q[['type','design_id']].duplicated().any()
    keys=hashlib.sha256('\n'.join(f'{a}:{b}:{c}' for a,b,c in zip(q.type,q.design_id,q.fold)).encode()).hexdigest()
    assert keys==man['key_fold_order_sha256'] and list(q)==man['columns']
    cols=['type','design_id','fold']+[m+'_'+s for m in ('true',)+MODEL for s in SUFFIX]
    assert set(cols)==set(q.columns),'schema mismatch'
    assert np.isfinite(q[cols[3:]].to_numpy(float)).all()
    for m in ('true',)+MODEL:
        assert (q[[m+'_'+s for s in ('Ion_A','Id_lowgate_A','Cgg_F')]]>0).all().all()
    data=[]
    for p in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id','type']+GEO+list(Y.values()),dtype={'design_id':str}); assert len(d)==1200
        f=fold_by_id(d,p);d['fold']=f
        for j in range(5):data.append(d[f==j])
    d=pd.concat(data,ignore_index=True)
    assert q[['type','design_id','fold']].equals(d[['type','design_id','fold']]), 'held mapping mismatch'
    truth={}
    for k,s in Y.items():
        a=d[s].to_numpy();b=q['true_'+k].to_numpy()
        truth[k]={'bitwise_equal_rows':int(np.sum(a==b)), 'max_abs':float(np.max(np.abs(a-b))),'max_relative':float(np.max(np.abs(a-b)/np.maximum(abs(a),1e-300)))}
        assert np.allclose(a,b,atol=0,rtol=1e-14),'observed alignment mismatch'
    old=json.loads((HERE.parent/'task1_vt_offset_oof'/'aggregate.json').read_text())
    qparts={p+'_'+str(j):q[(q.type==p)&(q.fold==j)] for p in 'np'for j in range(5)}
    qparts['pooled']=q
    checks={}
    for m in MODEL:
        checks[m]={}
        for name,r in qparts.items():
            y=r.true_logIoff.to_numpy();f=r[m+'_logIoff'].to_numpy();a=leak_metrics(y,f)
            olda=old['aggregate'][m] if name=='pooled' else old['cells'][name]['metrics'][m]
            dif=max(abs(a[k]-olda[k]) for k in ('p95_Ioff','p95_Ioff_optimism'))
            checks[m][name]={'rows':len(r),'max_abs_archived_leakage_quantile_diff':float(dif),'threshold_counts_exact':bool(a['thresholds']==olda['thresholds'])}
            assert dif<1e-10 and a['thresholds']==olda['thresholds'],'archived leakage parity mismatch'
    eq={}
    for m in MODEL:
        diff=np.abs(np.log10(q[m+'_Ion_A'])-q[m+'_logIon'])
        eq[m]={'log_Raw_same_bias_endpoint_max_abs_decade':float(diff.max()),'rows_gt_previous_1e_8_tolerance':int(np.count_nonzero(diff>1e-8))}
        assert (diff<=1e-8).all()
    return {'scope':'independent endpoint-only parity; no archive row-level comparator existed, full 58-curve fingerprint requires primary pre-export replay, no model fit or score', 'rows':len(q),'held_order_exact':True,'all_finite':True,'primary_receipt_csv_source_input_hashes_match':True,'input_id_geometry_disjointness_separate_input_only':True,'observed_label_alignment':truth,'archived_leakage_parity':checks,'curve_bias_consistency':eq}
if __name__=='__main__':
    o=main(Path(sys.argv[1]));(HERE/'endpoint_audit_public_safe.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n');print('PASS independent endpoint-only alignment and held+pooled archived leakage p95 and threshold parity')
