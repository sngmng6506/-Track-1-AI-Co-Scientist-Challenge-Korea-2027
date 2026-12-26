"""Independent read-only frozen score-facing portfolio selection and confirmation recount."""
from pathlib import Path
import json,hashlib,numpy as np
from intermediate_recount import B,K,S,MODES,RAW,STRICT,check_geometry,tapehash,sha
D=B/'sram_pg_provisional_portfolio_20261226';DEV=B/'sram_pg_intermediate_area_20261226';SEEDS=(2026122631,2026122632,2026122633,2026122634)
def main():
    spec=json.loads((K/'spec.json').read_text());sup=check_geometry(spec)
    old=json.loads((DEV/'PRIVATE_panels.json').read_text());v=np.empty((6,3,4,5,3));ct=np.zeros((6,3,4,5),int)
    for row in old:
        j=MODES.index(row['mode']);k=row['seed_index'];c=row['cell'];assert row['complete'] and len(row['records'])==6
        for a,z in enumerate(row['records']):assert z['valid'];v[a,j,k,c]=z['metrics'];ct[a,j,k,c]+=1
    assert (ct==1).all()
    devraw=(v>=RAW).all(-1)[:,1:].all((1,2));lock=json.loads((D/'PRIVATE_SELECTION_LOCK.json').read_text());assert lock['development_private_sha256']==sha(DEV/'PRIVATE_panels.json') and tuple(lock['fresh_seeds'])==SEEDS
    with np.load(B/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False) as f:X=f['geometry']
    groups={}
    for c,g in enumerate(X):
        for a in range(6):
            if devraw[a,c] and sup[a,c]:groups.setdefault(tuple(g),[]).append({'area_index':a,'cell':c,'saving':S[a],'minimum_primary_margin_mV':float(v[a,1:,:,c,:2].min())})
    selected=sorted((sorted(z,key=lambda q:(-q['saving'],-q['minimum_primary_margin_mV'],q['cell'],q['area_index']))[0] for z in groups.values()),key=lambda q:(q['cell'],q['area_index']))
    assert len(selected)==5 and len(np.unique(X,axis=0))==lock['old_distinct_geometry_controls']==5 and selected==lock['selection']
    area=100*np.array([z['saving'] for z in selected]);hist={str(float(s)):int((area==s).sum()) for s in sorted(set(area))}
    out=json.loads((D/'public_summary.json').read_text());assert tuple(out['seeds'])==SEEDS and out['selected_area_histogram_pct']==hist and out['selected_count']==5 and out['nominal_supported_selected_count']==5 and not out['invalid_calls'] and not out['adoption']
    assert sha(D/'portfolio.py')==out['source_sha256'] and sha(D/'LOCK.md')==out['lock_sha256']
    ll=[z.split(maxsplit=1) for z in (D/'INPUT_LOCK.sha256').read_text().splitlines()];assert all(sha(D/f)==h for h,f in ll)
    priorseeds=json.loads((DEV/'public_summary.json').read_text())['fresh_seeds'];assert not set(SEEDS)&set(priorseeds)
    tape=[tapehash(spec,s) for s in SEEDS];assert len(set(tape))==4
    rows=json.loads((D/'PRIVATE_panels.json').read_text());ct=np.zeros((3,4,5),int);vals=np.empty((3,4,5,3));box=np.empty((3,4,5))
    for row in rows:
        m=MODES.index(row['mode']);si=row['seed_index'];k=row['slot'];assert row['valid'] and row['tape']==tape[si] and 0<=row['box_exit']<=2000 and np.isfinite(row['metrics']).all();ct[m,si,k]+=1;vals[m,si,k]=row['metrics'];box[m,si,k]=row['box_exit']
    assert len(rows)==60 and (ct==1).all() and out['calls']==60 and out['modeled_draws']==120000
    raw=(vals>=RAW).all(-1);strict=(vals>=STRICT).all(-1)
    def per(z):return {'pass_counts':[int(x.sum()) for x in z],'best_observed_passing_area_pct':[float(area[x].max()) if x.any() else 0.0 for x in z], 'all_four_count':int(z.all(0).sum()),'any_four_count':int(z.any(0).sum()),'zero_pass_seeds':int((~z.any(1)).sum())}
    mr={}
    for i,m in enumerate(MODES):
        a=out['mode_results'][m];mres={'raw':per(raw[i]),'strict_circuit':per(strict[i])};assert a['raw']==mres['raw'] and a['strict_circuit']==mres['strict_circuit']
        for q,k in enumerate(('RM6_mV','WM6_mV','median_Iread_uA')):
            for st,fun in [('min',np.min),('mean',np.mean),('median',np.median),('max',np.max)]:assert abs(a['metrics'][k][st]-float(fun(vals[i,:,:,q])))<1e-10
            assert a['raw_component_fail_counts'][k]==int((vals[i,:,:,q]<RAW[q]).sum())
        for st,fun in [('min',np.min),('mean',np.mean),('median',np.median),('max',np.max)]:assert abs(a['box_exit_pct'][st]-float(fun(100*box[i]/2000)))<1e-10
        mr[m]=mres
    joint=raw[1:].all(0);jstrict=strict[1:].all(0);jp=joint.all(0);allraw=raw.all((0,1));allstr=strict.all((0,1));oldgate=(area>=2.5-1e-12)&allstr
    assert per(joint)==out['primary_joint_raw'] and per(jstrict)==out['primary_joint_strict_circuit']
    assert int(jp.sum())==out['primary_raw_all8_count'] and int(allraw.sum())==out['all12_raw_count'] and int(allstr.sum())==out['all12_strict_circuit_count'] and int(oldgate.sum())==out['old_strict_full_guard_count']
    assert (float(area[jp].max()) if jp.any() else 0)==out['primary_raw_all8_highest_area_pct']
    groups={}
    for a in sorted(set(area)):
        k=area==a;g={'selected_count':int(k.sum()),'primary_raw_all8':int((jp&k).sum()),'primary_strict_circuit_all8':int((jstrict.all(0)&k).sum()),'all12_raw':int((allraw&k).sum()),'all12_strict_circuit':int((allstr&k).sum()),'mode_raw_all4':{m:int((raw[i].all(0)&k).sum()) for i,m in enumerate(MODES)},'mode_raw_seed_rows':{m:int(raw[i][:,k].sum()) for i,m in enumerate(MODES)}};assert g==out['by_selected_area'][str(float(a))];groups[str(float(a))]=g
    gate='MODEL_ONLY_PRIMARY_PORTFOLIO_CONFIRMATION' if jp.any() else 'HOLD';assert gate==out['gate']
    return dict(scope='Read-only independent prior-record selection, distinct geometry, fresh kit RNG digest, 60 panel count and aggregate verification; no new model or helper execution',input_locks_match=len(ll),selection_exact_from_development=True,unique_old_geometry_count=5,selected_area_histogram_pct=hist,all_60_records_exactly_once=True,all_rng_hashes_independently_match=True,modeled_draws=120000,mode_results=mr,primary_joint_raw=per(joint),primary_joint_strict_circuit=per(jstrict),all12_raw=int(allraw.sum()),all12_strict=int(allstr.sum()),old_strict_full_guard=int(oldgate.sum()),by_selected_area=groups,gate=gate,adoption=False)
if __name__=='__main__':print(json.dumps(main(),indent=2,allow_nan=False))
