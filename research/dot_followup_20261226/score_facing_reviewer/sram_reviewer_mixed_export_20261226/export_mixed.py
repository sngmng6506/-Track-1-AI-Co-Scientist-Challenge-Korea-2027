"""Static owner-only Task5 review CSV from frozen mixed policy; no eval or fit."""
import argparse,csv,json,hashlib,sys,math,os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'sram_reserve_export_20261226'))
import export_locked_reserve as ex
NAME='PRIVATE_REVIEWER_MIXED_task5_sram_NOT_SUBMISSION.csv'
RECEIPT='PRIVATE_REVIEWER_MIXED_BINDING_NOT_SUBMISSION.json'
SAFE='aggregate_public_safe.json'
MODES=('full_geometry_residual','upper_marginal_nested_bc_p95_scenario')
RAW=np.array([0.,0.,30.]);STRICT=np.array([8.,8.,31.])
def require(x,m):ex.require(bool(x),m)
def sha(p):return ex.sha(Path(p))
def read(p):return ex.load(Path(p))
def run(kit,root,out,replay):
    kit=kit.resolve();root=root.resolve();out=out.resolve();require(out.is_relative_to(root),'private destination')
    template=kit/'submission_templates/task5_sram.csv'
    with template.open(newline='')as f:tr=list(csv.reader(f,strict=True))
    require(len(tr)==1 and tuple(tr[0])==ex.HEADER,'kit template mismatch')
    spec=read(kit/'data/spec.json')
    require(spec['specs']['sram']['read_current_min_A']==30e-6 and spec['specs']['sram']['margins']=='mean - 6 sigma >= 0 for read and write','kit raw contract')
    require('후보 5개 중 최고점' in (kit/'README.md').read_text(),'official best-five contract')
    sys.path.insert(0,str(kit))
    from mbcfet_kit.compact import DEV_KEYS,BOUNDS,CPP,S_SP,sram_area,process_ok
    require(tuple(DEV_KEYS)==ex.DEV_KEYS,'kit knob order')
    n=root/'sram_nonlinear_mc';d=root/'sram_pg_intermediate_area_20261226';q=root/'sram_pg_provisional_portfolio_20261226';r=root/'sram_pg_reserve_policy_20261226';m=root/'sram_reviewer_mixed_portfolio_20261226'
    count,bound=ex.check_locks([n,d,q,r],root)
    mixedlock=read(m/'PRIVATE_POLICY_LOCK.json')
    for p,expected in mixedlock['private_bindings'].items():
        f=Path(p).resolve();require(f.is_relative_to(root) or f.is_relative_to(kit),'binding outside authorized root')
        require(sha(f)==expected,'fresh source/input binding mismatch')
    # Static lineage against the same Task1–3 nominal carrier manifest.
    manifestpath=root/'staged_identity_guard_20261226/offset_RBF_MANIFEST_PRIVATE.json';manifest=read(manifestpath)
    carrier=manifest['carrier'];require(carrier['family']=='offset_RBF','nominal family')
    for role,v in carrier['checkpoints'].items():
        p=(root.parent/v['path']).resolve();require(p.is_relative_to(root),'checkpoint root')
        require(v['sha256']==sha(p)==mixedlock['private_bindings'][str(p)],'checkpoint binding')
        require(v['bytes']==p.stat().st_size,'checkpoint byte count')
        with np.load(p,allow_pickle=False)as f:require(str(f['array_sha256'].item())==v['array_sha256'],'array metadata')
        for stage in manifest['stages'][:3]:
            require(stage['carrier_family']=='offset_RBF' and all(stage['carrier_checkpoints'][role][k]==v[k] for k in ('sha256','array_sha256')),'stage checkpoint mismatch')
    require('MODEL,meta,CHK=oc.load(B/' in (d/'pg_intermediate.py').read_text(),'archived checkpoint loader')
    require('m=copy.copy(dev.MODEL);m.avt_mode=mode;m.avt=dev.A[mode].copy()' in (r/'reserve_policy.py').read_text(),'archived AVT attachment')
    require('pool.map(rp.run,jobs' in (m/'audit.py').read_text(),'archived exact helper path')
    pnpz=root/'sram_supported_pool/private_full_residual_fd_passes.npz'
    with np.load(pnpz,allow_pickle=False)as z:
        g=z['geometry'].copy();base=z['widths'].copy()
        require(tuple(z['geometry_keys'])==ex.DEV_KEYS and tuple(z['roles'])==ex.ROLES and tuple(z['polarity'])==ex.POLARITIES,'role contract')
        require(np.allclose(z['area_savings'],ex.SAVINGS[0],atol=1e-12,rtol=0),'old anchor')
    require(g.shape==(5,7) and base.shape==(5,5) and np.isfinite(g).all() and np.isfinite(base).all(),'original shape')
    require(np.array_equal(base[:,0],base[:,1]) and np.array_equal(base[:,1],base[:,3]) and np.array_equal(base[:,2],base[:,4]),'role invariants')
    bounds=np.array([BOUNDS[k]for k in ex.DEV_KEYS]);require(np.all((g>=bounds[:,0])&(g<=bounds[:,1])),'geometry bounds')
    require(process_ok(dict(zip(ex.DEV_KEYS,g.T))).all() and np.all(CPP-g[:,0]-2*g[:,3]-2>=spec['process_rules']['min_contact_length_nm']),'contact legality')
    ref=spec['reference_sram'];area_ref=sram_area(ref['W_PU'],ref['W_PD'],ref['W_PG'])
    width=np.repeat(base[None,:,:],len(ex.SAVINGS),axis=0)
    for a,s in enumerate(ex.SAVINGS[1:],1):
        width[a,:,0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*S_SP)*(1-s)-width[a,:,2]-1.5*S_SP
    lo,hi=BOUNDS['W'];require(np.all((width>=lo)&(width<=hi)) and np.array_equal(width[:,:,1:],np.repeat(base[None,:,1:],6,axis=0)),'width legality')
    area=sram_area(width[:,:,2],width[:,:,1],width[:,:,0])
    independent=2*CPP*(2*np.maximum(width[:,:,1],width[:,:,0])+2*width[:,:,2]+3*S_SP)*1e-6
    require(np.array_equal(area,independent) and np.allclose(1-area/area_ref,np.asarray(ex.SAVINGS)[:,None],atol=1e-12,rtol=0),'area formula')
    support=ex.independent_support(kit,g,width);dev=ex.parse_development(d/'PRIVATE_panels.json')
    max_rows,reserve,raw=ex.replay_selection(dev,support,g)
    pre=read(q/'PRIVATE_SELECTION_LOCK.json');oldlock=read(r/'PRIVATE_POLICY_LOCK.json')
    require(pre['selection']==max_rows and oldlock['policies']=={'max_area':max_rows,'reserve':reserve},'old selection identity')
    # Reconstruct expected 7-row union and mixed solely from development margins.
    def key(z):return np.r_[g[z['cell']],width[z['area_index'],z['cell']]].astype('<f8').tobytes()
    oldrows=[];seen=set()
    for z in max_rows+reserve:
        b=key(z)
        if b not in seen:oldrows.append(z);seen.add(b)
    require(len(oldrows)==7 and oldrows==oldlock['union'],'old numeric union')
    rank=lambda z:(-z['minimum_primary_margin_mV'],z['cell'],z['area_index'])
    mixed=[z for z in reserve if z['saving']!=.0175]+[sorted([z for z in reserve if z['saving']==.0175],key=rank)[0]]+[sorted([z for z in oldrows if z['saving']==.02],key=rank)[0]]
    require(mixedlock['policies']=={'reserve':reserve,'mixed':mixed},'mixed dev-selection mismatch')
    require(len({key(z)for z in mixed})==5 and len({tuple(g[z['cell']]) for z in mixed})==4,'unique rows/geometry count')
    both=[];keys={};mem={}
    for name,rows in mixedlock['policies'].items():
        mem[name]=[]
        for z in rows:
            b=key(z)
            if b not in keys:keys[b]=len(both);both.append(z)
            mem[name].append(keys[b])
    require(both==mixedlock['rows'] and mem==mixedlock['memberships'] and len(both)==6,'locked union membership')
    records=read(m/'PRIVATE_fresh_panels.json');S=mixedlock['seeds']
    require(S==[2026122671,2026122672,2026122673,2026122674],'fresh seed contract')
    vals=np.empty((2,4,6,3));lookup={};tapes={}
    for r0 in records:
        k=(MODES.index(r0['mode']),r0['seed_index'],r0['union_slot'])
        require(k not in lookup and r0['valid'] and 0<=k[1]<4 and 0<=k[2]<6 and 0<=r0['box_exit']<=2000,'panel contract')
        lookup[k]=r0;vals[k]=r0['metrics'];v=tapes.setdefault(k[1],r0['tape']);require(v==r0['tape'],'paired tape mismatch')
    require(len(lookup)==48 and len(set(tapes.values()))==4 and np.isfinite(vals).all(),'panel complete')
    pub=read(m/'public_summary.json');require(pub['gate']=='MODEL_ONLY_MIXED_DISTINCTION_STOP' and pub['calls']==48 and pub['invalid_calls']==0 and pub['adopted'] is False,'fresh summary contract')
    cols=mem['mixed'];rval=vals[:,:,cols]
    good=(rval>=RAW).all(-1);strict=(rval>=STRICT).all(-1)
    require(good.all() and pub['policies']['mixed']['primary_joint_raw']['passing_counts']==good.all(0).sum(1).tolist() and pub['policies']['mixed']['primary_raw_all8']==int(good.all((0,1)).sum()),'fresh summary recount')
    rows=[];meta=[]
    # Fixed first FULL-residual seed index 0, not selected, exactly as previous reserve export convention.
    for ix,(z,u) in enumerate(zip(mixed,cols),1):
        a,c=z['area_index'],z['cell'];w=width[a,c];v=vals[0,0,u]
        require(support[a,c] and raw[a,c],'nominal support and dev raw')
        rows.append([ix,*g[c],w[2],w[1],w[0],area[a,c],v[0],v[1]])
        all_panels=[]
        for i,mode in enumerate(MODES):
            for j,seed in enumerate(S):
                o=lookup[i,j,u]
                all_panels.append(dict(model=mode,seed=seed,RM6_mV=o['metrics'][0],WM6_mV=o['metrics'][1],median_Iread_uA=o['metrics'][2],
                    raw_pass=bool(np.all(vals[i,j,u]>=RAW)),strict_circuit_only_pass=bool(np.all(vals[i,j,u]>=STRICT))))
        meta.append(dict(rank=ix,exact_locked_union_slot=u,locked_area_index=a,locked_cell_index=c,area_saving_pct=float(100*(1-area[a,c]/area_ref)),
            prediction_seed=S[0],prediction_median_Iread_uA=float(v[2]),all_primary_raw_pass=bool(good[:,:,ix-1].all()),
            all_primary_strict_circuit_only_pass=bool(strict[:,:,ix-1].all()),old_strict_full_guard_pass=False,existing_primary_mode_seed_records=all_panels))
    expected=np.asarray(rows,dtype='<f8');body=ex.row_bytes(expected)
    ex.check_csv(body,expected)
    require(len({tuple(x[1:11]) for x in rows})==5,'duplicate exact design row')
    # Negative tests preserve original file.
    bad=expected.copy();bad[[0,1]]=bad[[1,0]]
    checks=0
    for b in (bad,):
        try:ex.check_csv(ex.row_bytes(b),expected)
        except ValueError:checks+=1
    bad=expected.copy();bad[0,-1]=np.nextafter(bad[0,-1],math.inf)
    try:ex.check_csv(ex.row_bytes(bad),expected)
    except ValueError:checks+=1
    require(checks==2,'tamper rejection')
    receipt=dict(status='OWNER_ONLY_MODEL_RELATIVE_REVIEW_NOT_SUBMISSION',csv_sha256=hashlib.sha256(body.encode()).hexdigest(),
        prediction_convention='Full geometry residual, fixed first fresh seed index 0, coherent 2000 draws per row; no best-seed averaging/new evaluation. Rank preserves locked selection order.',
        template_Iread_column_present=False,read_current_note='Iread is not a template field; owner receipt records first panel current and all 8 primary mode/seed values. Fresh naive mode not evaluated; old archive naive all fail.',
        nominal_carrier='offset_RBF, static two-checkpoint/3 prior stage identity verified',source_bindings_immutable=True,
        private_source_digests={**bound,**{str(p.relative_to(root)):sha(p) for p in (m/'PRIVATE_POLICY_LOCK.json',m/'PRIVATE_fresh_panels.json',m/'public_summary.json',m/'audit.py',m/'LOCK.md',manifestpath,pnpz)}},
        kit_template_sha256=sha(template),export_source_sha256=sha(Path(__file__).resolve()),rows=meta,official_score_verified=False,submission_ready=False,adopted=False)
    safe=dict(scope='Static owner-review export of exact frozen mixed 5 rows; no fit, model, MC or candidate change.',
        upstream_lock_entries_verified=count,fresh_locked_input_bindings_verified=len(mixedlock['private_bindings']),replayed_dev_policy_exact=True,
        fresh_existing_records_recounted=48,selected_existing_panel_records=40,template_shape=[5,14],template_fields_exact=True,unique_actual_rows=5,
        distinct_seven_knob_geometries=4,nominal_bounds_contact_support_pass_rows=5,exact_roundtrip_rows=5,area_formula_verified_rows=5,
        area_histogram_pct={'1.25':1,'1.5':2,'1.75':1,'2.0':1},prediction_panel_raw_pass_rows=int(good[0,0].sum()),
        full_primary_raw_all8_rows=int(good.all((0,1)).sum()),strict_full_guard_pass_rows=0,first_seed_prediction_convention='full residual fresh seed0',
        Iread_missing_from_template=True,private_receipt_includes_current_and_all_primary_records=True,checkpoint_stage_identity_static=3,
        tamper_rejections=checks,new_model_or_mc_calls=0,official_score_verified=False,submission_ready=False,adopted=False)
    if replay:
        require((out/NAME).read_bytes()==body.encode() and read(out/RECEIPT)==receipt and read(out/SAFE)==safe,'read-only replay mismatch')
        ex.check_csv((out/NAME).read_text(),expected)
    else:
        require(not any((out/k).exists() for k in (NAME,RECEIPT,SAFE)),'refuse overwrite')
        out.mkdir(mode=0o700,parents=True,exist_ok=True);out.chmod(0o700)
        for name,data in ((NAME,body),(RECEIPT,json.dumps(receipt,indent=2,allow_nan=False)+'\n'),(SAFE,json.dumps(safe,indent=2,allow_nan=False)+'\n')):
            p=out/name
            with p.open('x')as f:f.write(data)
            p.chmod(0o600)
        ex.check_csv((out/NAME).read_text(),expected)
    print(json.dumps(safe,indent=2,allow_nan=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--kit',type=Path,required=True);a.add_argument('--private-root',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--check',action='store_true');o=a.parse_args()
    run(o.kit,o.private_root,o.output,o.check)
