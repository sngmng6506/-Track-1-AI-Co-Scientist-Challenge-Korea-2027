"""Static exact-byte integration of verified owner-only provisional Task1–6.
No model, evaluation, new inputs, submission, or substitute data.
"""
import os,sys,hashlib,json,zipfile,csv,io,math
from collections import Counter
from pathlib import Path
P=Path('track1_private').resolve();HERE=Path(__file__).resolve().parent
A=P/'offset_checkpoint_task123_handoff_20261226'
B=P/'logic_reviewer_mixed_portfolio_20261226'
C=P/'sram_reviewer_mixed_export_20261226'/'OWNER_ONLY_NOT_SUBMISSION'
D=P/'task6_primary_provisional_20261226'
names=['task1_curves.csv','task2_knob.csv','task3_sigma.csv','task4_stdcell.csv','task5_sram.csv','task6_wac.csv']
expect=[600,7,40,5,5,15]
oldnames=['TASK1_OFFSET_RBF_PRIVATE_NOT_SUBMISSION.csv','TASK2_OFFSET_RBF_NOMINAL_HOLD_PRIVATE_NOT_SUBMISSION.csv','TASK3_OFFSET_RBF_PRIVATE_NOT_SUBMISSION.csv']
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else Path(x).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def readcsv(b):
    r=csv.reader(io.StringIO(b.decode('utf-8-sig'),newline=''));h=next(r);rows=list(r)
    need(len(h)==len(set(h)) and all(len(x)==len(h) for x in rows),'invalid rectangular CSV')
    return h,[dict(zip(h,x)) for x in rows]
def manifest_parse(raw):
    out={}
    for ln in raw.decode('utf-8').splitlines():
        hs,name=ln.split('  ',1);need(len(hs)==64 and name not in out,'invalid manifest')
        out[name]=hs
    return out
def main():
    ks=list(Path('track1_in/extracted').glob('*/submission_templates'));need(len(ks)==1,'official template directory missing/ambiguous')
    kit=ks[0].resolve().parent;template_dir=ks[0].resolve()
    sys.path.insert(0,str(kit));from mbcfet_kit.compact import BOUNDS,DEV_KEYS,process_ok
    from mbcfet_kit import SPEC
    # Existing verified archive and file-level lineage.
    zip123=A/'ASK2027_OFFSET_RBF_TASK123_CHECKPOINT_ONLY_PRIVATE_NOT_SUBMISSION.zip'
    ar=load(A/'ZIP_VERIFICATION_RECEIPT.json')
    need(sha(zip123)==ar['archive_sha256'] and zip123.stat().st_size==ar['archive_bytes'],'prior archive digest/size changed')
    bfiles={};prov={};binds={}
    with zipfile.ZipFile(zip123) as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==ar['member_count'],'prior archive CRC/count')
        mani=manifest_parse(z.read('MANIFEST.sha256'));need(len(mani)==ar['manifest_listed_members'] and set(mani)==set(z.namelist())-{'MANIFEST.sha256'},'prior archive manifest coverage')
        need(all(sha(z.read(n))==hs for n,hs in mani.items()),'prior archive digest')
        lineage=load(A/'bundle'/'PRIVATE_LINEAGE_MANIFEST.json')
        need(z.read('PRIVATE_LINEAGE_MANIFEST.json')==(A/'bundle'/'PRIVATE_LINEAGE_MANIFEST.json').read_bytes(),'lineage mismatch')
        need(lineage['carrier']=='offset_RBF' and lineage['task2_exact_same_checkpoint_loaded'] and lineage['task3_exact_same_checkpoint_loaded'] and lineage['task3_no_nominal_refit'],'Task123 model lineage')
        need(not lineage['adopted'] and not lineage['submission_ready'] and not lineage['official_score_verified'],'prior status')
        for i,old in enumerate(oldnames):
            src=A/'bundle'/old;raw=src.read_bytes();need(raw==z.read(old) and sha(raw)==mani[old],'Task123 archived bytes')
            rec=[t for t in lineage['tasks'] if t['output']==old];need(len(rec)==1,'Task123 lineage entry')
            q=rec[0];need(sha(raw)==q['output_sha256'] and len(raw)==q['bytes'] and sha(template_dir/names[i])==q['template_sha256'],'Task123 lineage digest')
            bfiles[names[i]]=raw
            prov[names[i]]={'origin_archive':str(zip123.relative_to(P)),'origin_member':old,'origin_archive_sha256':sha(zip123),
                'origin_member_sha256':sha(raw),'lineage_manifest_sha256':sha(A/'bundle'/'PRIVATE_LINEAGE_MANIFEST.json'),'nominal_carrier':q['nominal_carrier']}
    # Latest Task4 portfolio exact already-issued source, statically check unchanged receipt and reproduce formatting in memory.
    task4=B/'receipt'/'PRIVATE_TASK4_REVIEW_MIXED_OFFSET_ONLY_NOT_SUBMISSION.csv';r4p=B/'receipt'/'PRIVATE_RECEIPTS.json'
    r4=load(r4p);need(len(r4['source_paths'])==len(r4['source_sha256'])==7,'Task4 source binding count')
    need(all(sha(Path(p))==h for p,h in zip(r4['source_paths'],r4['source_sha256'])),'Task4 receipt source mutation')
    keys=['Lg','Tsh','Tis','Tsp','ksp','logN','Wn','Wp'];rows=[]
    h4,_=readcsv((template_dir/names[3]).read_bytes())
    need(h4==['rank']+list(DEV_KEYS)+['Wn','Wp','pred_tpd_p99_ps','pred_leak_p99_nA'],'Task4 template changed')
    for i in range(5):
        d=dict(zip(keys,map(float,r4['x'][i])));d['Vth0']=float(r4['Vth0'][i]);r=r4['records'][i][1]
        need(len(r)==4 and all(math.isfinite(q['delay']) and math.isfinite(q['leak']) for q in r),'Task4 receipt panel')
        rows.append(dict(**d,pred_tpd_p99_ps=max(q['delay'] for q in r),pred_leak_p99_nA=max(q['leak'] for q in r)))
    rows.sort(key=lambda x:x['pred_tpd_p99_ps']);rows=[dict(rank=i+1,**r) for i,r in enumerate(rows)]
    out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=h4);w.writeheader();w.writerows(rows)
    raw4=task4.read_bytes();need(raw4==out.getvalue().encode('utf-8'),'Task4 receipt exact-byte reconstruction mismatch')
    bfiles[names[3]]=raw4;prov[names[3]]={'origin_file':str(task4.relative_to(P)),'origin_member_sha256':sha(raw4),
      'private_receipt_sha256':sha(r4p),'receipt_source_bindings_verified':7,'static_exact_receipt_bytes_verified':True,'nominal_carrier':'offset_RBF prediction fields; paired B_RBF/offset_RBF prior model comparison'}
    # Latest Task5 owner-only already-verified exact export.
    task5=C/'PRIVATE_REVIEWER_MIXED_task5_sram_NOT_SUBMISSION.csv';r5p=C/'PRIVATE_REVIEWER_MIXED_BINDING_NOT_SUBMISSION.json';r5=load(r5p)
    raw5=task5.read_bytes();need(sha(raw5)==r5['csv_sha256'] and sha(template_dir/names[4])==r5['kit_template_sha256'],'Task5 binding mismatch')
    need(not r5['submission_ready'] and not r5['adopted'] and not r5['official_score_verified'] and len(r5['rows'])==5,'Task5 status')
    need(all(sha(P/path)==h for path,h in r5['private_source_digests'].items()),'Task5 upstream mutation')
    bfiles[names[4]]=raw5;prov[names[4]]={'origin_file':str(task5.relative_to(P)),'origin_member_sha256':sha(raw5),
      'private_binding_sha256':sha(r5p),'receipt_source_bindings_verified':len(r5['private_source_digests']),'nominal_carrier':r5['nominal_carrier']}
    # Task6 reconstructed full/full archived recipe only, prior private binding.
    task6=D/'TASK6_FULLFULL_FIXED_RECIPE_PRIVATE_NOT_SUBMISSION.csv';r6p=D/'PRIVATE_BINDING_NOT_SUBMISSION.json';r6=load(r6p)
    raw6=task6.read_bytes();need(sha(raw6)==r6['private_csv_sha256'],'Task6 binding mismatch')
    need(all(sha(Path(path))==h for path,h in r6['private_input_bindings'].items()),'Task6 upstream mutation')
    a6=load(D/'aggregate.json');need(not a6['original_R4_reproduced'] and not a6['submitted'] and not a6['adopted'] and a6['private_output_rows']==15 and a6['primary_provisional_only'],'Task6 status')
    bfiles[names[5]]=raw6;prov[names[5]]={'origin_file':str(task6.relative_to(P)),'origin_member_sha256':sha(raw6),
      'private_binding_sha256':sha(r6p),'receipt_source_bindings_verified':len(r6['private_input_bindings']),'nominal_carrier':'frozen offset_RBF plus archived seven-CP restricted WAC depth residual; full/full point rule, not R4'}
    need(set(bfiles)==set(names),'missing/extra task files')
    # Static exact template checks, nonblank IDs/labels, finite numeric fields.
    statuses=[
      'PROVISIONAL offset_RBF Task1 candidate; no original R11 reproduction or official score',
      'HOLD Task2 internal nominal range 6/7 (Tsh); exact prior same-checkpoint file retained',
      'PROVISIONAL offset_RBF Task3 separate training-only variance calibration; no original R19 reproduction',
      'HOLD strict admission; latest model-only reviewer mixed five-candidate portfolio, exact owner review CSV',
      'HOLD strict admission; latest model-only reviewer mixed five-candidate portfolio, exact owner review CSV',
      'HOLD; archived full/full modeled depth rule, not original R4, no true optimum/FO3 verification']
    receipts={}
    for i,name in enumerate(names):
        h,rr=readcsv((template_dir/name).read_bytes());need(len(rr)==0,'template rows must be blank')
        g,rs=readcsv(bfiles[name]);need(g==h and len(rs)==expect[i],f'{name} schema/count')
        labels={'design_id','type','knob','case'}&set(g)
        nnum=0
        for r in rs:
            need(all(r[k].strip() for k in labels),f'{name} empty label')
            for k in set(g)-labels:
                need(math.isfinite(float(r[k])),f'{name} numeric finite');nnum+=1
        rec={'rows':len(rs),'columns':len(g),'exact_header':True,'finite_numeric_values':nnum,'nonblank_text_fields':len(rs)*len(labels)}
        if i in (0,2):
            ct=Counter(r['type'] for r in rs);n=expect[i]//2
            need(ct=={'n':n,'p':n} and len(set((r['design_id'],r['type']) for r in rs))==expect[i],f'{name} polarity/id count')
            rec.update(type_counts=dict(ct),unique_design_type_pairs=expect[i])
            if i==2:need(all(float(r['sigma_Vtsat'])>=0 and float(r['sigma_log10_Ion'])>=0 for r in rs),'Task3 nonnegative sigma')
        elif i==1:
            need([int(r['rank']) for r in rs]==list(range(1,8)) and set(r['knob'] for r in rs)=={step['label'] for step in SPEC['knob_steps']},'Task2 rank/knob count')
            rec.update(unique_knobs=7,rank_order_exact=True)
        elif i in (3,4):
            need([int(r['rank']) for r in rs]==list(range(1,6)),f'{name} rank order')
            design=list(DEV_KEYS)+(['Wn','Wp'] if i==3 else ['W_PU','W_PD','W_PG'])
            need(len(set(tuple(float(r[k]) for k in design) for r in rs))==5,f'{name} distinct designs')
            for r in rs:
                geom={k:float(r[k]) for k in design};need(all(BOUNDS['W' if k.startswith('W') else k][0]<=v<=BOUNDS['W' if k.startswith('W') else k][1] for k,v in geom.items()) and process_ok(geom),f'{name} geometry legality')
            rec.update(rank_order_exact=True,unique_full_designs=5,nominal_bounds_contact_pass=5)
        else:
            order=[(q['case'],float(W)) for q in SPEC['wac_cases'] for W in SPEC['wac_widths_nm']]
            need([(r['case'],float(r['W'])) for r in rs]==order and len(set(order))==15,'Task6 official context order')
            need(all(0<=float(r['best_depth'])<=1 and abs(20*float(r['best_depth'])-round(20*float(r['best_depth'])))<=1e-9 and float(r['delay_change_pct'])<=1e-12 for r in rs),'Task6 depth/model delay range')
            rec.update(official_context_order_exact=True,unique_case_width=15,legal_grid_depths=15)
        receipts[name]=rec
        prov[name].update(status=statuses[i],rows=expect[i],columns=len(h),template_sha256=sha(template_dir/name),archive_name=name,bytes=len(bfiles[name]))
    # Owner-only archive uses canonical names only within a conspicuously NOT_SUBMISSION package.
    readme="""# ASK 2027 Track 1 통합 비공개 검토본 — PRIVATE NOT SUBMISSION
검증된 기존 잠정 CSV 여섯 개를 **바이트 변경 없이** 하나로 묶었습니다. 새 학습, 평가, 후보 선택, 공식 점수 확인 또는 채택은 없습니다. 내부 CSV 파일명은 검토 편의를 위해 공식 스타터 템플릿의 이름을 사용하지만 ZIP 자체는 공식 제출물이 아닙니다. 최종 대회 제출 방식/채점 세부사항은 별도 확인해야 합니다. 예선 HWPX 및 최종 해석 보고서는 별도 문서이므로 포함하지 않았습니다.

- Task1: 동일 offset_RBF 동결 체크포인트 출력, 원본 R11 재현 아님.
- Task2: 동일 기존 체크포인트 파일 그대로. 내부 nominal 범위 [.25,.50] V 기준 Tsh 6/7 HOLD, 기존 동일누설 근 탐색은 [.2,.7] V. 내부 진단은 공식 실격 판정이 아니며 경계 클램핑/수정 없음.
- Task3: offset_RBF + 기존 별도 산포 보정, 원본 R19 재현 아님.
- Task4/5: 최신 reviewer mixed 5후보 대안, 실제 채택은 HOLD. 이전 공통 모델 테이프의 Task4 best-of-five 개선율(18.7804% vs 16.6501%), Task5 best 면적 절감(2.00% vs 1.75%)은 공식 점수나 물리 안전 보장이 아닙니다.
- Task6: 기존 full/full 모델 격자 선택 15행 재현, 원본 R4 재현 아님. 기존 0.036777%는 관련 모델 시나리오의 최악 평균 격자 regret 예측값이지 실제 FO3/공식 채점이 아닙니다. 실패한 공통 RMS 결정 대안을 사용하지 않았습니다.

개인 검토용으로만 이용하고 공개 저장소에 올리거나 이 상태로 제출하지 마세요. 원본 R11/R19/R4, 공식 hidden 평가, 최종 제출 형식 및 사람의 검토가 미확인입니다. PRIVATE_MANIFEST.json은 파일별 출처와 상태를, MANIFEST.sha256은 바이트 무결성을 기록합니다. 해시 검사는 외부 물리 검증 또는 실행 인증이 아닙니다.
"""
    man={'scope':'OWNER_ONLY_PRIVATE_NOT_SUBMISSION; existing byte-preserved exact six outputs only',
      'submission_ready':False,'adopted':False,'submitted':False,'official_score_verified':False,'no_new_model_or_mc_calls':True,
      'original_R11_R19_R4_reproduced':False,'task2_hold':True,'final_competition_format_pending':True,
      'preliminary_HWPX_included':False,'final_interpretation_report_included':False,'files':prov,'static_checks':receipts}
    payload={**bfiles,'README_KO.md':readme.encode('utf-8'),'PRIVATE_MANIFEST.json':(json.dumps(man,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')}
    payload['MANIFEST.sha256']=''.join(f'{sha(raw)}  {name}\n' for name,raw in sorted(payload.items())).encode('utf-8')
    dst=HERE/'ASK2027_TASK1_6_INTEGRATED_OWNER_ONLY_PRIVATE_NOT_SUBMISSION.zip'
    tmp=dst.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,raw in payload.items():
            zi=zipfile.ZipInfo(name);zi.compress_type=zipfile.ZIP_DEFLATED;zi.external_attr=(0o100600<<16);z.writestr(zi,raw)
    os.chmod(tmp,0o600)
    with zipfile.ZipFile(tmp) as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist()))==len(payload),'integrated CRC/count')
        need(set(z.namelist())==set(payload) and all(z.read(k)==v for k,v in payload.items()),'integrated byte preservation')
        mm=manifest_parse(z.read('MANIFEST.sha256'));need(set(mm)==set(z.namelist())-{'MANIFEST.sha256'} and all(sha(z.read(k))==v for k,v in mm.items()),'integrated manifest')
        need(not any(k.endswith(('.hwp','.hwpx','.pdf','.npz')) for k in z.namelist()),'unwanted file included')
    os.replace(tmp,dst)
    need(dst.stat().st_mode&0o777==0o600,'private archive permissions')
    safe={'scope':'Six existing owner-only review files statically integrated, not submission; no raw rows/digests or identities in this aggregate',
      'archive_members':len(payload),'task_csv_count':6,'task_rows':dict(zip(names,expect)),'static_checks':receipts,
      'task123_previous_zip_crc_manifest_and_exact_bytes':True,'task4_static_receipt_byte_reconstruction':True,
      'task5_task6_existing_binding_verified':True,'all_six_exact_source_bytes':True,'all_templates_exact':True,
      'zip_crc_all_pass':True,'private_manifest_verified':True,'mode_0600':True,'contains_HWPX_or_final_report':False,
      'no_new_model_or_mc_calls':True,'task2_hold':True,'original_R11_R19_R4_reproduced':False,'official_score_verified':False,
      'submission_ready':False,'adopted':False,'submitted':False,'final_format_pending':True}
    (HERE/'aggregate_safe.json').write_text(json.dumps(safe,indent=2,allow_nan=False)+'\n')
    print(json.dumps(safe,indent=2,allow_nan=False))
if __name__=='__main__':main()
