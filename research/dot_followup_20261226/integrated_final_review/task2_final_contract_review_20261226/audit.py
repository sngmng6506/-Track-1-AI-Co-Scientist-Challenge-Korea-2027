import pathlib,json,csv,math,hashlib,glob
p=pathlib.Path('track1_private/checkpoint_only_task2_delivery_20261226');ind=pathlib.Path('track1_private/task2_checkpoint_independent_audit_20261226');old=pathlib.Path('track1_private/frozen_task2_delivery_20261226')
sp=json.load(open(glob.glob('track1_in/extracted/*스타터키트/data/spec.json')[0]));tmpl=next(pathlib.Path('track1_in/extracted').glob('*스타터키트/submission_templates/task2_knob.csv'));columns=next(csv.reader(open(tmpl)));labels={s['label'] for s in sp['knob_steps']};rows={};outputs={}
for line in (p/'MANIFEST.sha256').read_text().splitlines():
    checksum,filename=line.split(maxsplit=1);assert hashlib.sha256((p/filename.strip()).read_bytes()).hexdigest()==checksum
for arm in ['B','B_RBF','offset_RBF']:
    f=p/f'TASK2_{arm}_PRIVATE_CHECKPOINT_ONLY_DIAGNOSTIC_NOT_SUBMISSION.csv';check=json.loads((p/f'TASK2_{arm}_PRIVATE_CHECKPOINT_ONLY_CHECKS.json').read_text());obj=list(csv.DictReader(open(f)));iobj=list(csv.DictReader(open(ind/f'PRIVATE_{arm}_TASK2_CHECKPOINT_NOT_SUBMISSION.csv')));oobj=list(csv.DictReader(open(old/f'TASK2_{arm}_PRIVATE_DIAGNOSTIC_NOT_SUBMISSION.csv')));roots=check['rows'];iroots=json.loads((ind/f'PRIVATE_{arm}_ROOTS.json').read_text())
    assert len(obj)==7 and list(obj[0])==columns and set(r['knob'] for r in obj)==labels
    assert [int(r['rank']) for r in obj]==list(range(1,8)) and [float(r['tpd_iso_pct']) for r in obj]==sorted(float(r['tpd_iso_pct'])for r in obj)
    assert all(math.isfinite(float(r[k])) for r in obj for k in columns if k not in ('rank','knob'))
    assert hashlib.sha256(f.read_bytes()).hexdigest()==check['csv_sha256']
    rd={r['label']:r for r in roots};assert set(rd)==labels and all(rd[r['knob']]['rank']==int(r['rank']) and math.isclose(rd[r['knob']]['tpd_iso_pct'],float(r['tpd_iso_pct']),rel_tol=0,abs_tol=1e-12) for r in obj)
    low,high=sp['bounds']['Vth0'];nominal={r['label']:bool(low<=r['root']<=high) for r in roots};assert all(nominal[r['label']]==r['in_nominal'] for r in roots);assert all(r['process_ok'] and r['grid_crossings']==1 for r in roots)
    idf={r['knob']:r for r in iobj};odf={r['knob']:r for r in oobj};assert [r['knob']for r in obj]==[r['knob']for r in iobj]==[r['knob']for r in oobj]
    diff=lambda a,b:max(abs(float(r[k])-float(b[r['knob']][k])) for r in a for k in columns if k not in ('rank','knob'))
    roots1={r['knob']:r for r in iroots};rootdiff=max(abs(r['root']-roots1[r['knob']]['root'])for r in roots)
    out=[r for r in roots if not nominal[r['label']]];assert len(out)==1 and out[0]['label']=='Tsh +0.5 nm'
    sm=check['model_summary'];outputs[arm]={'rows':len(obj),'template_exact':True,'csv_sha_verified':True,'rank_exact':True,'rank_matches_independent_and_old':True,'numerical_pass':sm['numerical_pass'],'nominal_range_pass':sum(nominal.values()),'outside_label':out[0]['label'],'Vth0_upper_overflow_uV':(out[0]['root']-high)*1e6,'max_abs_root_leak_mismatch_pct':max(abs(r['leak_pct']) for r in roots),'max_abs_30bisection_delay_discrepancy_pp':max(abs(r['baseline_abs_tpd_delta_pp']) for r in roots),'max_independent_csv_field_difference_pp':diff(obj,idf),'max_refit_csv_field_difference_pp':diff(obj,odf),'max_independent_root_diff_V':rootdiff,'num_faster_nominal':sum(float(r['tpd_iso_pct'])<0 for r in obj),'num_slower_nominal':sum(float(r['tpd_iso_pct'])>0 for r in obj),'engineering_gate':sm['engineering_gate'],'nominal_range_gate':sm['nominal_range_gate'],'endpoint_leak_excess_pct':sm['Tsh_upper_edge']['endpoint_leak_pct']}
    rows[arm]={r['knob']:r for r in obj}
ora=rows['offset_RBF'];comp={arm:{'rank_agreements':sum(ora[k]['rank']==rows[arm][k]['rank'] for k in labels),'delay_sign_agreements':sum(math.copysign(1,float(ora[k]['tpd_iso_pct']))==math.copysign(1,float(rows[arm][k]['tpd_iso_pct'])) for k in labels)} for arm in ['B','B_RBF']}
print(json.dumps({'schema':columns,'arms':outputs,'offset_vs':comp},allow_nan=False))
