"""Independent static owner-review artifact audit. No model or simulator calls.
Output counts/status only: no rows, coordinates, depths, or private digests.
"""
from pathlib import Path, PurePosixPath
from collections import Counter
import csv, json, io, zipfile, hashlib, math, stat, re, sys

P=Path(__file__).resolve().parents[1]
KIT=next((P.parent/'track1_in/extracted').glob('*/data/spec.json')).parent.parent
OLD=P/'offset_checkpoint_task123_handoff_20261226'/'ASK2027_OFFSET_RBF_TASK123_CHECKPOINT_ONLY_PRIVATE_NOT_SUBMISSION.zip'
NEW=P/'integrated_task1_6_owner_review_20261226'/'ASK2027_TASK1_6_INTEGRATED_OWNER_ONLY_PRIVATE_NOT_SUBMISSION.zip'
SOURCES={
4:P/'logic_reviewer_mixed_portfolio_20261226/receipt/PRIVATE_TASK4_REVIEW_MIXED_OFFSET_ONLY_NOT_SUBMISSION.csv',
5:P/'sram_reviewer_mixed_export_20261226/OWNER_ONLY_NOT_SUBMISSION/PRIVATE_REVIEWER_MIXED_task5_sram_NOT_SUBMISSION.csv',
6:P/'task6_primary_provisional_20261226/TASK6_FULLFULL_FIXED_RECIPE_PRIVATE_NOT_SUBMISSION.csv'}
TEMPLATES={1:'task1_curves.csv',2:'task2_knob.csv',3:'task3_sigma.csv',4:'task4_stdcell.csv',5:'task5_sram.csv',6:'task6_wac.csv'}
SHAPES={1:(600,70),2:(7,7),3:(40,4),4:(5,12),5:(5,14),6:(15,4)}
C=Counter()
def need(ok,kind,part='zip'):
    if not ok: raise AssertionError(f'{part}:{kind}')
    C[part]+=1
def sha(b):return hashlib.sha256(b).hexdigest()
def safezip(z,part='zip'):
    names=z.namelist()
    need(z.testzip() is None,'CRC',part)
    need(len(names)==len(set(names)),'no duplicate paths',part)
    for i in z.infolist():
        n=i.filename; p=PurePosixPath(n)
        need(not any(x in ('..','.') for x in p.parts) and not p.is_absolute() and '\\' not in n and ':' not in n,'safe relative path',part)
        need(not stat.S_ISLNK(i.external_attr>>16),'no symbolic links',part)
        need((i.flag_bits & 1)==0,'unencrypted CRC checked',part)
    # Single root manifest, optionally a fixed enclosing one-component path.
    candidates=[n for n in names if PurePosixPath(n).name=='MANIFEST.sha256']
    need(len(candidates)==1,'one exhaustive digest manifest',part)
    mf=candidates[0]; prefix=str(PurePosixPath(mf).parent)
    prefix='' if prefix=='.' else prefix+'/'
    need(all(n.startswith(prefix) for n in names),'one common package root',part)
    entries={}
    for line in z.read(mf).decode('utf8').splitlines():
        if not line.strip(): continue
        m=re.fullmatch(r'([0-9a-fA-F]{64})\s+\*?(.+)',line)
        need(m is not None,'manifest line format',part)
        dig,n=m.groups(); key=prefix+n
        need(key not in entries and key in names and key!=mf,'unique manifest file',part)
        need(sha(z.read(key))==dig.lower(),'member digest exact',part)
        entries[key]=dig
    need(set(entries)=={n for n in names if not n.endswith('/') and n!=mf},'manifest covers every actual file',part)
    return names,mf,entries
def parse(b):
    r=csv.reader(io.StringIO(b.decode('utf-8-sig')),strict=True)
    h=next(r); return h,list(r)
def fileparse(f):return parse(f.read_bytes())
def floats(records,h,t):
    blank={1:{'design_id','type'},2:{'knob'},3:{'design_id','type'},4:set(),5:set(),6:{'case'}}[t]
    part=f'task{t}'
    out=[]
    for r in records:
        need(len(r)==len(h),'row width',part)
        d={}
        for k,v in zip(h,r):
            if k in blank:
                need(bool(v.strip()),'nonempty key',part)
                d[k]=v
            else:
                f=float(v)
                need(math.isfinite(f),'finite number',part)
                d[k]=f
        out.append(d)
    return out
def ids(prefix):
    ans=[]
    for pol in ('n','p'):
        h,rows=fileparse(KIT/'data'/f'{prefix}_{pol}_inputs.csv')
        for r in rows:
            need(r[h.index('type')]==pol,'supplied type matches file',prefix)
            ans.append((r[h.index('design_id')],pol))
    need(len(ans)==len(set(ans)),'provided unique ID/pol',prefix)
    return ans
def verify_csv(t,b,spec):
    part=f'task{t}'; h,r=parse(b); eh,er=fileparse(KIT/'submission_templates'/TEMPLATES[t])
    need(h==eh and not er,'official header',part)
    need(len(set(h))==len(h) and (len(r),len(h))==SHAPES[t],'exact shape',part)
    a=floats(r,h,t)
    if t in (1,3):
        exp=ids('device_test' if t==1 else 'mc_test')
        x=[(d['design_id'],d['type']) for d in a]
        need(x==exp,'exact supplied input ordering',part)
        need(Counter(z[1] for z in x)==Counter({'n':len(x)//2,'p':len(x)//2}),'balanced polarity',part)
        if t==1:
            positive=[k for k in h if k.startswith(('Id_vg','Cgg_')) and not k.endswith('vd0.000')]
            z=[k for k in h if k.startswith('Id_vg') and k.endswith('vd0.000')]
            need(len(z)==2,'structural-zero columns',part)
            for d in a:
                need(all(d[k]==0 for k in z),'structural zero true',part)
                need(all(d[k]>0 for k in positive),'positive current/Cgg',part)
                for pref in ('logId_vd0.05_','logId_vd0.65_','Id_vg0.325_','Id_vg0.65_','Cgg_'):
                    v=[d[k] for k in h if k.startswith(pref)]
                    need(all(x<=y+1e-15 for x,y in zip(v,v[1:])),'nondecreasing curve',part)
        else:
            for d in a: need(d['sigma_Vtsat']>0 and d['sigma_log10_Ion']>0,'positive SD',part)
    if t in (2,4,5):
        need([d['rank'] for d in a]==list(range(1,len(a)+1)),'rank ascending integer',part)
    if t==2:
        need({d['knob'] for d in a}=={x['label'] for x in spec['knob_steps']},'official steps',part)
        need(all(x['tpd_iso_pct']<=y['tpd_iso_pct'] for x,y in zip(a,a[1:])),'rank by actual displayed iso change',part)
        q=P/'checkpoint_only_task2_delivery_20261226/TASK2_offset_RBF_PRIVATE_CHECKPOINT_ONLY_CHECKS.json'
        s=json.loads(q.read_text())
        need(s['csv_sha256']==sha(b),'frozen checkpoint sidecar bound',part)
        rows={v['label']:v for v in s['rows']}
        need(set(rows)=={d['knob'] for d in a},'sidecar labels',part)
        for d in a:
            x=rows[d['knob']]
            need(x['rank']==d['rank'] and x['tpd_iso_pct']==d['tpd_iso_pct'],'rank and unrounded delay sidecar parity',part)
            need(bool(x['in_nominal'])==(spec['bounds']['Vth0'][0]<=x['root']<=spec['bounds']['Vth0'][1]),'nominal flag recomputed',part)
            need(x['process_ok'] and x['grid_crossings']==1 and abs(x['leak_pct'])<1e-8,'process/numerical sidecar guard',part)
        need(sum(x['in_nominal'] for x in rows.values())==6 and {x['knob'] for x in rows.values() if not x['in_nominal']}=={'Tsh'},'one nominal Tsh HOLD',part)
        m=s['model_summary']; need((m['numerical_pass'],m['nominal_range_pass'],m['engineering_gate'],m['nominal_range_gate'])==(7,6,'PASS','HOLD'),'published status matches',part)
    if t in (4,5):
        w=('Wn','Wp') if t==4 else ('W_PU','W_PD','W_PG')
        geo=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0')
        need(len({tuple(d[k] for k in (*geo,*w)) for d in a})==5,'five distinct designs',part)
        for d in a:
            for k in (*geo,*w):
                lo,hi=spec['bounds']['W' if k in w else k]
                need(lo<=d[k]<=hi,'nominal bounds',part)
            need(spec['irds']['CPP_nm']-d['Lg']-2*d['Tsp']-2>=spec['process_rules']['min_contact_length_nm'],'nominal contact',part)
            if t==4:
                need(d['pred_tpd_p99_ps']>0 and 0<d['pred_leak_p99_nA']<=3,'local raw proxy',part)
            else:
                area=2*spec['irds']['CPP_nm']*(2*max(d['W_PD'],d['W_PG'])+2*d['W_PU']+3*spec['fixed']['sram_spacing_nm'])*1e-6
                need(math.isclose(area,d['pred_area_um2'],rel_tol=1e-10,abs_tol=1e-12),'area formula',part)
                need(d['pred_rm6_mV']>=0 and d['pred_wm6_mV']>=0,'local raw margin proxy',part)
    if t==6:
        exp=[(c['case'],float(w)) for c in spec['wac_cases'] for w in spec['wac_widths_nm']]
        need([(d['case'],d['W']) for d in a]==exp,'15 ordered distinct official contexts',part)
        for d in a:
            need(0<=d['best_depth']<=1 and abs(d['best_depth']*20-round(d['best_depth']*20))<1e-10,'legal fixed baseline grid',part)
    return a

def main():
    spec=json.loads((KIT/'data/spec.json').read_text())
    old_sources={}
    with zipfile.ZipFile(OLD) as z:
        names,mf,entries=safezip(z,'prior_task123_manifest')
        for t in (1,2,3):
            cand=[n for n in names if PurePosixPath(n).name.startswith(f'TASK{t}_') and n.lower().endswith('.csv')]
            need(len(cand)==1,'one original Task CSV','prior_task123_manifest')
            old_sources[t]=z.read(cand[0])
        l=json.loads(z.read('PRIVATE_LINEAGE_MANIFEST.json'))
        need(all(l[x] is False for x in ('adopted','official_score_verified','submission_ready')),'prior nonadoption','prior_task123_manifest')
        for e in l['tasks']:
            need(sha(old_sources[e['task']])==e['output_sha256'],'prior frozen lineage digest','prior_task123_manifest')
    src={**old_sources,**{k:p.read_bytes() for k,p in SOURCES.items()}}
    need(stat.S_IMODE(NEW.stat().st_mode)==0o600,'owner-only ZIP mode')
    result={}
    with zipfile.ZipFile(NEW) as z:
        names,mf,entries=safezip(z)
        csvs=[n for n in names if n.lower().endswith('.csv')]
        need(len(csvs)==6,'six CSV only (no additional candidates)')
        for t,b in src.items():
            found=[n for n in csvs if z.read(n)==b]
            need(len(found)==1,'exact archived source bytes',f'task{t}')
            verify_csv(t,z.read(found[0]),spec)
            need(PurePosixPath(found[0]).name==TEMPLATES[t],'canonical name inside owner-only packet',f'task{t}')
            result[str(t)]={'shape':list(SHAPES[t]),'exact_source_bytes':True,'template_compatible':True}
        # No model weights, raw training/test data or nested archives; only approved review docs.
        allow={'.csv','.md','.json','.sha256','.py','.txt'}
        need(all(PurePosixPath(n).suffix.lower() in allow for n in names if not n.endswith('/')),'review-only member types')
        docs=[n for n in names if PurePosixPath(n).name.upper().startswith('README') and n.lower().endswith('.md')]
        need(bool(docs),'owner readme')
        readme='\n'.join(z.read(n).decode('utf8') for n in docs)
        low=readme.lower()
        result['readme_scan']={'has_HOLD':'HOLD' in readme,'has_Tsh':'Tsh' in readme,'has_R4':'R4' in readme,
          'has_official_caveat':(('official' in low and ('not official' in low or 'official score' in low or 'hidden evaluation' in low)) or ('공식' in low and '미확인' in low)),
          'has_no_submission_caveat':'not submission' in low and ('do not publish or submit' in low or '올리거나 이 상태로 제출하지 마세요' in low),
          'has_original_missing_caveat':all(x in readme for x in ('R11','R19','R4')) and ('not reproduced' in low or '재현 아님' in low),
          'has_final_format_pending_caveat':('final format' in low and 'pending' in low) or ('최종 제출 형식' in low and '미확인' in low),
          'has_no_actual_safety_caveat':('physical safety' in low and 'not official' in low) or ('물리 안전 보장이 아닙니다' in low),
          'has_no_preliminary_handoff_claim':('preliminary plan' in low and 'separate deliverables' in low) or ('예선 hwpx' in low and '별도 문서' in low),
          'has_task2_internal_not_official_disqualification':('내부 진단은 공식 실격 판정이 아니' in low and '클램핑/수정 없음' in low),
          'has_correct_private_manifest_reference':'private_manifest.json' in low}
        need(all(result['readme_scan'].values()),'warning text retained')
        manifests=[n for n in names if PurePosixPath(n).name=='PRIVATE_MANIFEST.json']
        need(len(manifests)==1,'private provenance manifest')
        q=json.loads(z.read(manifests[0]))
        for k in ('submission_ready','adopted','submitted','official_score_verified','original_R11_R19_R4_reproduced','preliminary_HWPX_included','final_interpretation_report_included'):
            need(q.get(k) is False,'nonadoption and scope flag')
        for k in ('no_new_model_or_mc_calls','task2_hold','final_competition_format_pending'):
            need(q.get(k) is True,'nonadoption and scope flag')
        need(set(q['files'])==set(TEMPLATES.values())==set(q['static_checks']),'complete manifest source/output map')
        bindings={
          4:(SOURCES[4].parent/'PRIVATE_RECEIPTS.json','private_receipt_sha256'),
          5:(SOURCES[5].parent/'PRIVATE_REVIEWER_MIXED_BINDING_NOT_SUBMISSION.json','private_binding_sha256'),
          6:(SOURCES[6].parent/'PRIVATE_BINDING_NOT_SUBMISSION.json','private_binding_sha256')}
        for t,b in src.items():
            n=TEMPLATES[t]; e=q['files'][n]
            need(e['origin_member_sha256']==sha(b),'source manifest hash bound',f'task{t}')
            need(e['template_sha256']==sha((KIT/'submission_templates'/n).read_bytes()),'official template hash bound',f'task{t}')
            need((e['rows'],e['columns'])==SHAPES[t] and e['bytes']==len(b) and e['archive_name']==n,'source manifest shape bytes path',f'task{t}')
            need(e['status'].startswith('PROVISIONAL' if t in (1,3) else 'HOLD'),'status not promoted',f'task{t}')
            v=q['static_checks'][n]
            need(v['exact_header'] is True and (v['rows'],v['columns'])==SHAPES[t],'reported static checks parity',f'task{t}')
            if t<4:
                need((P/e['origin_archive']).resolve()==OLD.resolve() and sha(OLD.read_bytes())==e['origin_archive_sha256'],'prior archive lineage exact',f'task{t}')
                with zipfile.ZipFile(OLD) as old:
                    need(old.read(e['origin_member'])==b and sha(old.read('PRIVATE_LINEAGE_MANIFEST.json'))==e['lineage_manifest_sha256'],'prior member and manifest exact',f'task{t}')
            else:
                path,k=bindings[t]
                need((P/e['origin_file']).resolve()==SOURCES[t].resolve() and sha(path.read_bytes())==e[k],'latest binding exact',f'task{t}')
                j=json.loads(path.read_text())
                if t==4: m=dict(zip(j['source_paths'],j['source_sha256'])); root=Path('.')
                elif t==5: m=j['private_source_digests']; root=P
                else: m=j['private_input_bindings']; root=Path('.')
                need(e['receipt_source_bindings_verified']==len(m),'upstream binding count',f'task{t}')
                for fp,d in m.items():
                    need(sha((root/fp).read_bytes())==d,'upstream source hash bound',f'task{t}')
        need(all(stat.S_IMODE(i.external_attr>>16)==0o600 for i in z.infolist() if not i.is_dir()),'owner-only extracted member mode')
        result['archive_member_count']=len(entries)+1
    result.update(scope='Static private archive identity/schema/nominal legality only; not scoring or actual safety.',
      passed=True,checks_by_area=dict(C),checks_total=sum(C.values()),official_score_verified=False,submission_ready=False,adopted=False,
      no_model_simulator_calls=True,no_rows_coordinates_depth_choices_or_private_digests_emitted=True)
    out=Path(__file__).resolve().parent/'verification_safe.json'
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
