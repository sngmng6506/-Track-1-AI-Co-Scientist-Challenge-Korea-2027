"""Read-only local structural/nominal legality audit for the ASK2027 Track1 CSVs.

Not an official scorer, submission tool, or certification engine. Outputs only
counts, file basenames, schema/guard names, and status, not IDs, coordinates,
predictions, hashes, or file paths. The participant must supply an authorized kit.
The kit's six empty templates are header contracts, not candidate files.
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

FILES={1:'task1_curves.csv',2:'task2_knob.csv',3:'task3_sigma.csv',
       4:'task4_stdcell.csv',5:'task5_sram.csv',6:'task6_wac.csv'}
SHAPES={1:(600,70),2:(7,7),3:(40,4),4:(5,12),5:(5,14),6:(15,4)}
NONNUM={1:{'design_id','type'},2:{'knob'},3:{'design_id','type'},
        4:set(),5:set(),6:{'case'}}
DESIGN_KEYS=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0')

def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as stream:
        z=csv.reader(stream,strict=True)
        head=next(z,None)
        if not head: raise ValueError('empty file/header')
        rows=[]
        for r in z:
            if len(r)!=len(head): raise ValueError('ragged CSV')
            rows.append(r)
    return head,rows

def read_ids(kit,prefix):
    out=[]
    for typ in ('n','p'):
        h,rs=read_csv(kit/'data'/f'{prefix}_{typ}_inputs.csv')
        out.extend((r[h.index('design_id')],r[h.index('type')]) for r in rs)
    if len(set(out))!=len(out): raise ValueError('kit ID/type duplication')
    if collections.Counter(t for _,t in out)!=collections.Counter({'n':len(out)//2,'p':len(out)//2}):
        raise ValueError('kit polarity mismatch')
    return out

def audit(kit, paths):
    spec=json.loads((kit/'data/spec.json').read_text(encoding='utf-8'))
    ids={1:read_ids(kit,'device_test'),3:read_ids(kit,'mc_test')}
    if len(ids[1])!=600 or len(ids[3])!=40: raise ValueError('kit version/ID count differs')
    labels=[s['label'] for s in spec['knob_steps']]
    contexts=[(c['case'],float(w)) for c in spec['wac_cases'] for w in spec['wac_widths_nm']]
    if len(set(labels))!=7 or len(set(contexts))!=15:
        raise ValueError('kit version/knob or context count differs')
    results={}
    for task,name in FILES.items():
        errs=collections.Counter(); notes=collections.Counter()
        expected,templates=read_csv(kit/'submission_templates'/name)
        if len(expected)!=SHAPES[task][1] or templates or len(set(expected))!=len(expected):
            raise ValueError('kit template differs from the supplied version')
        result={'official_filename':name,'expected_shape':list(SHAPES[task]),
                'status':'MISSING','structural_errors':{},'diagnostics':{}}
        results[str(task)]=result
        path=paths.get(task)
        if path is None or not path.is_file():
            continue
        try:
            header,raw=read_csv(path)
        except (OSError,UnicodeError,csv.Error,ValueError):
            result.update(status='REJECT_LOCAL',structural_errors={'unreadable_or_ragged_csv':1})
            continue
        result['observed_shape']=[len(raw),len(header)]
        if header!=expected:
            errs['header_not_exact_template_order']+=1
        if len(raw)!=SHAPES[task][0]:
            errs['row_count_mismatch']+=1
        if header!=expected:
            result.update(status='REJECT_LOCAL',structural_errors=dict(errs))
            continue
        rows=[]; invalid_numeric=False
        for row in raw:
            rec={}
            for k,v in zip(header,row):
                if k in NONNUM[task]:
                    if not v.strip(): errs['blank_key_field']+=1
                    rec[k]=v
                else:
                    try:
                        rec[k]=float(v)
                        if not math.isfinite(rec[k]): raise ValueError
                    except ValueError:
                        errs['nonfinite_or_missing_numeric_field']+=1
                        invalid_numeric=True
            rows.append(rec)
        if invalid_numeric:
            result.update(status='REJECT_LOCAL',structural_errors=dict(errs))
            continue
        if task in (1,3):
            keys=[(r['design_id'],r['type']) for r in rows]
            if len(set(keys))!=len(keys): errs['duplicate_id_type']+=len(keys)-len(set(keys))
            exp=set(ids[task]); obs=set(keys)
            if exp-obs: errs['expected_id_type_missing']+=len(exp-obs)
            if obs-exp: errs['unexpected_id_type']+=len(obs-exp)
            if len(keys)==len(ids[task]) and obs==exp and keys!=ids[task]:
                notes['nonbaseline_n_then_p_id_order']+=1
        if task in (2,4,5):
            ranks=[r['rank'] for r in rows]
            if sorted(ranks)!=list(range(1,len(ranks)+1)): errs['rank_not_1_to_n_permutation']+=1
            elif ranks!=list(range(1,len(ranks)+1)): notes['rank_rows_not_sorted']+=1
        if task==1:
            curve_cols=[[k for k in expected if k.startswith(prefix)] for prefix in
                        ['logId_vd0.05_','logId_vd0.65_','Id_vg0.325_','Id_vg0.65_','Cgg_']]
            for row in rows:
                if any(row[c]<0 for cols in curve_cols[2:4] for c in cols) or any(row[c]<0 for c in curve_cols[4]):
                    notes['negative_current_magnitude_or_capacitance_rows']+=1
                if any(row[cols[0]]!=0 for cols in curve_cols[2:4]):
                    notes['nonzero_Vd0_rows']+=1
                if any(any(row[y]<row[x] for x,y in zip(cols,cols[1:])) for cols in curve_cols):
                    notes['nonmonotone_curve_rows']+=1
                if row['Vtsat']<=0: notes['nonpositive_unscored_Vtsat_rows']+=1
        elif task==2:
            ks=[r['knob'] for r in rows]; exp=set(labels); obs=set(ks)
            if len(ks)!=len(obs): errs['duplicate_knob']+=len(ks)-len(obs)
            if exp-obs: errs['expected_knob_missing']+=len(exp-obs)
            if obs-exp: errs['unknown_knob']+=len(obs-exp)
            ordered=sorted(rows,key=lambda r:r['rank'])
            if any(a['tpd_iso_pct']>b['tpd_iso_pct'] for a,b in zip(ordered,ordered[1:])):
                notes['rank_not_ascending_delay_change']+=1
            notes['iso_leak_hidden_evaluator_missing']+=1
            notes['compensated_Vth0_not_in_template_review_diagnostic_separately']+=1
        elif task==3:
            for r in rows:
                if r['sigma_Vtsat']<0: errs['negative_scored_standard_deviation']+=1
                if r['sigma_log10_Ion']<0: notes['negative_unscored_standard_deviation_rows']+=1
        elif task in (4,5):
            widths=('Wn','Wp') if task==4 else ('W_PU','W_PD','W_PG')
            seen=[]
            for r in rows:
                for k in (*DESIGN_KEYS,*widths):
                    lo,hi=spec['bounds'][k if k in DESIGN_KEYS else 'W']
                    if not (float(lo)<=r[k]<=float(hi)):
                        errs['nominal_design_bound_violation']+=1
                contact=spec['irds']['CPP_nm']-r['Lg']-2*r['Tsp']-2
                if contact<spec['process_rules']['min_contact_length_nm']:
                    errs['nominal_contact_length_violation_rows']+=1
                seen.append(tuple(r[k] for k in (*DESIGN_KEYS,*widths)))
                if task==4:
                    if r['pred_leak_p99_nA']>spec['specs']['logic']['leakage_p99_A']*1e9:
                        notes['model_column_raw_leak_above_spec_rows']+=1
                    if r['pred_tpd_p99_ps']<=0 or r['pred_leak_p99_nA']<0:
                        notes['unphysical_model_prediction_rows']+=1
                else:
                    if r['pred_rm6_mV']<0 or r['pred_wm6_mV']<0:
                        notes['model_column_margin_below_spec_rows']+=1
                    area=2*spec['irds']['CPP_nm']*(2*max(r['W_PD'],r['W_PG'])+2*r['W_PU']+3*spec['fixed']['sram_spacing_nm'])*1e-6
                    # Template predicted area is unscored; baseline prints 6 significant digits.
                    if not math.isclose(area,r['pred_area_um2'],rel_tol=1e-5,abs_tol=1e-8):
                        notes['model_area_column_formula_mismatch_rows']+=1
            duplicates=len(seen)-len(set(seen))
            if duplicates: notes['duplicate_candidate_rows_not_an_explicit_organizer_rule']+=duplicates
            notes['actual_hidden_mc_unverified']+=1
            notes['internal_strict_and_actual_reference_guard_not_checked']+=1
            if task==5: notes['read_current_missing_from_csv_and_not_certified']+=1
        elif task==6:
            keys=[(r['case'],r['W']) for r in rows]; exp=set(contexts); obs=set(keys)
            if len(keys)!=len(obs): errs['duplicate_wac_context']+=len(keys)-len(obs)
            if exp-obs: errs['expected_wac_context_missing']+=len(exp-obs)
            if obs-exp: errs['unknown_wac_context']+=len(obs-exp)
            if len(keys)==len(contexts) and obs==exp and keys!=contexts:
                notes['nonbaseline_context_order']+=1
            for r in rows:
                if not 0<=r['best_depth']<=1: errs['wac_depth_outside_0_to_1']+=1
            notes['actual_hidden_depth_regret_unverified']+=1
        result.update(status='REJECT_LOCAL' if errs else 'STRUCTURALLY_READABLE_NOT_ADOPTED',
                      structural_errors=dict(errs),diagnostics=dict(notes))
    complete=all(v['status']=='STRUCTURALLY_READABLE_NOT_ADOPTED' for v in results.values())
    return {'audit_contract':'supplied kit version; exact templates, canonical field names, finite entries and nominal legality; not official scorer',
            'status':'SIX_CSV_STRUCTURAL_CHECK_ONLY' if complete else 'INCOMPLETE_OR_STRUCTURAL_FAILURE',
            'official_score_verified':False,'submission_ready':False,'adopted':False,'tasks':results}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit',required=True,type=Path)
    p.add_argument('--directory',type=Path,help='Directory of canonical filenames, read only.')
    p.add_argument('--map',action='append',default=[],metavar='TASK=FILE',
                   help='Explicit file per task; allows local private alternative filenames without renaming.')
    args=p.parse_args()
    paths={t:args.directory/f for t,f in FILES.items()} if args.directory else {}
    for mapping in args.map:
        try:
            task,path=mapping.split('=',1); task=int(task)
            if task not in FILES: raise ValueError
        except ValueError: p.error('map must be TASK=FILE with TASK in 1...6')
        paths[task]=Path(path)
    try:
        print(json.dumps(audit(args.kit,paths),ensure_ascii=False,indent=2))
    except (OSError,UnicodeError,csv.Error,ValueError,KeyError,IndexError,TypeError):
        print(json.dumps({'status':'KIT_READ_OR_VERSION_FAILURE','submission_ready':False,'adopted':False}))
        return 2
    return 0

if __name__=='__main__': raise SystemExit(main())
