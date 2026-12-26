"""Static Task5 private mixed export/receipt verification; no row exposure or model calls."""
from pathlib import Path
import json,csv,hashlib,math,stat
import numpy as np
P=Path('track1_private').resolve();D=P/'sram_reviewer_mixed_export_20261226';F=D/'OWNER_ONLY_NOT_SUBMISSION';OUT=Path(__file__).resolve().parent
SAVINGS=(.025,.0125,.015,.0175,.02,.0225)
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0')
MODES=('full_geometry_residual','upper_marginal_nested_bc_p95_scenario')
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def load(x):return json.loads(Path(x).read_text())
def close(a,b,m):need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),m)
def main():
    dst=F/'PRIVATE_REVIEWER_MIXED_task5_sram_NOT_SUBMISSION.csv';r=load(F/'PRIVATE_REVIEWER_MIXED_BINDING_NOT_SUBMISSION.json');s=load(F/'aggregate_public_safe.json')
    need(sha(dst)==r['csv_sha256'] and sha(D/'export_mixed.py')==r['export_source_sha256'] and all(sha(P/k)==v for k,v in r['private_source_digests'].items()),'private source/CSV exact binding')
    need(stat.S_IMODE(dst.stat().st_mode)==0o600 and stat.S_IMODE(F.stat().st_mode)==0o700,'owner-only mode')
    (t,)=Path('track1_in/extracted').glob('*/submission_templates/task5_sram.csv');spec=load(t.parent.parent/'data/spec.json')
    with t.open(newline='') as f:head=next(csv.reader(f));need(not list(csv.reader(f)),'header-only template')
    with dst.open(newline='') as f:x=csv.DictReader(f);rows=list(x);need(head==x.fieldnames and len(rows)==5,'exact template format')
    need(sha(t)==r['kit_template_sha256'] and not r['template_Iread_column_present'] and s['Iread_missing_from_template'],'template binding')
    m=P/'sram_reviewer_mixed_portfolio_20261226';lock=load(m/'PRIVATE_POLICY_LOCK.json');rr=load(m/'PRIVATE_fresh_panels.json')
    vals={(o['mode'],o['seed_index'],o['union_slot']):o['metrics'] for o in rr};need(len(vals)==48,'fresh receipt cardinality')
    with np.load(P/'sram_supported_pool'/'private_full_residual_fd_passes.npz',allow_pickle=False) as z:g=z['geometry'];base=z['widths']
    ref=spec['reference_sram'];cpp=spec['irds']['CPP_nm'];spacing=spec['fixed']['sram_spacing_nm']
    area=lambda pu,pd,pg:2*cpp*(2*max(pd,pg)+2*pu+3*spacing)*1e-6
    refarea=area(ref['W_PU'],ref['W_PD'],ref['W_PG']);coord=set();geo=set()
    mixed=lock['policies']['mixed'];mem=lock['memberships']['mixed']
    for k,(row,rec,z,u) in enumerate(zip(rows,r['rows'],mixed,mem),1):
        c,a=z['cell'],z['area_index'];sav=SAVINGS[a];w=base[c].copy()
        if a:w[0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*spacing)*(1-sav)-w[2]-1.5*spacing
        need(int(row['rank'])==rec['rank']==k and rec['exact_locked_union_slot']==u and rec['locked_cell_index']==c and rec['locked_area_index']==a,'exact locked rank/slot')
        need(lock['rows'][u]==z,'policy identity')
        actual=[*g[c],w[2],w[1],w[0]]
        keys=[*GEO,'W_PU','W_PD','W_PG']
        for j,x in zip(keys,actual):need(float(row[j])==float(x),'exact coordinate roundtrip')
        coord.add(tuple(actual));geo.add(tuple(g[c]))
        ar=area(w[2],w[1],w[0]);close(float(row['pred_area_um2']),ar,'public area formula')
        close(100*(1-ar/refarea),100*sav,'area reduction convention')
        close(rec['area_saving_pct'],100*sav,'receipt area saving')
        y=vals[MODES[0],0,u]
        need(float(row['pred_rm6_mV'])==y[0] and float(row['pred_wm6_mV'])==y[1] and rec['prediction_median_Iread_uA']==y[2] and rec['prediction_seed']==lock['seeds'][0],'exact paired first-seed prediction fields')
        need(len(rec['existing_primary_mode_seed_records'])==8,'receipt 8 model tape values')
        count2=0
        for j,mode in enumerate(MODES):
            for t,vseed in enumerate(lock['seeds']):
                p=rec['existing_primary_mode_seed_records'][j*4+t];zv=vals[mode,t,u]
                need(p['model']==mode and p['seed']==vseed and [p['RM6_mV'],p['WM6_mV'],p['median_Iread_uA']]==zv,'paired receipt exact values')
                raw=all(x>=y for x,y in zip(zv,(0,0,30)));strict=all(x>=y for x,y in zip(zv,(8,8,31)))
                need(p['raw_pass']==raw and p['strict_circuit_only_pass']==strict,'paired raw/strict')
                count2+=raw
        need(count2==8 and rec['all_primary_raw_pass'] and not rec['old_strict_full_guard_pass'],'fresh raw diagnostic and old full guard')
    need(len(coord)==s['unique_actual_rows']==5 and len(geo)==s['distinct_seven_knob_geometries']==4,'distinct row and knob groups')
    need(s['template_shape']==[5,14] and s['exact_roundtrip_rows']==5 and s['full_primary_raw_all8_rows']==5 and s['strict_full_guard_pass_rows']==0,'safe export claims')
    need(not r['official_score_verified'] and not r['adopted'] and not r['submission_ready'] and not s['adopted'],'no adoption')
    out={'scope':'Static private mixed Task5 exact coordinate lineage, area and same-first-seed prediction fields, no model calls/values emitted','checks_passed':count,'rows':5,'distinct_knob_groups':4,'all_primary_raw_all8_rows':5,'schema_ok':True,'official_score_verified':False,'adopted':False}
    (OUT/'sram_mixed_csv_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
