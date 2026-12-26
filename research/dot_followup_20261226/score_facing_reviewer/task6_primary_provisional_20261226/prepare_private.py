"""Reconstruct archived Task6 full/full model-only depths, private file only.
No new rule, nominal training, extra labels, or submission. Raw candidate rows
are written only to PRIVATE_NOT_SUBMISSION.csv, never emitted on stdout.
"""
import os,sys,json,hashlib,csv,io,contextlib,runpy
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
P=Path('track1_private').resolve();HERE=Path(__file__).resolve().parent
PRIMARY=P/'wac_fixed_recipe_regret_20261226'
INDEP=P/'task6_committee_independent_20261226'
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compare(a,b,tol=1e-12):
    if isinstance(a,dict):
        need(isinstance(b,dict) and a.keys()==b.keys(),'aggregate fields differ')
        return max((compare(v,b[k],tol) for k,v in a.items()),default=0.)
    if isinstance(a,(list,tuple)):
        need(isinstance(b,(list,tuple)) and len(a)==len(b),'array shape differs')
        return max((compare(x,y,tol) for x,y in zip(a,b)),default=0.)
    if isinstance(a,bool) or isinstance(b,bool) or isinstance(a,str) or isinstance(b,str) or a is None or b is None:
        need(a==b,'aggregate non-numeric differs');return 0.
    d=abs(float(a)-float(b));need(d<=tol,'archived aggregate numeric mismatch');return d
def main():
    kits=list(Path('track1_in/extracted').glob('*/submission_templates/task6_wac.csv'));need(len(kits)==1,'ambiguous/missing official template')
    template=kits[0].resolve();kit=template.parent.parent
    baseline=kit/'baseline'/'task6.py';need(baseline.is_file(),'official baseline missing')
    readmes=list(kit.glob('README*'));need(len(readmes)==1,'ambiguous/missing kit README')
    readme=readmes[0]
    with template.open(newline='',encoding='utf-8-sig') as f:
        rr=csv.reader(f);header=next(rr);need(not list(rr),'unexpected template rows')
    need(header==['case','W','best_depth','delay_change_pct'],'template schema')
    official=baseline.read_text(encoding='utf-8')
    need('np.linspace(0, 1, 21)' in official and 'np.argmin(tp)' in official and '100 * (tp[j] / tp[0] - 1)' in official and "float_format='%.4f'" in official,'official recipe changed')
    archived=json.loads((PRIMARY/'aggregate.json').read_text());indarch=json.loads((INDEP/'aggregate.json').read_text())
    ck=P/'task1_vt_offset'/'checkpoint_private'
    # Checkpoint actual source names are declared by existing loader; bind all checkpoint files here.
    inputs=[PRIMARY/'audit.py',PRIMARY/'aggregate.json',INDEP/'replay_independent.py',INDEP/'aggregate.json',template,baseline,readme,
        kit/'data'/'wac_train_n.csv',kit/'data'/'wac_train_p.csv',P/'wac_offset_transfer'/'wac_offset_transfer.py',
        P/'wac_restricted'/'wac_restricted.py',P/'task1_vt_offset'/'offset_circuit_model.py',P/'wac_offset_transfer'/'aggregate.json',
        *[x for x in ck.iterdir() if x.is_file()],HERE/'LOCK.md',Path(__file__).resolve()]
    before={str(q):sha(q) for q in inputs}
    # Run exact primary source unmodified. Its stdout is aggregate only, captured for archive equality.
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):state=runpy.run_path(str(PRIMARY/'audit.py'))
    cur=json.loads(buf.getvalue());primary_delta=compare(cur,archived)
    T=np.asarray(state['T']);ja=np.asarray(state['primary'],dtype=int);jr=np.asarray(state['robust'],dtype=int)
    g=np.asarray(state['grid']);c=state['c'];GEO=state['GEO'];contexts=state['contexts']
    need(T.shape==(25,15,21) and np.isfinite(T).all() and (T>0).all() and ja.shape==jr.shape==(15,),'primary replay shape')
    need(np.array_equal(ja,np.argmin(T[0],axis=1)),'first-argmin primary')
    need(cur['provisional_research_gate_all'] is False and cur['adopted'] is False,'prior gate semantics')
    # Independently reuse archived second implementation, changing only stdout emission to return arrays in memory.
    ip=INDEP/'replay_independent.py';source=ip.read_text();needle='    print(json.dumps(o,indent=2,allow_nan=False))'
    need(source.count(needle)==1,'independent output hook mismatch')
    source=source.replace(needle,'    return D,np.asarray(j0,dtype=int),np.asarray(jr,dtype=int),o')
    ns={'__file__':str(ip),'__name__':'private_archived_replay'}
    oldargv=sys.argv
    try:
        sys.argv=[str(ip)];exec(compile(source,str(ip),'exec'),ns)
        D,j0,jr2,o=ns['main']()
    finally:sys.argv=oldargv
    indep_delta=compare(o,indarch)
    need(D.shape==T.shape and np.isfinite(D).all() and (D>0).all(),'independent delay shape')
    need(np.array_equal(ja,j0) and np.array_equal(jr,jr2),'independent primary/robust decisions differ')
    rel=float(np.max(np.abs(T-D)/T));need(rel<=1e-12,'independent delay numerical parity')
    # Construct precisely the baseline schema and iteration; use primary choice only.
    from mbcfet_kit import SPEC,with_w
    order=[(q,W) for q in SPEC['wac_cases'] for W in SPEC['wac_widths_nm']]
    need(len(order)==15 and len(set((q['case'],float(W)) for q,W in order))==15,'official context shape')
    rows=[];delta=[]
    for i,(q,W) in enumerate(order):
        base=with_w(dict(SPEC['reference_device'],ksp=q['ksp'],Tsp=q['Tsp']),W)
        need(all(float(base[k])==float(contexts[i][k]) for k in GEO),'official context order differs')
        need(c.process_ok(base) and all(c.BOUNDS[k][0]<=base[k]<=c.BOUNDS[k][1] for k in c.DEV_KEYS+['W']),'context geometry bounds/contact')
        need(base['Vth0']==SPEC['reference_device']['Vth0'],'reference work function changed')
        j=int(ja[i]);x=float(g[j]);dy=float(100*(T[0,i,j]/T[0,i,0]-1.0))
        d2=float(100*(D[0,i,j]/D[0,i,0]-1.0));delta.append(abs(dy-d2))
        need(0<=x<=1 and np.isfinite(dy) and dy<=1e-12,'depth/delay bounds')
        need(np.any(np.isclose(x,np.linspace(0,1,21),rtol=0,atol=1e-14)),'grid depth')
        rows.append({'case':q['case'],'W':W,'best_depth':x,'delay_change_pct':dy})
    need(max(delta)<=1e-10,'delay change reproduction differs')
    data=pd.DataFrame(rows,columns=header).to_csv(index=False,float_format='%.4f')
    reader=csv.DictReader(io.StringIO(data));written=list(reader)
    need(reader.fieldnames==header and len(written)==15,'CSV header/row count')
    seen=set()
    for j,row in enumerate(written):
        q,W=order[j];depth=float(row['best_depth']);dy=float(row['delay_change_pct'])
        need(row['case']==q['case'] and float(row['W'])==float(W),'CSV context/order mismatch')
        key=(row['case'],float(row['W']));need(key not in seen,'CSV duplicate');seen.add(key)
        need(0<=depth<=1 and any(abs(depth-y)<=1e-12 for y in g) and abs(depth-rows[j]['best_depth'])<=5.1e-5,'CSV depth format/range')
        need(np.isfinite(dy) and dy<=1e-12 and abs(dy-rows[j]['delay_change_pct'])<=5.1e-5,'CSV delay format/range')
    need(before=={str(q):sha(q) for q in inputs},'archive/input mutation')
    # Owner-only private artifact; no public raw values, no submission.
    dst=HERE/'TASK6_FULLFULL_FIXED_RECIPE_PRIVATE_NOT_SUBMISSION.csv'
    tmp=dst.with_suffix('.tmp');tmp.write_text(data,encoding='utf-8');os.chmod(tmp,0o600);os.replace(tmp,dst)
    receipt={'scope':'Private reconstruction of archived full/full modeled 21-depth grid point choice, not original R4, not submitted/adopted, no official scores/actual circuit validation.',
      'template_header':header,'template_rows':0,'private_output_rows':15,'unique_case_width_contexts':len(seen),'official_order_exact':True,
      'columns_exact':True,'finite_grid_range_pass':True,'baseline_relative_delay_formula_unscored':True,'all_context_geometry_contact_and_vth0_pass':True,
      'primary_fullfull_grid_argmin_reproduced_15_of_15':True,'independent_primary_indices_match_15_of_15':True,'independent_robust_indices_match_15_of_15':True,
      'archived_primary_aggregate_max_abs_delta':primary_delta,'archived_independent_aggregate_max_abs_delta':indep_delta,
      'independent_modeled_delay_max_relative_delta':rel,'independent_relative_delay_change_max_abs_delta_pct':max(delta),
      'scenario_count':25,'modeled_context_count':15,'grid_depth_count':21,'positive_finite_helper_delay_values':int(T.size),
      'historical_held_cells_metric_parity':cur['old_cells_checked'],'historical_held_metric_max_delta':cur['old_metric_max_delta'],
      'historical_held_gates_passed':cur['old_gates_passed'],'historical_held_gates_total':cur['old_gates_total'],
      'primary_worst_modeled_scenario_mean_grid_regret_pct':cur['primary']['mean_worst_model_pct'],
      'primary_mean_modeled_scenario_mean_grid_regret_pct':cur['primary']['mean_over_25_model_means_pct'],
      'pointwise_minimax_worst_modeled_scenario_mean_grid_regret_pct':cur['robust']['mean_worst_model_pct'],
      'prior_minimax_gate':cur['provisional_research_gate_all'],'primary_provisional_only':True,'original_R4_reproduced':False,
      'adopted':False,'submitted':False,'read_only_archives_and_inputs_unchanged':True}
    (HERE/'aggregate.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    # Private binding receipt local only, not in public research artifacts.
    bind={'private_input_bindings':before,'private_csv_sha256':sha(dst),'scope':'Owner-only provisional output; never public.'}
    (HERE/'PRIVATE_BINDING_NOT_SUBMISSION.json').write_text(json.dumps(bind,indent=2)+'\n');os.chmod(HERE/'PRIVATE_BINDING_NOT_SUBMISSION.json',0o600)
    print(json.dumps(receipt,indent=2,allow_nan=False))
if __name__=='__main__':main()
