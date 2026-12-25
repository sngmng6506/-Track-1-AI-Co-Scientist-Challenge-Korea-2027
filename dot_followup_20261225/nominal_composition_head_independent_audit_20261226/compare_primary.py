"""Only compare independently frozen aggregate metrics; no model/data access."""
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent
PRIMARY=HERE.parent/'nominal_composition_head_20261226/aggregate.json'
SECONDARY=HERE/'aggregate.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads(SECONDARY.read_text());b=json.loads(PRIMARY.read_text())
names={'R':('Rs',['Rc','Rv','Rx']),'C':('Cside',['Cgc','Cfr','Cis'])}
arms={'fixed_mean':'fixed_mean','linear_alr':'linear_ALR','quadratic_alr':'quadratic_ALR'}
maxdiff=0.;num=0;gatecount=0
def compare(x,y,cols):
    global maxdiff,num
    pairs=[(x['MAF_pp'],y['MAF_pp']),(x['rowMAF_p95_pp'],y['p95_row_mean_abs_pp']),(x['Aitchison_mean'],y['mean_Aitchison']),(x['invalid'],y['invalid_count'])]+[(vx,y['per_component_MAE_pp'][k])for vx,k in zip(x['component_MAE_pp'],cols)]
    for xx,yy in pairs:
        maxdiff=max(maxdiff,abs(xx-yy));num+=1
for p in 'np':
    for dep,(pri,cols)in names.items():
        x=a['reports'][p][dep];y=b['by_pol'][p][pri]
        assert x['quadratic_pooled_gate']==y['quad_cell_gate_20pct'];gatecount+=1
        for m,n in arms.items():
            compare(x['pool'][m],y['pooled'][n],cols)
            if m!='fixed_mean':
                rel=1-x['pool'][m]['MAF_pp']/x['pool']['fixed_mean']['MAF_pp']
                maxdiff=max(maxdiff,abs(rel-y['fraction_MAF_reduction_vs_fixed'][n]));num+=1
        for i,f in enumerate(x['folds']):
            g=y['fold_metrics'][str(i)]
            assert f['quadratic_vs_fixed_fold_gate']==g['quad_noninferior_fold'];gatecount+=1
            for m,n in arms.items():compare(f['metrics'][m],g[n],cols)
        assert sum(f['quadratic_vs_fixed_fold_gate'] for f in x['folds'])==y['quad_fold_gate_count']
assert gatecount==24 and num==512 and maxdiff<1e-9
assert a['pooled_gate_pass']==b['quad_primary_cells_passing'] and a['fold_gate_pass']==b['quad_primary_folds_noninferior']
out=dict(scope='Compare fixed independent metrics only; no labels or fit. Primary and independent locks share exact fraction estimator/split; no curve/circuit adaptation.',source_sha256=sha(Path(__file__)),primary_aggregate_sha256=sha(PRIMARY),independent_aggregate_sha256=sha(SECONDARY),numeric_memberships=num,max_abs_numeric_discrepancy=maxdiff,gate_memberships=gatecount,all_gates_equal=True,pooled_gates=[a['pooled_gate_pass'],a['pooled_gate_total']],fold_gates=[a['fold_gate_pass'],a['fold_gate_total']])
with (HERE/'primary_parity.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(num,'numeric memberships, max discrepancy',maxdiff,'24 gates agree')
