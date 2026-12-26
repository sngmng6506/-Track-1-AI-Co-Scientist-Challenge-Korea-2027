"""Static arithmetic audit of worker-transcribed joint residual MLP 2x2 aggregate only.
Original runner RO/source not persisted; do not claim independent split/gradient execution.
"""
from pathlib import Path
import json,math
P=Path(__file__).resolve().parents[1];H=Path(__file__).resolve().parent;Q=P/'nominal_joint_physics_20261226'
N=0
def need(x,k):
    global N
    if not x:raise AssertionError(k)
    N+=1
def near(a,b):return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-13)
def read(p):return json.loads(Path(p).read_text())
def main():
    a=read(Q/'aggregate.json');cl=read(P/'nominal_shared_classical_20261226/aggregate.json')
    need(a['arms']==['offset_RBF','S_CP','S_PHYS','J_CP','J_PHYS'] and a['metric_order']==['IdVg_decade','IdVd_relative','Cgg_relative','composite','p95_Ioff','p95_Ioff_optimism'],'fixed experiment/metric order')
    need(set(a['cells'])=={'n_0','p_0','n_1','p_1'} and a['gate_total_per_arm']==32,'four fixed historical cells')
    # Worker reports each arm/cell physical and both false-safe gates all zero. This is aggregate assertion, not raw independent verification.
    need(a['all_zero_physical_violation_false_safe_false_abstain'] is True,'worker-reported common physical/threshold flag')
    counts=[0]*4;delta=0
    for k,v in a['cells'].items():
        need(len(v)==5 and all(len(x)==6 and all(math.isfinite(y) and y>=0 for y in x)for x in v),'finite complete arm metric array')
        b=v[0]
        m=cl['cells'][k]['metrics']['original_separate']
        q=[m['IdVg_decade'],m['IdVd_relative'],m['Cgg_relative'],(m['IdVg_decade']+m['IdVd_relative']+m['Cgg_relative'])/.3,m['p95_Ioff'],m['p95_Ioff_optimism']]
        delta=max(delta,max(abs(x-y)for x,y in zip(q,b)))
        need(all(near(x,y)for x,y in zip(q,b)),'cross-agent reconstructed comparator metric parity')
        c=[]
        for u in v[1:]:
            need(near(u[3],sum(u[:3])/.3) and u[5]<=u[4]+1e-13,'composite/optimism arithmetic')
            c.append(sum(u[i]<=1.05*b[i]for i in range(3))+int(u[4]<=.95*b[4])+int(u[5]<=b[5]+1e-12)+3)
        need(c==a['cell_gate_count'][k],'historical gate tally conditional worker common flag')
        counts=[x+y for x,y in zip(counts,c)]
    need(counts==a['gates_pooled_count']==[26,27,25,28],'aggregate gates count')
    for gr,keys in [('all4',list(a['cells'])),('n',['n_0','n_1']),('p',['p_0','p_1'])]:
        for i,v in enumerate(a['groups'][gr]):
            # Equal-panel means of six per-cell metrics, p95 here average p95 not pooled quantile.
            for j,u in enumerate(v):need(near(u,sum(a['cells'][k][i][j]for k in keys)/len(keys)),'equal-panel mean')
    g=[x[3]for x in a['groups']['all4']]
    pairs={'joint_CP':(3,1),'joint_PHYS':(4,2),'physics_separate':(2,1),'physics_joint':(4,3),'joint_physics_vs_offset':(4,0)}
    for k,(i,j) in pairs.items():need(near(a['contrasts'][k],1-g[i]/g[j]),'relative equal-panel contrast')
    # Data-independent architecture parameter arithmetic, including biases.
    j=8*24+24+24*24+24+2*(24*7+7);s=2*(8*17+17+17*17+17+17*7+7)
    need((j,s)==(a['parameter_budget_joint'],a['parameter_budget_separate'])==(1166,1170),'matched parameters arithmetic')
    need(a['steps_per_arm_per_pair']==64*(960//32)==1920,'balanced minibatch budget')
    need(a['initial_failed_before_train'] is True and 'equivalent stable' in a['numerical_fix'],'worker numerical precheck correction documented')
    need(a['decoder_parity_log_abs_max']<1e-12 and a['decoder_FD_checked_entries']>0 and a['decoder_FD_rel_max']<1e-3 and a['head_FD_abs_max']<1e-6,'reported numerical diagnostics finite/small')
    need(max(1-x/g[0]for x in g[1:])<.05 and not a['all_pass'] and not a['adopted'],'no material 5% improvement and no adoption')
    out={'scope':'Independent static worker-transcribed aggregate arithmetic and reconstructed baseline cross-run metric parity only. Original RO runner source/receipts not persisted at audit; gradient/physical/split assertions not independently rerun. Equal-panel average p95 not pooled quantile.',
         'checks':N,'all_pass':True,'cell_baseline_cross_run_max_abs_delta':delta,'historical_gate_totals_conditional_worker_physical_assertion':counts,
         'material_gate':False,'adopted':False,'no_model_calls':True}
    (H/'physics_mlp_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
