"""Independent serialized-checkpoint vs full-refit parity on all retained outcomes."""
import json, hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent/'sram_pg_area_tradeoff_20261226'
o=json.loads((R/'public_summary.json').read_text()); modes=o['mode_names']
A=np.zeros((3,3,4,5,3)); X=np.zeros(A.shape[:-1]); ct=np.zeros(A.shape[:-1],int)
for k,j,i,cases in json.loads((D/'PRIVATE_panel.json').read_text()):
    for a,r in enumerate(cases):
        ix=(a,modes.index(k),j,i)
        A[ix]=r['metrics']; X[ix]=r['box']; ct[ix]+=1
assert (ct==1).all()
with np.load(R/'PRIVATE_metrics.npz',allow_pickle=False) as b:
    e=np.abs(A-b['scores']).max((0,1,2,3)); bts=np.array_equal(A,b['scores']); exactexit=np.array_equal(X,b['exit_count'])
assert (e<1e-7).all() and exactexit
cross={}
for g,t in [('raw',[0,0,30]),('strict',[8,8,31])]:
    passes=(A>=t).all(-1)
    cross[g]=passes.all((1,2)).sum(-1).tolist()
    for i,s in enumerate([.025,.0125,0.]):
        assert int(cross[g][i])==o['conditions'][str(s)]['all12_'+g+'_cells']
        for j,m in enumerate(modes):
            re=o['conditions'][str(s)]['modes'][m]
            assert re[g+'_total']==passes[i,j].sum() and re[g+'_all4']==passes[i,j].all(0).sum()
out={'independent_checkpoint_vs_refit':True,'calls':int(ct.sum()),'scalars':A.size,'identical_all_metrics':bts,'maximum_differences_RM_mV_WM_mV_I_uA':e.tolist(),'identical_box_exits':exactexit,'joint_all12_cells':cross}
print(json.dumps(out))
(D/'crosscheck.json').write_text(json.dumps(out,indent=2))
