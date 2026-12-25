"""Input-only WAC coverage audit for 15 frozen official contexts."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO
from mbcfet_kit.compact import SPEC

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loo(x):
    d=cdist(x,x);np.fill_diagonal(d,np.inf)
    return np.min(d,axis=1)
def local(depth,d,r):
    mask=d<=r;D=depth[mask];w=np.maximum(0,1-(d[mask]/r)**2)
    bins=np.histogram(D,bins=np.linspace(0,1,6))[0]
    return dict(neighbors=int(mask.sum()),depth_bin_counts=bins.tolist(),depth_span=float(np.ptp(D)) if len(D) else None,
                ess=float(w.sum()**2/np.dot(w,w)) if np.dot(w,w)>0 else 0.,
                all_five=bool(np.all(bins>0)),atleast2_all5=bool(np.all(bins>=2)))
def main():
    box=np.array([SPEC['bounds'][k]for k in GEO]);scale=box[:,1]-box[:,0]
    assert np.all(scale>0)
    ref=SPEC['reference_device'];contexts=[];labels=[]
    for i,c in enumerate(SPEC['wac_cases']):
        for j,W in enumerate(SPEC['wac_widths_nm']):
            d={**ref,'ksp':c['ksp'],'Tsp':c['Tsp'],'W':W}
            x=np.array([d[k] for k in GEO]);assert np.all((box[:,0]<=x)&(x<=box[:,1]))
            contexts.append(x);labels.append((i+1,j+1))
    C=(np.stack(contexts)-box[:,0])/scale
    req=np.linspace(0,1,21)
    out={};cal={}
    for p in 'np':
        path=KIT/'data'/f'wac_train_{p}.csv'
        # Read only design inputs: no responses are ever parsed.
        data=pd.read_csv(path,usecols=[*GEO,'wac'])
        assert len(data)==800
        a=data[GEO].to_numpy();depth=data.wac.to_numpy()
        assert np.isfinite(a).all() and np.isfinite(depth).all() and np.all((depth>=0)&(depth<=1))
        X=(a-box[:,0])/scale;J=np.column_stack([X,depth])
        q=np.quantile(loo(X),[.5,.9]);jq=np.quantile(loo(J),[.5,.9])
        assert q[1]>0
        groups=data.groupby(GEO,dropna=False).wac.agg(['size','nunique'])
        cal[p]={'rows':len(data),'distinct_geometry_contexts':len(groups),'repeated_geometry_contexts':int((groups['size']>1).sum()),
                'multi_depth_geometry_contexts':int((groups['nunique']>1).sum()),'loo_context_q50':float(q[0]),'loo_context_q90':float(q[1]),
                'loo_joint_q50':float(jq[0]),'loo_joint_q90':float(jq[1]),'depth_extent_interior':bool(depth.min()>0 and depth.max()<1)}
        D=cdist(C,X);rows=[]
        for i,(case,width) in enumerate(labels):
            v=C[i];d=D[i];sorted_d=np.sort(d)
            # Check original units for empirical min/max.
            a0=contexts[i];outside=(a0<a.min(0))|(a0>a.max(0))
            Q=np.column_stack([np.repeat(v[None,:],len(req),axis=0),req])
            joints=cdist(Q,J).min(1)
            rr={tag:local(depth,d,r0) for tag,r0 in [('.25',.25),('.5',.5),('loo_q90',float(q[1]))]}
            rows.append(dict(case_ordinal=case,width_ordinal=width,exact_geometry=int((d==0).sum()),nearest_context=float(sorted_d[0]),
                tenth_context=float(sorted_d[9]),context_nearest_over_loo_q90=float(sorted_d[0]/q[1]),outside_empirical_axes=[k for k,u in zip(GEO,outside)if u],
                local=rr,joint_depth_grid={'inside_loo_q90_nodes':int((joints<=jq[1]).sum()),'all_21_inside':bool((joints<=jq[1]).all()),
                    'endpoint_inside':int((joints[[0,-1]]<=jq[1]).sum()),'median_nearest':float(np.median(joints)),'max_nearest':float(joints.max()),
                    'max_over_loo_q90':float(joints.max()/jq[1])}))
        out[p]=rows
    summary={}
    for p,rows in out.items():
        s={'contexts':len(rows),'exact_contexts':sum(x['exact_geometry']>0 for x in rows),
           'outside_empirical_box':sum(bool(x['outside_empirical_axes'])for x in rows),
           'nearest_beyond_loo_q90':sum(x['context_nearest_over_loo_q90']>1 for x in rows),
           'inside_loo_q90_joint_nodes':sum(x['joint_depth_grid']['inside_loo_q90_nodes'] for x in rows),
           'joint_all_21_inside_contexts':sum(x['joint_depth_grid']['all_21_inside']for x in rows),
           'joint_endpoint_inside_count':sum(x['joint_depth_grid']['endpoint_inside']for x in rows),
           'nearest_context_range':[min(x['nearest_context']for x in rows),max(x['nearest_context']for x in rows)],
           'tenth_context_range':[min(x['tenth_context']for x in rows),max(x['tenth_context']for x in rows)]}
        s['radii']={}
        for tag in ('.25','.5','loo_q90'):
            rrs=[x['local'][tag]for x in rows]
            s['radii'][tag]={'no_neighbors_contexts':sum(q['neighbors']==0 for q in rrs),
                           'neighbor_count_range':[min(q['neighbors']for q in rrs),max(q['neighbors']for q in rrs)],
                           'all_5_depth_bins_contexts':sum(q['all_five']for q in rrs),
                           'all_bins_atleast2_contexts':sum(q['atleast2_all5']for q in rrs),
                           'ess_median':float(np.median([q['ess']for q in rrs])),'ess_max':max(q['ess']for q in rrs)}
        summary[p]=s
    both={tag:sum(a['local'][tag]['all_five']and b['local'][tag]['all_five']for a,b in zip(out['n'],out['p']))for tag in ('.25','.5','loo_q90')}
    summary['both_pol_all_five']=both
    data={'status':'COMPLETE','input_only':True,'official_contexts':15,'grid_depth_nodes_per_context':21,
          'calibration':cal,'contexts_ordinal':out,'aggregate':summary,'baseline_mock_task6_score':0,
          'official_zero_score_mean_regret_fraction':.003,'no_actual_regret_estimated':True,
          'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'wac_support_aggregate.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps(data,allow_nan=False),flush=True)
if __name__=='__main__':main()
