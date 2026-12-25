"""Replay six old immutable points under new threshold-offset model."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib,time,types
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent/'practical'
sys.path[:0]=[str(P),str(HERE.parent/'latent_kernel'),str(HERE.parent/'task1_vt_offset')]
import hybrid_circuit_model as hm
import offset_circuit_model as om
def main():
    base=hm.fit_model('kit_area');offset=om.fit_model('kit_area')
    source=P/'conditional_logic.py';assert hashlib.sha256(source.read_bytes()).hexdigest()=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286'
    old=sys.modules.get('circuit_model');shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:base;sys.modules['circuit_model']=shim
    ns={'__name__':'fixed_replay','__file__':str(source)}
    try:exec(compile(source.read_bytes(),str(source),'exec'),ns)
    finally:
        if old is None:sys.modules.pop('circuit_model',None)
        else:sys.modules['circuit_model']=old
    c=ns['c'];keys=ns['keys'];bounds=ns['bounds'];shape=ns['qmc'].scale(ns['qmc'].Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1]);shape=shape[c.process_ok({k:shape[:,i]for i,k in enumerate(keys)if k not in ('Wn','Wp')})];assert len(shape)==125
    pts=json.loads((HERE.parent/'rare'/'private_points.json').read_text());assert len(pts)==6
    x=np.vstack([shape[p['index']]for p in pts]);v=np.array([p['Vth0']for p in pts]);cls=np.array([p['class']for p in pts]);slim=np.where(cls=='A',.75,.35);dlim=np.where(cls=='A',6.60,6.85);sup=ns['support'](x);assert (sup<=slim).all()
    for typ,w in [('n','Wn'),('p','Wp')]:
        d=ns['shape_dict'](x,v,w,False);a=base(d,typ);b=offset(d,typ)
        for k in c.CP_KEYS:
            if k!='Vt0':assert np.allclose(a[k],b[k],rtol=1e-13,atol=0)
    observations={};times={};q4=ns['norm_sob'](12,271208)
    for name,model in [('B_RBF',base),('offset',offset)]:
        ns['model']=model;t=time.monotonic()
        try:
            D=ns['delay'](x,v);risk={}
            for cap,C in [('raw',3e-9),('stressed',3e-9/1.35)]:
                ns['leakcap']=C;risk[cap]=np.stack([ns['risk'](x,v,ns['q1024']),ns['risk'](x,v,q4)])
            observations[name]=(D,risk);times[name]=time.monotonic()-t
        except ValueError as e:
            out={'scope':'fixed six model-conditional diagnostic','status':'HOLD_INVALID','arm':name,'error':str(e)}
            (HERE/'six_aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out);return
    summary={}
    for name,(D,rs)in observations.items():
        summary[name]={'speed_pass':int((D<=dlim).sum()),'support_pass':int((sup<=slim).sum()),'risk':{}}
        for cap,z in rs.items():
            lim=.01 if cap=='raw' else .001090908
            m=z<=lim
            summary[name]['risk'][cap]={'pass_by_resolution':m.sum(1).tolist(),'both_pass':int(m.all(0).sum()),'both_pass_speed_support':int((m.all(0)&(D<=dlim)&(sup<=slim)).sum()),'minimum_q4096':float(z[1].min()),'maximum_q4096':float(z[1].max())}
    a,ar=observations['B_RBF'];z,zr=observations['offset']
    out={'scope':'fixed six prior geometry, model-conditional risk only; no new candidates or actual MC','status':'COMPLETE','summary':summary,
         'paired_delay':{'lower_count':int((z<a).sum()),'mean_delta_ps':float((z-a).mean()),'max_abs_delta_ps':float(abs(z-a).max())},
         'paired_risk':{k:{'lower_q4096':int((zr[k][1]<ar[k][1]).sum()),'mean_q4096_delta':float((zr[k][1]-ar[k][1]).mean()),'max_q4096_abs_delta':float(abs(zr[k][1]-ar[k][1]).max())}for k in ar},'wall_seconds_excluding_fit':times}
    (HERE/'six_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
