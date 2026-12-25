"""Same fixed selected geometry, raw-cap point-estimate diagnostic only."""
from pathlib import Path
import hashlib,json,numpy as np
P=Path(__file__).resolve().parent/'local_speed_descent.py'
source=P.read_text()
sink="(P.parent/'local_direction'/'local_descent_aggregate.json').write_text(json.dumps(results,allow_nan=False,indent=2))"
assert source.strip().endswith(sink) and source.count(sink)==1
source=source[:source.rindex(sink)]
g={'__file__':str(P),'__name__':'same_fixed_pair'}
exec(compile(source,str(P),'exec'),g)
assert g['results']['status']=='COMPLETE' and g['results']['selected_count']==1
prior=json.loads((P.parent.parent/'local_direction'/'local_descent_aggregate.json').read_text())
old=prior['exact_finalists'][0];new=g['results']['exact_finalists'][0]
assert new['class']==old['class']=='B' and new['step']==old['step']==.06
for k in ['exact_risk_base','exact_risk_proposal','exact_delay_ps']:
    assert np.allclose(new[k],old[k],rtol=1e-10,atol=1e-12),(k,'fingerprint mismatch')
assert new['support_pass'] and new['speed_pass'] and old['support_pass'] and old['speed_pass']
ns=g['ns'];c=g['c'];risk=g['risk'];bx=g['bx'];bv=g['bv'];assert bx.shape==(2,len(g['keys'])) and bv.shape==(2,) and ns['leakcap']==3e-9/1.35
ns['leakcap']=3e-9
try:vals=np.stack([risk(bx,bv,ns['q1024']),risk(bx,bv,ns['norm_sob'](12,271208))])
finally:ns['leakcap']=3e-9/1.35
i=int(g['ii'][0]);grad=g['grad'][i];valid=g['ok'][i];keys=g['keys']
change=np.sign(bx[1]-bx[0]);directions={name:('increase' if s>0 else 'decrease' if s<0 else 'unchanged') for name,s in zip(keys,change)}
ranked=[keys[j] for j in np.argsort(-np.abs(grad),kind='stable') if valid[j]]
model=g['adapter'];cn=model(ns['shape_dict'](bx,bv,'Wn',False),'n');cp=model(ns['shape_dict'](bx,bv,'Wp',False),'p');metrics=c.logic_metrics(cn,cp)
def rr(a):return float(a[1]/a[0])
def transistor_diag(q):
    return {'nominal_Ioff_ratio':rr(c.ids(q,0.,c.VDD)), 'nominal_Ieff_ratio':rr(.5*(c.ids(q,c.VDD,c.VDD/2)+c.ids(q,c.VDD/2,c.VDD))), 'dibl_ratio':rr(q['dibl']), 'ideality_ratio':rr(q['n']), 'drive_K_ratio':rr(q['K']), 'Rseries_ratio':rr(q['Rs']),'Vtsat_delta_sign':str(np.sign(np.diff(q['Vt0']-q['dibl']*c.VDD))[0])}
out={'status':'COMPLETE','local_source_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'frozen_stressed_fingerprint':'matched','class':'B','leakcap_A':3e-9,'point_threshold':.01,'independent_Q1024_and_Q4096':{'base':vals[:,0].tolist(),'proposal':vals[:,1].tolist(),'base_leq_1pct':(vals[:,0]<=.01).tolist(),'proposal_leq_1pct':(vals[:,1]<=.01).tolist(),'relative_improvement':(1-vals[:,1]/vals[:,0]).tolist()},'directions_only':directions,'abs_normalized_gradient_rank':ranked,'Vth0_restore_direction':('increase' if bv[1]>bv[0] else 'decrease' if bv[1]<bv[0] else 'unchanged'),'nominal_pair_ratio':{'n':transistor_diag(cn),'p':transistor_diag(cp),'load_C_ratio':rr(metrics['cl']),'tpd_ratio':rr(metrics['tpd']),'leak_ratio':rr(metrics['leak'])}}
print('RAW_CAP_AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
(P.parent.parent/'local_direction'/'local_raw_cap_aggregate.json').write_text(json.dumps(out,allow_nan=False,indent=2))
