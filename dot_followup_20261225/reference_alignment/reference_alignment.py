"""Frozen six/five scenario sensitivity, not calibration or new candidates."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import sys, hashlib, json, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
P=HERE.parent/'practical'; H=HERE.parent/'latent_proposal_q4096'; O=HERE.parent/'task1_vt_offset'
sys.path[:0]=[str(H),str(P),str(O)]
import replay_q4096 as replay
from offset_circuit_model import fit_model as fit_offset
FACTOR=3/2.645
CAPS={'raw':3e-9,'diagnostic':2.645e-9,'stress':3e-9/1.35}
DELTA=.001090908
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(x,label):
    if not bool(x):raise ValueError(label)
def exact(x,y,label):
    need(np.allclose(x,y,rtol=1e-10,atol=1e-12),'prior '+label+' fingerprint')
def metrics(a,m,lim):
    return {'mean':float(a.mean()),'min':float(a.min()),'max':float(a.max()),
            'prob_pass':int((a<=lim).sum()),'joint_pass':int(((a<=lim)&m).sum())}
def eval_panel(ns,model,x,v,classes,prior,kind):
    ns['model']=model
    slim=np.array([.75 if cls=='A' else .35 for cls in classes])
    dlim=np.array([6.60 if cls=='A' else 6.85 for cls in classes])
    start=time.monotonic();sup=ns['support'](x);D=ns['delay'](x,v);g=(sup<=slim)&(D<=dlim)
    nodes={'q1024':ns['q1024'],'q4096':ns['norm_sob'](12,271208)};records={}
    out={'count':len(x),'speed_pass':int((D<=dlim).sum()),'support_pass':int((sup<=slim).sum()),
         'speed_support_joint':int(g.sum()),'by_resolution':{},'both_resolutions':{}}
    need(out['speed_pass']==prior['speed_pass'] and out['support_pass']==prior['support_pass'],'prior speed/support pass count')
    if kind=='five':exact([D.min(),D.max()],prior['speed_range_ps'],'five speed extrema')
    for name,Z in nodes.items():
        risk={}
        for tag,cap in CAPS.items():
            ns['leakcap']=cap
            try:risk[tag]=ns['risk'](x,v,Z)
            finally:ns['leakcap']=CAPS['stress']
            need(np.isfinite(risk[tag]).all(),'nonfinite '+tag)
        need((risk['raw']<=risk['diagnostic']+1e-15).all() and (risk['diagnostic']<=risk['stress']+1e-15).all(),'risk monotonic')
        records[name]=risk
        raw=risk['raw'];diag=risk['diagnostic'];stress=risk['stress']
        r=metrics(raw,g,.01);q=metrics(diag,g,.01);s=metrics(stress,g,DELTA)
        out['by_resolution'][name]={'raw':r,'diagnostic':q,'unchanged_stress':s,
            'raw_pass_lost':int(((raw<=.01)&(diag>.01)).sum()),
            'raw_joint_pass_lost':int(((raw<=.01)&(diag>.01)&g).sum()),
            'mean_risk_increase_percentage_points':float((diag-raw).mean()*100)}
        if kind=='six':
            i=0 if name=='q1024' else 1
            need(r['prob_pass']==prior['risk']['raw']['pass_by_resolution'][i],'six raw pass')
            need(s['prob_pass']==prior['risk']['stressed']['pass_by_resolution'][i],'six stress pass')
            if name=='q4096':
                exact([raw.min(),raw.max()],[prior['risk']['raw']['minimum_q4096'],prior['risk']['raw']['maximum_q4096']],'six raw')
                exact([stress.min(),stress.max()],[prior['risk']['stressed']['minimum_q4096'],prior['risk']['stressed']['maximum_q4096']],'six stressed')
        else:
            old=prior[name]
            need((r['prob_pass'],s['prob_pass'],r['joint_pass'],s['joint_pass'])==(old['raw_leq_1pct'],old['stress_leq_target'],old['raw_speed_support_joint'],old['strict_joint']),'five prior counts')
            exact([raw.mean(),raw.min()/.01,raw.max()/.01],[old['raw_mean'],old['min_raw_over_1pct'],old['max_raw_over_1pct']],'five raw')
            exact([stress.mean(),stress.min()/DELTA,stress.max()/DELTA],[old['stress_mean'],old['min_stress_over_target'],old['max_stress_over_target']],'five stress')
    for tag,limit in [('raw',.01),('diagnostic',.01),('stress',DELTA)]:
        m=np.logical_and.reduce([records[n][tag]<=limit for n in nodes])
        out['both_resolutions'][tag]={'prob_pass':int(m.sum()),'joint_pass':int((m&g).sum())}
        if kind=='six' and tag!='diagnostic':
            z=prior['risk']['stressed' if tag=='stress' else 'raw']
            need((int(m.sum()),int((m&g).sum()))==(z['both_pass'],z['both_pass_speed_support']),'six both counts')
    oldm=np.logical_and.reduce([records[n]['raw']<=.01 for n in nodes]);newm=np.logical_and.reduce([records[n]['diagnostic']<=.01 for n in nodes])
    out['both_resolutions']['raw_pass_lost']=int((oldm&~newm).sum())
    out['both_resolutions']['raw_joint_pass_lost']=int((oldm&~newm&g).sum())
    out['wall_s']=time.monotonic()-start
    return out
def main():
    t0=time.monotonic()
    old5=json.loads((HERE.parent/'offset_proposal_q4096'/'aggregate.json').read_text())
    old6=json.loads((HERE.parent/'vt_offset_transfer'/'six_aggregate.json').read_text())
    need(old5['status']=='HOLD_NO_ADOPTION' and old5['points']==5 and old6['status']=='COMPLETE','prior status')
    need(sha(P/'conditional_logic.py')=='579d97ffb69cef0bfb26b225dc0235201dd781e00b55a7274517a027dc225286','conditional solver hash')
    need(sha(O/'offset_circuit_model.py')==old5['sha256']['offset_circuit_model.py'],'offset adapter hash')
    need(sha(H/'replay_q4096.py')==old5['sha256']['replay_q4096.py'],'prior five reconstruction hash')
    # Existing reconstruction only up to earlier frozen fingerprint checks,
    # no new proposal generation beyond replay of identical locked prefix.
    q,_=replay.reconstruct();ns=q['ns'];c=ns['c'];keys=ns['keys'];bounds=ns['bounds']
    shape=ns['qmc'].scale(ns['qmc'].Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1])
    shape=shape[c.process_ok({k:shape[:,i]for i,k in enumerate(keys)if k not in ('Wn','Wp')})];need(len(shape)==125,'locked geometry count')
    pts=json.loads((HERE.parent/'rare'/'private_points.json').read_text());need(len(pts)==6,'six frozen bases')
    x6=np.vstack([shape[p['index']]for p in pts]);v6=np.array([p['Vth0']for p in pts]);cls6=[p['class']for p in pts]
    need(len(q['x'])==5 and len(q['v'])==5,'five frozen proposals')
    model=fit_offset('kit_area')
    out={'scope':'fixed scenario only, NOT a calibration, actual bias estimate, score or safety guarantee',
         'factor':FACTOR,'caps_nA':{k:v*1e9 for k,v in CAPS.items()},'raw_and_diagnostic_probability_cap':.01,'unchanged_stress_probability_cap':DELTA,
         'prior_unchanged_fingerprints':'all aggregate and reconstruction checks matched',
         'six':eval_panel(ns,model,x6,v6,cls6,old6['summary']['offset'],'six'),
         'five':eval_panel(ns,model,q['x'],q['v'],q['classes'],old5['offset'],'five')}
    out['status']='COMPLETE_NO_ADOPTION';out['wall_s']=time.monotonic()-t0
    out['sha256']={p.name:sha(p)for p in [HERE/'LOCK.md',Path(__file__),P/'conditional_logic.py',O/'offset_circuit_model.py',H/'replay_q4096.py']}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
