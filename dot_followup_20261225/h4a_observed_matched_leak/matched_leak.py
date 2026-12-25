"""Retrospective observed near-leak matched secants; no fit, no candidate output."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO
from mbcfet_kit.compact import BOUNDS,SPEC,process_ok,VDD,VD_GRID
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(v):
    a=np.asarray(v,float)
    return None if len(a)==0 else dict(min=float(a.min()),median=float(np.median(a)),mean=float(a.mean()),max=float(a.max()))
def edge_prepare(d,s):
    k=s['knob'];step=s['step'];j=GEO.index(k);v=GEO.index('Vth0')
    x=d[GEO].to_numpy(float);bounds=np.asarray([BOUNDS[k] for k in GEO])
    z=(x-bounds[:,0])/(bounds[:,1]-bounds[:,0]);legal=process_ok({k:d[k].to_numpy() for k in GEO})&np.all((x>=bounds[:,0])&(x<=bounds[:,1]),axis=1)
    a,b=np.triu_indices(len(d),1);pos=(z[b,j]-z[a,j])*np.sign(step)>0
    aa=np.where(pos,a,b);bb=np.where(pos,b,a)
    delta=z[bb]-z[aa];dist=np.linalg.norm(np.delete(delta,[j,v],axis=1),axis=1);mx=np.max(abs(np.delete(delta,[j,v],axis=1)),axis=1)
    dtarget=(x[bb,j]-x[aa,j])/step
    ok=legal[aa]&legal[bb]&(dtarget>=.5)&(dtarget<=1.5)&(mx<=.15)&(dist<=.25)&(dist<=abs(delta[:,j]))
    a,b=aa[ok],bb[ok];dd=dist[ok];de=abs(dtarget[ok]-1)
    order=np.lexsort((b,a,de,dd));return a[order],b[order],dd[order]
def summarize(d,a,b,dist,lim):
    lo=d['logId_vd0.65_vg0.00'].to_numpy();match=abs(lo[b]-lo[a])<=lim
    ai,bi,di=a[match],b[match],dist[match];used=set();L=[];R=[];D=[]
    for i,j,u in zip(ai,bi,di):
        if i not in used and j not in used:used.update((i,j));L.append(i);R.append(j);D.append(u)
    L=np.asarray(L,int);R=np.asarray(R,int)
    lowcols=[k for k in d if k.startswith('Id_vg0.325_vd')]
    highcols=[k for k in d if k.startswith('Id_vg0.65_vd')]
    capcols=[k for k in d if k.startswith('Cgg_vd0_vg')]
    low=d[lowcols].to_numpy()[:,-1];h=d[highcols].to_numpy();jj=np.searchsorted(VD_GRID,VDD/2);h=(h[:,jj-1]+h[:,jj])/2
    C=d[capcols].to_numpy();load=(1.5*C[:,-1]+1.9*C[:,0])/.85+.15e-18*(d.W.to_numpy()+10)
    assert (low>0).all() and (h>0).all() and (load>0).all()
    a={'low':low,'high':h,'eff':(low+h)/2,'low_over_high':low/h,'load':load}
    vals={k:np.log10(v[R]/v[L]) for k,v in a.items()};vals['leak']=lo[R]-lo[L]
    out={'input_edges':int(len(match)),'observed_near_leak_edges':int(match.sum()),'disjoint_pairs':len(L),'nuisance_L2':stats(D),'Vth0_delta_mV':stats(1000*(d.Vth0.to_numpy()[R]-d.Vth0.to_numpy()[L])),'dirs':{}}
    for sign,label in [(1,'forward'),(-1,'reverse')]:
        dd={k:sign*v for k,v in vals.items()};counts=((dd['low']>0)&(dd['load']<=0)&(dd['leak']<=0)).sum()
        gain=100*(10**dd['low']-1);cap=100*(10**dd['load']-1)
        out['dirs'][label]={'dlog':{k:stats(v) for k,v in dd.items()},'low_gain_pct':stats(gain),'load_delta_pct':stats(cap),'joint_sign_count':int(counts),'practical_gate':bool(len(L)>=10 and np.median(gain)>=10 and np.median(cap)<=0 and counts/len(L)>=.7)}
    return out
def main():
    data={};frozen={};ha=hashlib.sha256()
    for pol in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv',usecols=['design_id']+GEO).sort_values('design_id').reset_index(drop=True)
        assert len(d)==1200 and d.design_id.is_unique and not d[GEO].duplicated().any()
        data[pol]=d;frozen[pol]={}
        for s in SPEC['knob_steps']:
            a,b,ds=edge_prepare(d,s);ha.update(np.column_stack((a,b)).astype('<i8').tobytes());frozen[pol][s['knob']]=(a,b,ds)
    sig=ha.hexdigest();p=HERE/'PAIR_LOCK.sha256'
    if p.exists():assert p.read_text().strip()==sig
    else:p.write_text(sig+'\n')
    print('FROZEN_INPUT_EDGE_HASH',sig,flush=True)
    out={}
    for pol in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{pol}.csv').sort_values('design_id').reset_index(drop=True);assert d[data[pol].columns].equals(data[pol])
        out[pol]={}
        for k,(a,b,ds) in frozen[pol].items():
            out[pol][k]={str(l):summarize(d,a,b,ds,l) for l in (.025,.01)}
            print(pol,k,[(l,q['disjoint_pairs']) for l,q in out[pol][k].items()],flush=True)
    joint={}
    for l in ('0.025','0.01'):
        joint[l]={k:[direction for direction in ('forward','reverse') if all(out[p][k][l]['dirs'][direction]['practical_gate'] for p in 'np')] for k in out['n']}
    r={'scope':'provided nominal train observations; retrospectively leakage-matched geometry-confounded secants, no fit, actual iso-leak/circuit/p99 truth or new candidate','edge_hash':sig,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'groups':out,'joint_practical_gates':joint}
    (HERE/'public_summary.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(joint,flush=True)
if __name__=='__main__':main()
