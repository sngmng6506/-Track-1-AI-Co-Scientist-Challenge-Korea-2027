"""Fixed candidate conditional risk under externally hypothetical leak multipliers."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'logic_supported_search'),str(HERE.parent/'logic_risk_engine')]
from search import O,H,c,KEYS,SEEDS,CAPS,OLD_TARGET,nodes
from engine import cache,risks_cached
FACTORS=(1.,1.05,1.10,1.1342,1.20)
LIMITS={'raw':.01,'stress':OLD_TARGET}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load():
    path=HERE.parent/'logic_priority_candidate/private_frozen_candidate.npz'
    lock=HERE/'PRIVATE_INPUT.sha256'
    if not lock.exists():raise RuntimeError('candidate lock must be written once before evaluation')
    h,f=lock.read_text().strip().split(maxsplit=1)
    assert (HERE/f).resolve()==path.resolve() and sha(path)==h
    with np.load(path,allow_pickle=False) as z:
        assert {'x','Vth0','keys'}<=set(z.files),'unexpected frozen candidate schema'
        x=np.array(z['x'],float).reshape(-1,len(KEYS));v=np.array(z['Vth0'],float).reshape(-1)
        assert list(z['keys'])==KEYS and x.shape==(1,len(KEYS)) and v.shape==(1,)
    bounds=np.array([c.BOUNDS['W' if k in ('Wn','Wp') else k] for k in KEYS])
    assert np.isfinite(x).all() and np.isfinite(v).all() and ((x>=bounds[:,0])&(x<=bounds[:,1])).all()
    assert c.BOUNDS['Vth0'][0]<=v[0]<=c.BOUNDS['Vth0'][1]
    assert c.process_ok({k:x[:,i] for i,k in enumerate(KEYS) if k not in ('Wn','Wp')}).all()
    return x,v,h
def main():
    x,v,digest=load()
    caps={k:[CAPS[k]/f for f in FACTORS] for k in LIMITS}
    rows={};maxdiff=0.
    for name,m in [('offset_RBF',O.fit_model('kit_area')),('B_RBF',H.fit_model('kit_area'))]:
        rows[name]={}
        for seed in SEEDS:
            z=nodes(12,seed);data=cache(m,x,v,z);rec={}
            for k,cs in caps.items():
                a=[];b=[]
                for cap in cs:
                    a.append(float(risks_cached(data,cap,fast=True)[0]))
                    b.append(float(risks_cached(data,cap,fast=False)[0]))
                assert np.isfinite(a).all() and np.all(np.diff(a)>=-1e-14) and np.all((np.array(a)>=0)&(np.array(a)<=1))
                diff=float(np.max(abs(np.array(a)-np.array(b))));maxdiff=max(maxdiff,diff);assert diff<1e-12
                passes=[bool(q<=LIMITS[k]) for q in a]
                rec[k]={'risk':a,'passes':passes,'legacy_fast_max_abs_diff':diff}
            rows[name][str(seed)]=rec
            print(name,seed,'old tape scenario parity PASS',flush=True)
    out={'scope':'One frozen fixed candidate; hypothetical positive multiplicative leakage scenarios under learned conditional law only, original tape and cap guard unchanged. No calibration, actual score or true risk assurance.',
         'factors':FACTORS,'seed_nodes':4096,'seeds':SEEDS,'original_caps_nA':{k:CAPS[k]*1e9 for k in LIMITS},
         'original_probability_limits':LIMITS,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'frozen_input_sha256':digest,
         'max_legacy_fast_abs_diff':maxdiff,'models':rows,'aggregate':{}}
    for k in LIMITS:
        A=np.array([q[k]['risk'] for m in rows.values() for q in m.values()])
        passall=(A<=LIMITS[k]).all(0)
        out['aggregate'][k]={'mean_probability':A.mean(0).tolist(),'min_probability':A.min(0).tolist(),'max_probability':A.max(0).tolist(),
                            'passing_model_seed_count':(A<=LIMITS[k]).sum(0).tolist(),'all_model_seed_pass':passall.tolist(),
                            'largest_tested_factor_all_pass':max([f for f,p in zip(FACTORS,passall) if p],default=None)}
    payload=json.dumps(out,indent=2,allow_nan=False)+'\n';assert len(payload.encode())<20000
    (HERE/'public_compact.json').write_text(payload)
    print(json.dumps(out['aggregate'],indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
