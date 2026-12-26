"""Infrastructure recovery only: execute the original prelocked experiment.
Persist ordered per-call summary receipts. No change to selectors, seeds,
designs, gates, or objective. Replay after interrupted first run; not a second
independent experiment. PRIVATE checkpoints must never be published.
Run from existing authorized workspace.
"""
import hashlib, importlib.util, json, os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor as RealExecutor
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('racing_original',HERE/'audit.py')
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic(p,obj):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,separators=(',',':'),allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
class CheckpointExecutor:
    def __init__(self,max_workers=4):
        self.ex=RealExecutor(max_workers=min(6,os.cpu_count() or 4))
        self.idx=0
    def __enter__(self):self.ex.__enter__();return self
    def __exit__(self,*a):return self.ex.__exit__(*a)
    def map(self,fn,jobs,chunksize=1):
        j=list(jobs);ks=[key(x) for x in j]
        assert len(set(ks))==len(ks)
        p=HERE/f'PRIVATE_CHECKPOINT_STAGE{self.idx}.json';self.idx+=1
        binding={'source':sha(HERE/'audit.py'),'lock':sha(HERE/'LOCK.md'),'pilot':sha(m.PRIOR/'PRIVATE_PILOT.json'),'holdout':sha(m.PRIOR/'PRIVATE_HOLDOUT.json'),'keys':ks}
        if p.exists():
            cache=json.loads(p.read_text())
            assert cache['binding']==binding and set(cache['results'])<=set(ks)
        else:cache={'binding':binding,'results':{}}
        results=cache['results'];missing=[i for i,k in enumerate(ks) if k not in results]
        print('CHECKPOINT_STAGE',self.idx,'CACHED',len(results),'MISSING',len(missing),flush=True)
        iterator=iter(self.ex.map(fn,[j[i] for i in missing],chunksize=chunksize))
        for i,k in enumerate(ks):
            if k not in results:
                results[k]=next(iterator)
                atomic(p,cache)
            yield results[k]
m.ProcessPoolExecutor=CheckpointExecutor
if __name__=='__main__':m.main()
