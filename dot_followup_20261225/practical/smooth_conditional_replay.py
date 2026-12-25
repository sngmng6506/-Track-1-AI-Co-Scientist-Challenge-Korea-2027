"""Replay immutable conditional risk solver using smooth nominal adapter.
Run under external 240-second cap after bracket-only PASS. No output overwrite.
"""
import sys,time,types,hashlib,json
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
from smooth_leakage_circuit_model import fit_model
t0=time.monotonic();adapter=fit_model('kit_area');print('FIT_READY_SECONDS',time.monotonic()-t0,flush=True)
shim=types.ModuleType('circuit_model');shim.fit_model=lambda mode:adapter;sys.modules['circuit_model']=shim
src=(P/'conditional_logic.py').read_bytes();print('FROZEN_SOLVER_SHA256',hashlib.sha256(src).hexdigest(),flush=True)
print('ADAPTER_SHA256',hashlib.sha256((P/'smooth_leakage_circuit_model.py').read_bytes()).hexdigest(),flush=True)
ns={'__name__':'replay','__file__':str(P/'conditional_logic.py')};exec(compile(src,str(P/'conditional_logic.py'),'exec'),ns)
class Sink:
 def __truediv__(self,key):return self
 def write_text(self,content):json.loads(content);return len(content)
ns['HERE']=Sink()
orig=ns['risk'];cnt=0
def logged(x,V,Z):
 global cnt
 ts=time.monotonic();out=orig(x,V,Z);cnt+=1
 print('RISK_COMPLETE',cnt,'shapes',len(x),'nodes',len(Z),'seconds',round(time.monotonic()-ts,3),'wall',round(time.monotonic()-t0,3),flush=True)
 return out
ns['risk']=logged
try:ns['main']()
except Exception as e:
 print('HOLD_INVALID_OR_RUNTIME_ERROR',str(e),'risk_calls_complete',cnt,flush=True);raise
