"""Fixed 480 SRAM shapes/FD stencil transfer, no new MC or candidate search."""
import sys,copy,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'delivery'),str(HERE.parent/'practical'),str(HERE.parent/'latent_kernel')]
from sram_locked_reconstruction import make_cells,evaluate
from frozen_b_task1 import load_checkpoint
from hybrid_circuit_model import fit_model
from circuit_model import R19_REPORTED
def main():
    d,w,red=make_cells()
    B,_,_=load_checkpoint(HERE.parent/'delivery'/'artifacts'/'frozen_b_checkpoint.npz')
    prev=json.loads((HERE.parent/'delivery'/'artifacts'/'sram_locked_reconstruction.json').read_text())['results']
    agg={};raw={}
    for mode in ('kit_area','r19_reported'):
        m=copy.copy(B);m.avt_mode=mode;m.avt=m.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
        out,arr=evaluate(m,d,w,red)
        expected=prev['B/'+mode]
        assert np.max(np.abs(np.asarray(out['max_wm6_mV_by_area'])-expected['max_wm6_mV_by_area']))<5e-5
        assert out['basic_feasible']==expected['basic_feasible'] and out['paired_feasible']==expected['paired_feasible']
        raw[mode]=arr;agg[mode]={'B':out}
        print('B_PARITY',mode,flush=True)
    H=fit_model('kit_area')
    for mode in ('kit_area','r19_reported'):
        m=copy.copy(H);m.avt_mode=mode;m.avt=m.kit_area.copy() if mode=='kit_area' else R19_REPORTED.copy()
        out,arr=evaluate(m,d,w,red);agg[mode]['B_RBF']=out
        delta={}
        for k,x,y,s in zip(('rm6_mV','wm6_mV','iread_uA','rm_sd_mV','wm_sd_mV'),raw[mode],arr,(1e3,1e3,1e6,1e3,1e3)):
            q=s*(y-x);delta[k]={'mean':float(q.mean()),'mean_abs':float(np.abs(q).mean()),'min':float(q.min()),'max':float(q.max())}
        agg[mode]['delta']=delta
        print('COMPLETE',mode,json.dumps({'B_RBF':out,'delta':delta}),flush=True)
    ans={'scope':'same historical fixed model-proxy width/FD; no new MC, no adoption','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'results':agg}
    (HERE/'sram_hybrid_transfer_aggregate.json').write_text(json.dumps(ans,indent=2,allow_nan=False))
if __name__=='__main__':main()
