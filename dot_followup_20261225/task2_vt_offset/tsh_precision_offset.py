"""Independent arithmetic precision check of the unchanged Tsh iso-leak boundary."""
import os,sys,json,hashlib
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'latent_kernel'),str(ROOT/'task1_vt_offset')]
from task2_tsh_precision import run
from offset_circuit_model import OffsetCircuitModel
if __name__=='__main__':
    d={'scope':'Independent precision diagnostic of same predicted own-reference leakage; no root clipping, actual circuit truth or selection.',
       'offset_RBF':run(OffsetCircuitModel()),
       'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'latent_kernel/task2_tsh_precision.py',ROOT/'task1_vt_offset/offset_circuit_model.py')}}
    (HERE/'precision_aggregate.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(json.dumps(d,indent=2,allow_nan=False))
