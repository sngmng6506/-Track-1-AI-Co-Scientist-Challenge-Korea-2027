"""Fixed six-point numerical sensitivity to scrambled Sobol integration."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import hashlib,json,sys,time,types
import numpy as np
HERE=Path(__file__).resolve().parent
P=HERE.parent/"practical"
H=HERE.parent/"latent_kernel"
sys.path[:0]=[str(H),str(P)]
import hybrid_circuit_model as hm
from fast_intrinsic_inverse import intrinsic_inverse

def main():
    model=hm.fit_model("kit_area")
    src=P/"conditional_logic.py"
    original=sys.modules.get("circuit_model")
    shim=types.ModuleType("circuit_model")
    shim.fit_model=lambda mode:model
    sys.modules["circuit_model"]=shim
    ns={"__file__":str(src),"__name__":"fixed_replay"}
    try: exec(compile(src.read_bytes(),str(src),"exec"),ns)
    finally:
        if original is None: sys.modules.pop("circuit_model",None)
        else: sys.modules["circuit_model"]=original
    points=json.loads((HERE.parent/"rare"/"private_points.json").read_text())
    assert len(points)==6
    keys=ns["keys"]; c=ns["c"]; bounds=ns["bounds"]
    shape=ns["qmc"].scale(ns["qmc"].Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1])
    shape=shape[c.process_ok({k:shape[:,i] for i,k in enumerate(keys) if k not in ("Wn","Wp")})]
    assert len(shape)==125
    x=np.vstack([shape[p["index"]] for p in points]); v=np.array([p["Vth0"] for p in points])
    result={"scope":"fixed six bases, model-conditional numerical integration only", "seeds":list(range(271220,271228)),
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"lock_sha256":hashlib.sha256((HERE/"LOCK.md").read_bytes()).hexdigest(),"metrics":{}}
    t=time.monotonic();old=hm.b.invert_cp
    try:
        for tag,cap,threshold in [("raw",3e-9,.01),("stressed",3e-9/1.35,.001090908)]:
            ns["leakcap"]=cap
            legacy=np.array([ns["risk"](x,v,ns["norm_sob"](12,271208))])[0] # original exact reference
            hm.b.invert_cp=intrinsic_inverse
            arr=[]
            for seed in result["seeds"]:
                z=ns["norm_sob"](12,seed)
                arr.append([ns["risk"](x,v,z[:1024]),ns["risk"](x,v,z)])
            R=np.array(arr); assert R.shape==(8,2,6) and np.isfinite(R).all()
            threshold_diff=R-threshold
            result["metrics"][tag]=dict(threshold=threshold,legacy_pass=int((legacy<=threshold).sum()),
                per_seed_q1024_pass_count=(R[:,0]<=threshold).sum(1).tolist(),
                per_seed_q4096_pass_count=(R[:,1]<=threshold).sum(1).tolist(),
                maximum_per_point_q1024_range=float(np.ptp(R[:,0],axis=0).max()),
                maximum_per_point_q4096_range=float(np.ptp(R[:,1],axis=0).max()),
                maximum_nested_resolution_abs_error=float(np.abs(R[:,0]-R[:,1]).max()),
                maximum_q4096_abs_difference_vs_legacy=float(np.abs(R[:,1]-legacy).max()),
                points_with_q4096_threshold_disagreement=int(np.any((R[:,1]<=threshold)!=(legacy<=threshold),axis=0).sum()),
                points_with_q1024_threshold_disagreement=int(np.any((R[:,0]<=threshold)!=(legacy<=threshold),axis=0).sum()),
                minimum_abs_threshold_margin_q4096=float(np.abs(threshold_diff[:,1]).min()),
                minimum_abs_threshold_margin_legacy=float(np.abs(legacy-threshold).min()))
            hm.b.invert_cp=old
    finally: hm.b.invert_cp=old
    result["wall_s"]=time.monotonic()-t
    (HERE/"aggregate.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=="__main__":main()
