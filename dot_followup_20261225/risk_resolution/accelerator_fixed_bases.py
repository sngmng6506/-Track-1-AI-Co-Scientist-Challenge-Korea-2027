"""Exact vs intrinsic inverse at the same six fixed bases; no search."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import sys,time,types,json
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
    shim=types.ModuleType("circuit_model");shim.fit_model=lambda mode:model
    sys.modules["circuit_model"]=shim
    ns={"__file__":str(src),"__name__":"fixed_replay"}
    try: exec(compile(src.read_bytes(),str(src),"exec"),ns)
    finally:
        if original is None: sys.modules.pop("circuit_model",None)
        else: sys.modules["circuit_model"]=original
    points=json.loads((HERE.parent/"rare"/"private_points.json").read_text());assert len(points)==6
    keys=ns["keys"];c=ns["c"];bounds=ns["bounds"]
    shape=ns["qmc"].scale(ns["qmc"].Sobol(len(keys),scramble=True,seed=271204).random_base2(7),bounds[:,0],bounds[:,1])
    shape=shape[c.process_ok({k:shape[:,i] for i,k in enumerate(keys) if k not in ("Wn","Wp")})];assert len(shape)==125
    x=np.vstack([shape[p["index"]] for p in points]);v=np.array([p["Vth0"] for p in points]);cls=np.array([p["class"] for p in points])
    slim=np.where(cls=="A",.75,.35);dlim=np.where(cls=="A",6.60,6.85);support=ns["support"](x)
    assert (support<=slim).all()
    exact=hm.b.invert_cp
    q4096=ns["norm_sob"](12,271208)
    results={}
    try:
        for mode,inv in [("exact",exact),("fast",intrinsic_inverse)]:
            dg={"inverse_calls":0,"inverse_rows":0,"max_log_closure":0.}
            def wrapped(cp,y):
                vt,e=inv(cp,y);dg["inverse_calls"]+=1;dg["inverse_rows"]+=len(y);dg["max_log_closure"]=max(dg["max_log_closure"],float(e));return vt,e
            hm.b.invert_cp=wrapped;ns["model"]=model;ts=time.perf_counter();D=ns["delay"](x,v)
            rec={"D":D,"timing":{"delay":time.perf_counter()-ts},"risk":{}}
            for cap,C in [("stressed",3e-9/1.35),("raw",3e-9)]:
                ns["leakcap"]=C;R=[]
                for m,Z in [(1024,ns["q1024"]),(4096,q4096)]:
                    t=time.perf_counter();R.append(ns["risk"](x,v,Z));rec["timing"][cap+str(m)]=time.perf_counter()-t
                rec["risk"][cap]=np.stack(R)
            rec["timing"]["all"]=time.perf_counter()-ts;rec["diag"]=dg;results[mode]=rec
    finally: hm.b.invert_cp=exact;ns["leakcap"]=3e-9/1.35
    a,z=results["exact"],results["fast"];da,dz=a["D"],z["D"];err=np.abs(da-dz)
    out={"rows":len(x),"support_pass":int((support<=slim).sum()),"timing":{k:v["timing"] for k,v in results.items()},"speedup":{k:a["timing"][k]/z["timing"][k] for k in a["timing"]},"inversion":{k:v["diag"] for k,v in results.items()},"delay":{"max_abs_ps":float(err.max()),"max_rel":float(np.max(err/da)),"pass_exact":int((da<=dlim).sum()),"pass_fast":int((dz<=dlim).sum()),"mismatch":int(((da<=dlim)!=(dz<=dlim)).sum()),"closest_exact_margin_ps":float(np.abs(da-dlim).min()),"closest_fast_margin_ps":float(np.abs(dz-dlim).min())},"risk":{}}
    for cap,delta in [("stressed",.001090908),("raw",.01)]:
        ar,zr=a["risk"][cap],z["risk"][cap];err=np.abs(ar-zr);m,n=ar<=delta,zr<=delta
        out["risk"][cap]={"max_abs":float(err.max()),"max_rel":float(np.max(err/ar)),"max_abs_by_resolution":err.max(1).tolist(),"closest_exact_margin":float(np.abs(ar-delta).min()),"closest_fast_margin":float(np.abs(zr-delta).min()),"mismatch":int((m!=n).sum()),"pass_exact":m.sum(1).tolist(),"pass_fast":n.sum(1).tolist(),"both_exact_pass":int(m.all(0).sum()),"both_fast_pass":int(n.all(0).sum()),"both_exact_pass_and_speed":int((m.all(0)&(da<=dlim)).sum()),"both_fast_pass_and_speed":int((n.all(0)&(dz<=dlim)).sum())}
    (HERE/"accelerator_bases_aggregate.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":main()
