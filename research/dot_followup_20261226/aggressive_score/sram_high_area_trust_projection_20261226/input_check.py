"""Freeze largest legal-supported fractional trust projections; input-only eligibility, no model calls."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;P=H.parent
KIT=Path('track1_in/extracted/2_참가자_스타터키트').resolve();R=P/'sram_pg_reserve_policy_20261226';D=P/'sram_pg_intermediate_area_20261226';M=P/'sram_reviewer_mixed_portfolio_20261226';O=P/'sram_pg_provisional_portfolio_20261226'
sys.path.insert(0,str(P/'sram_reserve_export_20261226'));import export_locked_reserve as ex
S=ex.SAVINGS
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(x,m):ex.require(bool(x),m)
def main():
    counts,b=ex.check_locks([P/'sram_nonlinear_mc',D,O,R],P);lock=read(M/'PRIVATE_POLICY_LOCK.json')
    for p,h in lock['private_bindings'].items():check(sha(p)==h,'prior identity mismatch')
    z=np.load(P/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False);geom=z['geometry'].copy();base=z['widths'].copy();z.close()
    ref=read(KIT/'data/spec.json')['reference_sram'];sys.path.insert(0,str(KIT))
    from mbcfet_kit.compact import DEV_KEYS,BOUNDS,CPP,S_SP,sram_area,process_ok
    width=np.repeat(base[None,:,:],len(S),axis=0)
    for a,s in enumerate(S[1:],1):width[a,:,0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*S_SP)*(1-s)-width[a,:,2]-1.5*S_SP
    selected=lock['policies']['mixed'];high=[z for z in selected if z['saving']==.02];check(len(high)==1,'exact champion')
    ci=high[0]['cell'];a0=sram_area(ref['W_PU'],ref['W_PD'],ref['W_PG']);rows=[];G=[];W=[]
    for a,s in enumerate(S):
        if s not in (.0225,.025):continue
        for direction,key,shift in [('Tsp_minus_0p75','Tsp',-.75),('logN_minus_0p4','logN',-.4)]:
            for fraction in (.25,.5,.75,1.):
                g=geom[ci].copy();g[DEV_KEYS.index(key)]+=shift*fraction;w=width[a,ci].copy()
                ar=sram_area(w[2],w[1],w[0]);check(abs(1-ar/a0-s)<=1e-12,'area arithmetic')
                bounds=np.array([BOUNDS[k]for k in DEV_KEYS]);lo,hi=BOUNDS['W'];legal=bool(np.all(g>=bounds[:,0]) and np.all(g<=bounds[:,1]) and np.all(w>=lo) and np.all(w<=hi) and process_ok(dict(zip(DEV_KEYS,g))))
                rows.append(dict(direction=direction,fraction=fraction,saving=float(s),geometry=g.tolist(),widths=w.tolist(),nominal_legal=legal,nominal_support=False))
                G.append(g);W.append(w)
    check(len(rows)==16,'input-only fraction count')
    # Support routine has no model labels, only authorized train input features; apply only legal rows.
    I=[i for i,r in enumerate(rows)if r['nominal_legal']]
    if I:
        sup=ex.independent_support(KIT,np.array(G)[I],np.array(W)[I][None,:,:])[0]
        for i,b in zip(I,sup):rows[i]['nominal_support']=bool(b)
    chosen=[];seen=set()
    for s in (.0225,.025):
        for direction in ('Tsp_minus_0p75','logN_minus_0p4'):
            options=[r for r in rows if r['saving']==s and r['direction']==direction and r['nominal_legal'] and r['nominal_support']]
            if options:
                r=max(options,key=lambda z:z['fraction']);k=np.r_[r['geometry'],r['widths']].astype('<f8').tobytes()
                if k not in seen:chosen.append(r);seen.add(k)
    check(len(chosen)<=4,'selected trust projection cap')
    binding=dict(scope='input-only lock/no model metrics',rows=rows,chosen=chosen,current=selected,source_file_sha256=sha(Path(__file__)),lock_sha256=sha(H/'LOCK.md'),
        prior_mixed_lock_sha256=sha(M/'PRIVATE_POLICY_LOCK.json'),original_dev_private_sha256=sha(D/'PRIVATE_panels.json'),
        input_bank_sha256=sha(P/'sram_supported_pool/private_full_residual_fd_passes.npz'))
    check(not (H/'PRIVATE_INPUT_LOCK.json').exists(),'refuse overwrite')
    (H/'PRIVATE_INPUT_LOCK.json').write_text(json.dumps(binding,allow_nan=False,indent=2));(H/'PRIVATE_INPUT_LOCK.json').chmod(0o600)
    safe=dict(scope='Input-only fixed fractional trust projections, largest supported per area/direction; no model outputs',input_checks=16,nominal_legal=sum(r['nominal_legal']for r in rows),legal_supported=sum(r['nominal_support']for r in rows),selected_count=len(chosen),
        cells=[{k:r[k]for k in ('direction','fraction','saving','nominal_legal','nominal_support')}for r in rows],
        selected=[{k:r[k]for k in ('direction','fraction','saving')}for r in chosen],new_model_calls=0,adopted=False)
    (H/'input_safe.json').write_text(json.dumps(safe,allow_nan=False,indent=2));print(json.dumps(safe,allow_nan=False))
if __name__=='__main__':main()
