"""Read-only independent PG intermediate-area recount; no predictor/evaluator execution."""
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
from scipy.spatial.distance import cdist
H=Path(__file__).resolve().parent;B=H.parent;D=B/'sram_pg_intermediate_area_20261226';K=next((B.parent/'track1_in'/'extracted').iterdir())/'data'
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0'];POLS=('n','n','p','n','p');S=(.025,.0125,.015,.0175,.02,.0225)
SEEDS=(2026122621,2026122622,2026122623,2026122624);MODES=('kit_area','full_geometry_residual','upper_marginal_nested_bc_p95_scenario');P=(1,2);RAW=np.array([0.,0.,30.]);STRICT=np.array([8.,8.,31.])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def trans(x):
    z=x.copy();z[:,[0,1,2,3,4,7]]=np.log(z[:,[0,1,2,3,4,7]]);return z

def check_geometry(spec):
    with np.load(B/'sram_supported_pool/private_full_residual_fd_passes.npz',allow_pickle=False) as f:
        X=f['geometry'];base=f['widths'];assert X.shape==(5,7) and base.shape==(5,5) and tuple(f['geometry_keys'])==tuple(GEO) and np.allclose(f['area_savings'],S[0],atol=1e-12,rtol=0)
    b=np.array([spec['bounds'][k] for k in GEO]);lo,hi=spec['bounds']['W'];cpp=spec['irds']['CPP_nm'];sp=spec['fixed']['sram_spacing_nm'];r=spec['reference_sram'];ref=2*cpp*(2*max(r['W_PD'],r['W_PG'])+2*r['W_PU']+3*sp)*1e-6
    assert ((X>=b[:,0])&(X<=b[:,1])).all() and (cpp-X[:,0]-2*X[:,3]-2>=spec['process_rules']['min_contact_length_nm']).all()
    W=np.repeat(base[None,:,:],len(S),axis=0)
    for a,s in enumerate(S[1:],1):W[a,:,0]=ref*(1-s)/(4*cpp*1e-6)-W[a,:,2]-1.5*sp
    assert ((W>=lo)&(W<=hi)).all() and np.array_equal(W[:,:,1:],np.repeat(base[None,:,1:],len(S),axis=0)) and (W[1:,:,0]>base[:,0]).all()
    arr=2*cpp*(2*np.maximum(W[:,:,0],W[:,:,1])+2*W[:,:,2]+3*sp)*1e-6
    assert np.allclose(1-arr/ref,np.asarray(S)[:,None],atol=1e-12,rtol=0)
    sup=np.ones((len(S),5),bool)
    for p in 'np':
        t=trans(pd.read_csv(K/f'device_train_{p}.csv',usecols=GEO+['W'])[GEO+['W']].to_numpy());mu=t.mean(0);sd=t.std(0);z=(t-mu)/sd;dis=cdist(z,z);np.fill_diagonal(dis,np.inf);q=np.quantile(dis.min(1),.9)
        for ai in range(len(S)):
            for j,pol in enumerate(POLS):
                if pol==p:sup[ai]&=(cdist((trans(np.c_[X,W[ai,:,j]])-mu)/sd,z).min(1)/q<=1+1e-12)
    return sup

def tapehash(spec,seed):
    # Independently regenerate only RNG arrays (not device/circuit responses).
    L=spec['variation']['local_within_die_sigma'];rng=np.random.default_rng(seed);h=hashlib.sha256()
    for role in range(5):
        for sigma in (L['Lg_nm'],L['Tsh_nm'],L['W_nm'],L['Tis_nm'],1.):
            h.update(np.ascontiguousarray(rng.normal(0,sigma,2000),dtype='<f8').tobytes())
    return h.hexdigest()

def main():
    spec=json.loads((K/'spec.json').read_text());p=json.loads((D/'PRIVATE_panels.json').read_text());out=json.loads((D/'public_summary.json').read_text());assert out['all_panels_complete'] and not out['invalid_calls']
    unlock=[x.split(maxsplit=1) for x in (D/'INPUT_LOCK.sha256').read_text().splitlines()];assert all(sha(D/f)==h for h,f in unlock)
    assert sha(D/'pg_intermediate.py')==out['source_sha256'] and sha(D/'LOCK.md')==out['lock_sha256']
    assert tuple(out['fresh_seeds'])==SEEDS and tuple(out['new_primary_modes'])==tuple(MODES[i] for i in P) and out['naive_sensitivity']==MODES[0] and out['draws_per_call']==2000 and not out['adoption']
    tape=[tapehash(spec,seed) for seed in SEEDS];assert len(set(tape))==4
    supp=check_geometry(spec);v=np.empty((6,3,4,5,3));mean=np.empty((6,3,4,5));pen=np.empty_like(mean);ct=np.zeros_like(mean,dtype=int);bal=0.
    for r in p:
        mode=MODES.index(r['mode']);j=r['seed_index'];c=r['cell'];assert r['complete'] and len(r['records'])==6
        for a,z in enumerate(r['records']):
            ix=(a,mode,j,c);assert z['valid'] and z['tape']==tape[j] and z['vm_bitwise'] and all(np.isfinite(z['metrics'])) and 0<=z['box']<=2000
            ct[ix]+=1;v[ix]=z['metrics'];mean[ix]=z['wm_mean_change_mV'];pen[ix]=z['wm_penalty_change_mV'];bal=max(bal,z['mean_balance_abs_V'])
    assert len(p)==60 and (ct==1).all() and bal<=1e-12
    dc=np.max(abs(v[:,:,:,:,1]-v[0,:,:,:,1]-mean-pen));assert dc<=1e-9
    raw=(v>=RAW).all(-1);strict=(v>=STRICT).all(-1);res={}
    for a,s in enumerate(S):
        rp=raw[a,list(P)].all((0,1));sp=strict[a,list(P)].all((0,1));ra=raw[a].all((0,1));sa=strict[a].all((0,1));guard=(s>=.025-1e-12)&supp[a]&sa
        fields={'nominal_nn_supported':int(supp[a].sum()),'primary_raw_all8_cells':int(rp.sum()),'supported_primary_raw_all8_cells':int((rp&supp[a]).sum()),'primary_strict_circuit_all8_cells':int(sp.sum()),'supported_primary_strict_all8_cells':int((sp&supp[a]).sum()),'all12_raw_cells':int(ra.sum()),'supported_all12_raw_cells':int((ra&supp[a]).sum()),'all12_strict_circuit_cells':int(sa.sum()),'supported_all12_strict_circuit_cells':int((sa&supp[a]).sum()),'old_strict_full_guard_cells':int(guard.sum())}
        source=out['conditions'][str(s)];assert all(source[k]==x for k,x in fields.items()) and source['area_guard']==bool(s>=.025-1e-12)
        modes={}
        for j,m in enumerate(MODES):
            z={'raw_calls':int(raw[a,j].sum()),'raw_all4_cells':int(raw[a,j].all(0).sum()),'strict_circuit_calls':int(strict[a,j].sum()),'strict_circuit_all4_cells':int(strict[a,j].all(0).sum()),'raw_supported_all4_cells':int((raw[a,j].all(0)&supp[a]).sum()),'strict_supported_all4_cells':int((strict[a,j].all(0)&supp[a]).sum())};ssource=source['modes'][m];assert all(ssource[k]==x for k,x in z.items())
            for q,k in enumerate(('RM6_mV','WM6_mV','median_Iread_uA')):
                for stat,func in [('min',np.min),('mean',np.mean),('median',np.median),('max',np.max)]:assert abs(ssource['metrics'][k][stat]-float(func(v[a,j,:,:,q])))<1e-10
            modes[m]=z
        res[str(s)]={**fields,'modes':modes}
    diag=any(res[str(s)]['supported_primary_raw_all8_cells']>0 for s in S[2:]);assert diag==out['intermediate_primary_raw_diagnostic_supported']
    assert out['attempted_calls']==ct.sum()==360 and out['attempted_model_draws']==720000 and sum(c['old_strict_full_guard_cells'] for c in res.values())==out['old_strict_guard_total_cells']
    return {'scope':'Independent read-only geometry, nominal support, RNG tape hash and complete aggregate recount; no model/helper rerun, no private values','input_locks_match':len(unlock),'all_rng_digests_independently_match':True,'old_area_and_strict_guard_unchanged':True,'all_360_calls_exactly_once':True,'draws':720000,'all_360_records_vm_bitwise_self_assertion':True,'max_wm_mean_penalty_balance_mV':float(dc),'conditions':res,'intermediate_primary_raw_diagnostic_supported':diag,'old_strict_guard_total_cells':out['old_strict_guard_total_cells'],'adoption':False}
if __name__=='__main__':print(json.dumps(main(),indent=2,allow_nan=False))
