"""Input-only frozen matched Vth0 finite secants, observed nominal device data."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO
from mbcfet_kit.compact import BOUNDS,process_ok,VD_GRID,VDD
MINCOUNT=10
OTHER=[k for k in GEO if k!='Vth0']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(a):
    a=np.asarray(a,float);assert len(a)>0 and np.isfinite(a).all()
    return dict(mean=float(a.mean()),median=float(np.median(a)),p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)))
def prepare(p):
    d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id']+GEO)
    assert len(d)==1200 and d.design_id.is_unique and not d[GEO].duplicated().any()
    ds={k:d[k].to_numpy(float) for k in GEO}
    ok=np.logical_and.reduce([(ds[k]>=BOUNDS[k][0])&(ds[k]<=BOUNDS[k][1])for k in GEO])&process_ok(ds)
    O=np.column_stack([(ds[k]-BOUNDS[k][0])/(BOUNDS[k][1]-BOUNDS[k][0])for k in OTHER]);v=ds['Vth0'];rng=BOUNDS['Vth0'][1]-BOUNDS['Vth0'][0]
    assert np.isfinite(O).all() and np.isfinite(v).all()
    a,b=np.triu_indices(len(d),1);low=np.where(v[a]<v[b],a,b);high=np.where(v[a]<v[b],b,a);dv=v[high]-v[low]
    legal=ok[low]&ok[high];band=(dv>=.020-1e-12)&(dv<=.060+1e-12);f=legal&band;lo=low[f];hi=high[f];delta=dv[f]
    dif=abs(O[lo]-O[hi]);linf=dif.max(1);l2=np.linalg.norm(dif,axis=1)
    elig=(linf<=.15+1e-12)&(l2<=.25+1e-12)&(l2<=delta/rng+1e-12)
    lo=lo[elig];hi=hi[elig];delta=delta[elig];l2=l2[elig];linf=linf[elig]
    n=len(lo);ident=d.design_id.astype(str).to_numpy()
    order=np.lexsort((ident[hi],ident[lo],abs(delta-.040),l2));avail=np.ones(len(d),bool);idx=[]
    for i in order:
        if avail[lo[i]] and avail[hi[i]]:idx.append(i);avail[lo[i]]=avail[hi[i]]=False
    idx=np.array(idx,int);L,H=lo[idx],hi[idx];pairs=np.column_stack([L,H]).astype('<i8')
    assert len(np.unique(pairs))==2*len(pairs)
    report={'legal_nominal_inputs':int(ok.sum()),'all_legal_target_band_pairs':int(f.sum()),'pairs_passing_nuisance_rules':n,'disjoint_selected_pairs':len(idx),'qualified':len(idx)>=MINCOUNT,
            'pairing_sha256':hashlib.sha256(pairs.tobytes()).hexdigest()}
    if len(idx):report.update({'Vth0_step_mV':stats(delta[idx]*1000),'nuisance_L2':stats(l2[idx]),'nuisance_Linf':stats(linf[idx]),'nuisance_to_target_normalized_displacement':stats(l2[idx]*rng/delta[idx])})
    return d,pairs,delta[idx],report
def observed(p,d,pairs,delta):
    cols=['design_id']+GEO+['Ioff','logId_vd0.65_vg0.00','logId_vd0.65_vg0.05','logId_vd0.65_vg0.10','Id_vg0.325_vd0.650','Id_vg0.65_vd0.279','Id_vg0.65_vd0.371','Cgg_vd0_vg0.00','Cgg_vd0_vg0.65']
    f=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=cols)
    assert d.equals(f[d.columns])
    a=f.iloc[pairs[:,0]];b=f.iloc[pairs[:,1]]
    ys={}
    def allvals(df):
        mid=.5*(df['Id_vg0.65_vd0.279'].to_numpy()+df['Id_vg0.65_vd0.371'].to_numpy()) # exact true .325 midpoint between equally spaced ideal VD_GRID nodes
        assert np.isclose((VD_GRID[3]+VD_GRID[4])/2,VDD/2)
        ieff=.5*(mid+df['Id_vg0.325_vd0.650'].to_numpy())
        cap=(1.5*df['Cgg_vd0_vg0.65'].to_numpy()+1.9*df['Cgg_vd0_vg0.00'].to_numpy())/.85
        ioff=df.Ioff.to_numpy()
        assert all(np.isfinite(x).all() and (x>0).all()for x in (ieff,cap,ioff))
        return {'standalone_logIoff':np.log10(ioff),'full_drain_vg0_logI':df['logId_vd0.65_vg0.00'].to_numpy(),'full_drain_vg05_logI':df['logId_vd0.65_vg0.05'].to_numpy(),'full_drain_vg10_logI':df['logId_vd0.65_vg0.10'].to_numpy(),
                'logIeff_proxy':np.log10(ieff),'log_cap_term_proxy':np.log10(cap),'log_cap_to_drive_proxy':np.log10(cap/ieff)}
    yl,yh=allvals(a),allvals(b)
    slopes={k:(yh[k]-yl[k])/delta for k in yl}
    leak=slopes['standalone_logIoff'];vg0=slopes['full_drain_vg0_logI'];med=np.median(leak)
    def rho(x,y):
        z=spearmanr(x,y).statistic
        return float(z) if np.isfinite(z) else None
    return {'slopes_decades_per_V':{k:{**stats(v),'negative_count':int((v<0).sum()),'positive_count':int((v>0).sum()),'zero_count':int((v==0).sum())}for k,v in slopes.items()},
        'standalone_minus_vg0_log_endpoint_abs':stats(abs(np.r_[yl['standalone_logIoff']-yl['full_drain_vg0_logI'],yh['standalone_logIoff']-yh['full_drain_vg0_logI']])),
        'standalone_minus_vg0_slope_abs':stats(abs(leak-vg0)),'standalone_vg0_slope_sign_agreement':int((np.sign(leak)==np.sign(vg0)).sum()),
        'signed_standalone_vg0_slope_correlation':rho(leak,vg0),'standalone_leak_vs_drive_slope_correlation':rho(leak,slopes['logIeff_proxy']),
        'standalone_leak_vs_cap_to_drive_slope_correlation':rho(leak,slopes['log_cap_to_drive_proxy']),
        'proxy_mV_per_0p1dec_leak_reduction_from_negative_median':float(-100/med) if med<0 else None}
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    prep={p:prepare(p)for p in 'np'};setup={p:prep[p][3]for p in 'np'}
    lock=HERE/'PAIR_LOCK.json'
    if lock.exists():assert json.loads(lock.read_text())==setup
    else:lock.write_text(json.dumps(setup,indent=2)+'\n')
    print('INPUT_ONLY_FROZEN',setup,flush=True)
    outcomes={p:observed(p,*prep[p][:3]) for p in 'np' if setup[p]['qualified']}
    out={'scope':'observed synthetic device finite secants with input-only matching; no causal or actual iso-leak inference, no new model or MC','minimum_pairs_per_polarity':MINCOUNT,'input_lock':setup,
         'qualified_polarities':list(outcomes),'comparative_portability_status':'BOTH_POLARITIES_DESCRIPTIVE_ONLY' if len(outcomes)==2 else 'STOP_SPARSE',
         'outcomes':outcomes,'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('RESULT',outcomes,flush=True)
if __name__=='__main__':main()
