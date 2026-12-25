"""Input-only joint Tsh/logN finite secants, observed device nominal diagnostics."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,json,hashlib,subprocess
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO
from mbcfet_kit.compact import BOUNDS,process_ok,VD_GRID,VDD
MINCOUNT=10
OTHER=[k for k in GEO if k not in ('Tsh','logN')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(a):
    a=np.asarray(a,float);assert len(a)>0 and np.isfinite(a).all()
    return dict(mean=float(a.mean()),median=float(np.median(a)),p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)))
def prep(p):
    d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id']+GEO)
    assert len(d)==1200 and d.design_id.is_unique and not d[GEO].duplicated().any()
    x={k:d[k].to_numpy(float) for k in GEO}
    ok=np.logical_and.reduce([(x[k]>=BOUNDS[k][0])&(x[k]<=BOUNDS[k][1])for k in GEO])&process_ok(x)
    span={k:BOUNDS[k][1]-BOUNDS[k][0]for k in GEO}
    O=np.column_stack([(x[k]-BOUNDS[k][0])/span[k]for k in OTHER]);a,b=np.triu_indices(len(d),1)
    lo=np.where(x['Tsh'][a]>=x['Tsh'][b],a,b);hi=np.where(x['Tsh'][a]>=x['Tsh'][b],b,a)
    t=x['Tsh'][lo]-x['Tsh'][hi];n=x['logN'][hi]-x['logN'][lo]
    f=ok[lo]&ok[hi]&(t>=.25-1e-12)&(t<=.75+1e-12)&(n>=.10-1e-12)&(n<=.30+1e-12)
    L,H=lo[f],hi[f];T,N=t[f],n[f]
    dif=abs(O[L]-O[H]);linf=dif.max(1);l2=np.linalg.norm(dif,axis=1);joint=np.hypot(T/span['Tsh'],N/span['logN'])
    vt=abs(x['Vth0'][L]-x['Vth0'][H]);keep=(linf<=.15+1e-12)&(l2<=.25+1e-12)&(l2<=joint+1e-12)&(vt<=.025+1e-12)
    L,H,T,N,l2,linf,joint,vt=[v[keep]for v in (L,H,T,N,l2,linf,joint,vt)]
    exact=np.hypot((T-.5)/span['Tsh'],(N-.2)/span['logN'])
    id=d.design_id.astype(str).to_numpy();order=np.lexsort((id[H],id[L],exact,l2));avail=np.ones(len(d),bool);idx=[]
    for i in order:
        if avail[L[i]] and avail[H[i]]:idx.append(i);avail[L[i]]=avail[H[i]]=False
    idx=np.array(idx,int);pairs=np.column_stack([L[idx],H[idx]]).astype('<i8')
    assert len(np.unique(pairs))==2*len(pairs)
    z={'nominal_legal_inputs':int(ok.sum()),'all_legal_joint_band_pairs':int(f.sum()),'nuisance_rule_eligible_pairs':int(keep.sum()),
       'disjoint_selected_pairs':len(pairs),'qualified':len(pairs)>=MINCOUNT,'pairing_sha256':hashlib.sha256(pairs.tobytes()).hexdigest()}
    if len(pairs):z.update({'Tsh_decrease_nm':stats(T[idx]),'logN_increase':stats(N[idx]),'Vth0_abs_diff_mV':stats(1000*vt[idx]),
                            'nuisance_L2':stats(l2[idx]),'nuisance_Linf':stats(linf[idx]),'nuisance_to_joint_target_displacement':stats(l2[idx]/joint[idx])})
    return d,pairs,z
def observations(p,d,P):
    needcols=['Ioff','Ion','logId_vd0.65_vg0.10','logId_vd0.65_vg0.20','Id_vg0.325_vd0.650','Id_vg0.65_vd0.279','Id_vg0.65_vd0.371','Cgg_vd0_vg0.00','Cgg_vd0_vg0.65','SS','Vtlin','Vtsat','Rc','Rv','Rx']
    f=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id']+GEO+needcols);assert d.equals(f[d.columns])
    def vec(a):
        ioff=a.Ioff.to_numpy();ion=a.Ion.to_numpy();assert np.isclose((VD_GRID[3]+VD_GRID[4])/2,VDD/2)
        ieff=.5*(.5*(a['Id_vg0.65_vd0.279'].to_numpy()+a['Id_vg0.65_vd0.371'].to_numpy())+a['Id_vg0.325_vd0.650'].to_numpy())
        cap=(1.5*a['Cgg_vd0_vg0.65'].to_numpy()+1.9*a['Cgg_vd0_vg0.00'].to_numpy())/.85
        rs=a.Rc.to_numpy()+a.Rv.to_numpy()+a.Rx.to_numpy()
        assert all(np.isfinite(x).all() and (x>0).all()for x in (ioff,ion,ieff,cap,rs))
        return {'log_Ioff':np.log10(ioff),'log_Ion':np.log10(ion),'log_Ieff_proxy':np.log10(ieff),'log_C_load_proxy':np.log10(cap),'log_cap_drive_proxy':np.log10(cap/ieff),
                'log_Rs_extracted_CP':np.log10(rs),'log_full_vd_vg10':a['logId_vd0.65_vg0.10'].to_numpy(),'log_full_vd_vg20':a['logId_vd0.65_vg0.20'].to_numpy(),
                'SS_mV_dec':a.SS.to_numpy(),'DIBL_proxy_mV_V':1000*(a.Vtlin.to_numpy()-a.Vtsat.to_numpy())/.6}
    lo=vec(f.iloc[P[:,0]]);hi=vec(f.iloc[P[:,1]]);delta={k:hi[k]-lo[k]for k in lo}
    out={k:{**stats(v),'positive_count':int((v>0).sum()),'negative_count':int((v<0).sum()),'zero_count':int((v==0).sum())}for k,v in delta.items()}
    both=(delta['log_Ieff_proxy']>=0)&(delta['log_C_load_proxy']<=0)&(delta['log_Ioff']<=0)
    return {'signed_target_minus_baseline':out,'joint_Ieff_nonloss_load_Ioff_nonincrease':int(both.sum()),'joint_plus_SS_DIBL_nonincrease':int((both&(delta['SS_mV_dec']<=0)&(delta['DIBL_proxy_mV_V']<=0)).sum())}
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    p={k:prep(k)for k in 'np'};setup={k:v[2]for k,v in p.items()}
    lock=HERE/'PAIR_LOCK.json'
    if lock.exists():assert json.loads(lock.read_text())==setup
    else:lock.write_text(json.dumps(setup,indent=2)+'\n')
    print('INPUT_ONLY_MATCH',setup,flush=True)
    o={k:observations(k,*p[k][:2])for k in 'np' if setup[k]['qualified']}
    out={'scope':'geometry-only joint Tsh decrease/logN increase approximate finite secants, no isolated causal or matched same-leak response','input_match':setup,'outcomes':o,'status':'DESCRIPTIVE_ONLY'if len(o)==2 else 'STOP_SPARSE',
         'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'public_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('RESULT',o,flush=True)
if __name__=='__main__':main()
