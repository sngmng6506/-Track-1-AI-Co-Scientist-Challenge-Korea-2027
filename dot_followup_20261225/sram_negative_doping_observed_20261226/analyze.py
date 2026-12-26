"""Standalone fixed-support negative logN study; aggregate-only; no model/circuit fit."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

GEO = ['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
DOSES = [-.2,-.4]
SCOPES = ['broad','role']
LOCK_COUNTS = {
    ('n',-.2,'broad'):(1184,0,7,7), ('n',-.2,'role'):(467,0,2,2),
    ('n',-.4,'broad'):(1184,0,24,22), ('n',-.4,'role'):(467,0,8,8),
    ('p',-.2,'broad'):(1179,0,13,11), ('p',-.2,'role'):(242,0,3,3),
    ('p',-.4,'broad'):(1179,0,36,32), ('p',-.4,'role'):(242,0,4,4),
}

def freeze_geometry(kit, spec):
    limits=np.asarray([spec['bounds'][k] for k in GEO],float)
    span=np.diff(limits,axis=1).ravel()
    k=GEO.index('logN')
    records=[]; frozen={}; h=hashlib.sha256()
    for pol in 'np':
        orig=pd.read_csv(kit/f'device_train_{pol}.csv',usecols=['design_id']+GEO)
        d=orig.sort_values('design_id').reset_index(drop=True)
        assert len(d)==1200 and d.design_id.is_unique
        x=d[GEO].to_numpy(float); ids=d.design_id.to_numpy()
        valid=np.all((limits[:,0]<=x)&(x<=limits[:,1]),axis=1)
        valid&=(spec['irds']['CPP_nm']-x[:,0]-2*x[:,3]-2)>=spec['process_rules']['min_contact_length_nm']
        ii,jj=np.triu_indices(len(x),1)
        delta=(x[jj]-x[ii])/span
        target=abs(delta[:,k]);other=np.delete(delta,k,axis=1)
        nui=np.linalg.norm(other,axis=1)
        for dose in DOSES:
            for scope in SCOPES:
                lo,hi=(19,23) if pol=='n' else (15,17)
                eligible=valid.copy()
                if scope=='role':
                    eligible&=(x[:,-1]>=lo)&(x[:,-1]<=hi)
                target_rel=target*span[k]/abs(dose)
                legal=eligible[ii]&eligible[jj]&(target_rel>=.5)&(target_rel<=1.5)
                exact=int(np.sum(legal&np.all(other==0,axis=1)))
                c=np.flatnonzero(legal&(np.abs(other).max(axis=1)<=.15)&(nui<=.25)&(nui<=target))
                order=np.lexsort((ids[jj[c]],ids[ii[c]],abs(target_rel[c]-1),nui[c]))
                used=set();picked=[]
                for w in c[order]:
                    a,b=int(ii[w]),int(jj[w])
                    if a not in used and b not in used:
                        used|={a,b};picked.append(w)
                picked=np.asarray(picked,int)
                orient=(delta[picked,k]*dose)>0
                a=np.where(orient,ii[picked],jj[picked])
                b=np.where(orient,jj[picked],ii[picked])
                assert len(np.unique(np.r_[a,b]))==2*len(a)
                assert np.all(x[b,k]-x[a,k]<0)
                assert (int(eligible.sum()),exact,len(c),len(a))==LOCK_COUNTS[(pol,dose,scope)]
                # Only in-memory consistency check. No raw-row-linked hash exported.
                h.update(f'{pol}:{dose}:{scope}:'.encode())
                h.update(np.stack((a,b),axis=1).astype('<i8').tobytes())
                records.append({'pol':pol,'dose':dose,'scope':scope,
                    'legal_rows':int(eligible.sum()),'exact_other_control_edges':exact,
                    'qualified_edges':len(c),'disjoint_pairs':len(a),'qualifies':len(a)>=10,
                    'nuisance_L2_min_median_max':[float(z) for z in
                        (nui[picked].min(),np.median(nui[picked]),nui[picked].max())] if len(a) else None,
                    'step_ratio_min_median_max':[float(z) for z in
                        (target_rel[picked].min(),np.median(target_rel[picked]),target_rel[picked].max())] if len(a) else None})
                frozen[(pol,dose,scope)]=(a,b,d,orig)
    return records,frozen,h.digest()

def g(v):
    return {'n':len(v),'mean':float(np.mean(v)),'median':float(np.median(v)),
        'q25':float(np.quantile(v,.25)),'q75':float(np.quantile(v,.75)),
        'positive':int((v>0).sum()),'negative':int((v<0).sum()),'ties':int((v==0).sum())}

def score_fixed(kit,spec,frozen):
    out={}
    for dose in DOSES:
        for scope in SCOPES:
            pkey=f'{dose}:{scope}'
            pairs=[frozen[(pol,dose,scope)] for pol in 'np']
            if any(len(a)<10 for a,b,d,o in pairs):
                out[pkey]={'status':'ABSTAIN_INSUFFICIENT',
                    'pair_counts':{pol:len(p[0]) for pol,p in zip('np',pairs)},
                    'label_rows_read':0}
                continue
            vg=spec['irds']['VDD_V'];assert vg==.65
            vd=np.linspace(0,vg,8)
            I=[f'Id_vg0.65_vd{v:.3f}' for v in vd[1:7]]
            off='logId_vd0.65_vg0.00';rc=['Rc','Rv','Rx']
            e={};D={}
            for pol,(a,b,d,orig) in zip('np',pairs):
                old=d.design_id.iloc[a].tolist()
                new=d.design_id.iloc[b].tolist()
                wanted=set(old+new)
                readrows=set((np.flatnonzero(orig.design_id.isin(wanted))+1).tolist())
                assert len(readrows)==2*len(a)
                y=pd.read_csv(kit/f'device_train_{pol}.csv',
                    usecols=['design_id']+I+[off]+rc,
                    skiprows=lambda i:i!=0 and i not in readrows).set_index('design_id')
                assert set(y.index)==wanted and y.index.is_unique
                y0=y.loc[old];y1=y.loc[new]
                assert np.isfinite(y0.to_numpy()).all() and np.isfinite(y1.to_numpy()).all()
                assert (y0[I+rc]>0).all().all() and (y1[I+rc]>0).all().all()
                step=abs(d.logN.iloc[b].to_numpy()-d.logN.iloc[a].to_numpy())
                weight=abs(dose)/step
                unscaled=np.column_stack([
                    np.log10(y1[I].to_numpy())-np.log10(y0[I].to_numpy()),
                    y1[off].to_numpy()-y0[off].to_numpy(),
                    np.log10(y1[rc].to_numpy().sum(1))-np.log10(y0[rc].to_numpy().sum(1))])
                scaled=unscaled*weight[:,None]
                names=[f'full_gate_j{j}' for j in range(1,7)]+['logIoff','logRs_reported_CP_sum']
                e[pol]={'label_rows_read':len(y),
                    'unscaled_decade_change':{name:g(unscaled[:,j]) for j,name in enumerate(names)},
                    'dose_scaled_decade_change':{name:g(scaled[:,j]) for j,name in enumerate(names)}}
                D[pol]=(unscaled,scaled)
            ratio=[]
            for j in range(1,7):
                n0,n=D['n'][0][:,j-1],D['n'][1][:,j-1]
                p0,p=D['p'][0][:,6-j],D['p'][1][:,6-j]
                a=float(np.median(n)-np.median(p))
                u=float(np.median(n0)-np.median(p0))
                deletes=[float(np.median(np.delete(n,i))-np.median(p)) for i in range(len(n))]
                deletes += [float(np.median(n)-np.median(np.delete(p,i))) for i in range(len(p))]
                ratio.append({'n_j':j,'p_j':7-j,'n_vd_V':float(vd[j]),'p_vd_V':float(vd[7-j]),
                    'unscaled_median_n_minus_p_decades':u,'scaled_median_n_minus_p_decades':a,
                    'scaled_leave_one_pair_min_decades':min(deletes),
                    'scaled_leave_one_pair_max_decades':max(deletes),
                    'scaled_positive_and_stable':bool(a>0 and min(deletes)>0)})
            passdir=all(r['scaled_positive_and_stable'] for r in ratio if 2<=r['n_j']<=5)
            out[pkey]={'status':('DIRECTIONAL_PASS_BROAD_ONLY' if scope=='broad' else 'DIRECTIONAL_PASS_ROLE') if passdir else 'DIRECTIONAL_FAIL',
                'per_pol':e,'n_minus_p_complementary_ratio':ratio,
                'central_four_scaled_median_and_delete_positive_gate':passdir}
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--kit-data',type=Path,required=True,help='Authorized local directory containing device_train_n/p.csv and spec.json')
    ap.add_argument('--out',type=Path,default=None)
    args=ap.parse_args();kit=args.kit_data
    spec=json.loads((kit/'spec.json').read_text())
    records,frozen,h1=freeze_geometry(kit,spec)
    records2,_,h2=freeze_geometry(kit,spec)
    assert records==records2 and h1==h2
    out={'geometry_pair_lock_replay_equal':True,'geometry':records,
        'outputs':score_fixed(kit,spec,frozen),
        'status':'HOLD_ROLE_WIDTH_SUPPORT_ABSENT',
        'interpretation':'finite supplied nominal observational secants; cross-polarity differences of unpaired medians not matched geometry causal or actual circuit; no root/variance/safety inference, no fits; role screen absent'}
    encoded=json.dumps(out,indent=2,allow_nan=False)+'\n'
    if args.out is not None:args.out.write_text(encoded)
    else:print(encoded,end='')
if __name__=='__main__':main()
