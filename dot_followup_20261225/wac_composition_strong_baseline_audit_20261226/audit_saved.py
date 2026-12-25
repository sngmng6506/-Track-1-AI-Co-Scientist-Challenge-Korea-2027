"""Score independent frozen primary strong controls, no train/refit or new prediction."""
import os,sys,hashlib,json,math
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
def block(*a,**k):raise RuntimeError('No model fitting in saved-control audit')
Ridge.fit=block;StandardScaler.fit=block;PolynomialFeatures.fit=block
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path.insert(0,str(HERE))
from freeze_masks import sha,load_geo,folds,INPUT,BASE
from wac_restricted import c,KEYS
MAIN=BASE/'wac_composition_anchor_transfer_20261226'
ARMS=('direct_CP','direct_cubic','direct_RBF')
OUT=('Ion','Ioff')
def endpoint(y,z):
    assert y.shape==z.shape==(160,2)and np.isfinite(y).all()and np.isfinite(z).all()and (y>0).all()and (z>0).all()
    e=np.log10(z)-np.log10(y);m={'rows':len(y),'invalid_currents':0}
    for j,k in enumerate(OUT):
        err=e[:,j];m[k+'_log_MAE']=float(np.mean(abs(err)));m[k+'_p95_abs_log']=float(np.quantile(abs(err),.95));m[k+'_MARE']=float(np.mean(abs(z[:,j]/y[:,j]-1)));m[k+'_mean_signed_log_error']=float(err.mean())
    m['Ioff_p95_optimistic_log']=float(np.quantile(np.maximum(-e[:,1],0),.95))
    return m
def legacy(cp,truth,te):
    pr=c.extract(cp);obs=c.extract(truth)
    mare=lambda a,b:float(np.mean(np.abs(a-b)/b))
    d={'ion_mare':mare(pr['Ion'],te['Ion'].to_numpy()),'ioff_log_mae':float(np.mean(np.abs(np.log10(pr['Ioff'])-np.log10(te['Ioff'].to_numpy())))),
       'Rs_mare':mare(cp['Rs'],truth['Rs']),'Cside_mare':mare(cp['Cside'],truth['Cside']),'Cint_mare':mare(cp['Cint'],truth['Cint']),
       'Ieff_cp_proxy_mare':mare(pr['Ieff'],obs['Ieff']),'self_polarity_delay_cp_proxy_mare':mare(c.logic_metrics(cp,cp)['tpd'],c.logic_metrics(truth,truth)['tpd'])}
    return d,pr
def maxdiff(a,b):
    assert set(a)==set(b),(set(a),set(b))
    return max(abs(a[k]-b[k])for k in a)
def main():
    lock=json.loads((HERE/'FOLD_LOCK.json').read_text())
    primary=json.loads((MAIN/'aggregate.json').read_text());primary_hash=sha(MAIN/'aggregate.json')
    assert primary['lock_sha256']==sha(MAIN/'LOCK.md')and primary['code_sha256']==sha(MAIN/'run_locked.py')
    pm=json.loads((MAIN/'INPUT_ONLY_FOLD_LOCK.json').read_text())
    inp=json.loads((MAIN/'PRIVATE_INPUT_SHA.json').read_text())
    oldcp=json.loads((BASE/'wac_restricted/aggregate.json').read_text())
    oldep=json.loads((BASE/'wac_depth_hold/wac_depth_aggregate.json').read_text())
    # Bind historical source hash and independently frozen input mask contract.
    assert all(sha(BASE/k)==v for k,v in lock['source_hashes'].items()if not k.endswith('LOCK.md') or k!=str((HERE/'LOCK.md').relative_to(BASE)))
    cells={};maxs={'primary_score':0.,'historical_CP':0.,'historical_endpoint':0.,'legacy_endpoint_equiv':0.};field_count=0;old_members=0
    for p in 'np':
        f,g=load_geo(p);assert sha(f)==lock['input_file_sha256'][p]==inp[str(f.resolve())]
        for lab,h,fold in folds(g,p):
            name=p+'_'+lab;assert lock['cells'][name]==fold
            z=pm[p]['folds'][lab]
            assert z['held']==160 and z['train']==640
            assert hashlib.sha256('\n'.join(sorted(g.design_id[h].astype(str))).encode()).hexdigest()==z['held_ID_sha256']
            npz=MAIN/'PRIVATE_FROZEN_CONTEXTS_NOT_SUBMISSION'/f'{name}.npz';digest=sha(npz)
            # Load only direct prediction/context fields, no B arrays or fit.
            with np.load(npz,allow_pickle=False)as q:
                assert np.array_equal(q['held_indices'],np.flatnonzero(h))and np.array_equal(q['held_depth'],g.wac.to_numpy()[h])
                cp={k.removeprefix('direct_CP_depth_'):q[k].copy()for k in q.files if k.startswith('direct_CP_depth_')}
                direct={k:q[k+'_endpoints_Ion_Ioff'].copy()for k in ('direct_cubic','direct_RBF')}
            assert set(KEYS)<=set(cp) and all(v.shape==(160,)for v in cp.values())
            assert all(np.isfinite(v).all()and (v>0).all()for v in cp.values())
            assert (cp['n']>1).all()and ((cp['Vt0']>1e-9)&(cp['Vt0']<2.)).all()
            assert all(v.shape==(160,2)and np.isfinite(v).all()and (v>0).all()for v in direct.values())
            # Held response parse only after existing predictions/membership validated.
            te=pd.read_csv(f,usecols=['design_id','type',*KEYS,*OUT],skiprows=lambda i:i>0 and not h[i-1])
            assert te[['design_id','type']].reset_index(drop=True).equals(g.loc[h,['design_id','type']].reset_index(drop=True))
            truth=c.finalize({k:te[k].to_numpy(float)for k in KEYS},g.loc[h,'W'].to_numpy(float))
            m,pr=legacy(cp,truth,te);direct['direct_CP']=np.column_stack([pr[k]for k in OUT]);y=te[list(OUT)].to_numpy(float)
            em={k:endpoint(y,v)for k,v in direct.items()}
            old=oldcp['cells'][name]
            assert old['train']==640 and old['held']==160
            d0=maxdiff(m,old['metrics']['direct_WAC']);assert d0<=1e-10
            d1=max(maxdiff(m,primary['cells'][name]['legacy_7_metrics']['direct_CP']),max(maxdiff(v,primary['cells'][name]['direct_endpoint_metrics'][k])for k,v in em.items()))
            assert d1<=1e-12
            d2=max(abs(m['ion_mare']-em['direct_CP']['Ion_MARE']),abs(m['ioff_log_mae']-em['direct_CP']['Ioff_log_MAE']));assert d2<=1e-12
            maxs['primary_score']=max(maxs['primary_score'],d1);maxs['historical_CP']=max(maxs['historical_CP'],d0);maxs['legacy_endpoint_equiv']=max(maxs['legacy_endpoint_equiv'],d2)
            field_count+=len(m)+sum(len(v)for v in em.values());old_members+=len(m)
            if lab in ('low','high'):
                past=oldep['cells'][p+'_'+lab+'Depth'];assert past['held']==160 and past['train']==640 and past['group_extra']==0
                order=np.argsort(te.design_id.to_numpy(),kind='stable')
                for key,oldkey in [('direct_cubic','cubic'),('direct_RBF','cubic_RBF')]:
                    check=maxdiff(endpoint(y[order],direct[key][order]),past['models'][oldkey]);assert check<=1e-10
                    maxs['historical_endpoint']=max(maxs['historical_endpoint'],check);old_members+=len(em[key])
            B=primary['cells'][name]['direct_endpoint_metrics']['B']
            gate={arm:{k:bool(B[k]<=1.05*em[arm][k])for k in ('Ion_MARE','Ioff_log_MAE')}for arm in ARMS}
            assert gate==primary['cells'][name]['G3_direct_comparator_per_cell']
            assert sha(npz)==digest
            cells[name]={'train':640,'held':160,'direct_CP_legacy_7':m,'endpoint':em,'G3_B_vs_controls_per_cell':gate,'context_hash_unchanged':True,'input_membership_verified':True}
    groups={}
    for name,klabels in [('depth4',['low','high']),('hash4',['random','random_new']),('all8',list(('low','high','random','random_new')))]:
        keys=[k for k in cells if any(k.endswith('_'+v)for v in klabels)]
        ep={arm:{k:float(np.mean([cells[t]['endpoint'][arm][k]for t in keys]))for k in cells[keys[0]]['endpoint'][arm]if k not in ('rows','invalid_currents')}for arm in ARMS}
        leg={k:float(np.mean([cells[t]['direct_CP_legacy_7'][k]for t in keys]))for k in cells[keys[0]]['direct_CP_legacy_7']}
        B={k:float(np.mean([primary['cells'][t]['direct_endpoint_metrics']['B'][k]for t in keys]))for k in ('Ion_MARE','Ioff_log_MAE')}
        gate={arm:{k:bool(B[k]<=v[k])for k in B}for arm,v in ep.items()}
        delta={arm:{k:B[k]/v[k]-1 for k in B}for arm,v in ep.items()}
        if name!='all8':
            org=primary['groups'][name];assert gate==org['G3_equal_cell_endpoint_guards']
            for arm in ARMS:
                gc=maxdiff(ep[arm],org['equal_cell_direct_endpoint_metrics'][arm]);assert gc<=1e-12
                maxs['primary_score']=max(maxs['primary_score'],gc);field_count+=len(ep[arm])
            gc=maxdiff(leg,org['equal_cell_7_metrics']['direct_CP']);assert gc<=1e-12
            maxs['primary_score']=max(maxs['primary_score'],gc);field_count+=len(leg)
        groups[name]={'cells':len(keys),'held_memberships':160*len(keys),'direct_CP_legacy_7':leg,'endpoints':ep,'B_endpoint_from_main':B,'B_relative_difference_vs_controls':delta,'G3_equal_cell':gate}
    percell=sum(sum(sum(g.values())for g in v['G3_B_vs_controls_per_cell'].values())for v in cells.values())
    grp=sum(sum(sum(g.values())for g in groups[k]['G3_equal_cell'].values())for k in ('depth4','hash4'))
    assert primary['gates']['G3']['cell_guard_pass']==percell and primary['gates']['G3']['equal_group_guard_pass']==grp
    assert sha(MAIN/'aggregate.json')==primary_hash
    out={'scope':'No-refit independent score of frozen direct control predictions from exact historical observed WAC folds (hash-fold endpoint extension fixed); no R4 or source scorer, no circuit FO3 claims for endpoint-only arms.', 'lock_sha256':sha(HERE/'LOCK.md'),'fold_lock_sha256':sha(HERE/'FOLD_LOCK.json'),'primary_aggregate_sha256':primary_hash,'source_sha256':sha(Path(__file__)),
         'memberships':1280,'folds':8,'all_mask_and_input_hashes_match':True,'source_contexts_unchanged':True,'numeric_fields_compared_primary':field_count,'numeric_fields_compared_archived':old_members,'max_abs_differences':maxs,'G3_cell_check_pass_total':[percell,48],'G3_group_check_pass_total':[grp,12],'cells':cells,'groups':groups}
    with (HERE/'aggregate.json').open('x')as z:json.dump(out,z,indent=2,allow_nan=False);z.write('\n')
    print(json.dumps({'primary_fields':field_count,'archive_fields':old_members,'max_diff':maxs,'G3_cell':percell,'G3_group':grp,'group_endpoints':{k:{arm:{q:v[q]for q in ('Ion_MARE','Ioff_log_MAE','Ion_p95_abs_log','Ioff_p95_abs_log')}for arm,v in g['endpoints'].items()}for k,g in groups.items()}},allow_nan=False))
if __name__=='__main__':main()
