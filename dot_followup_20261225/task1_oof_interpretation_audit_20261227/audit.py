"""Observe interpretation fidelity of previously fitted held endpoints; no surrogate fit."""
import os,sys,json,hashlib,math
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
sys.path[:0]=[str(BASE/'nominal_global_association_20261226'),str(BASE/'task2_observed_partial_association_20261226')]
import association as ga
import observed_partial as pa
DATA=ga.KIT/'data'
HAND=BASE/'task1_oof_endpoint_handoff_20261227'
MODEL=('true','B_RBF','offset_RBF')
GLOBAL_OUT=ga.OUT[:3]
GLOBAL_SUFFIX=['logIoff','Ion_A','Cgg_F']
ADJ_SUFFIX=['logIoff','logIon','Id_lowgate_A','Cgg_F']
ALLRESP=dict(logIoff='logId_vd0.65_vg0.00',logIon='logId_vd0.65_vg0.65',Ion_A='Id_vg0.65_vd0.650',Id_lowgate_A='Id_vg0.325_vd0.650',Cgg_F='Cgg_vd0_vg0.65')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def wr(p,obj):
    with p.open('x',encoding='utf8')as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
def fold(d,p):
    n=len(d);o=sorted(range(n),key=lambda j:hashlib.sha256(f'ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[j]}'.encode()).digest())
    z=np.empty(n,int);z[o]=np.arange(n)%5
    assert np.array_equal(np.bincount(z,minlength=5),np.full(5,240))
    return z
def hash_names(q):return hashlib.sha256(json.dumps([str(v)for v in q],separators=(',',':')).encode()).hexdigest()
def prepare():
    result={}
    for p in 'np':
        f=DATA/f'device_train_{p}.csv'
        d=pd.read_csv(f,usecols=['design_id','type',*ga.F],dtype={'design_id':str,'type':str})
        assert len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all()and not d[ga.F].duplicated().any()
        z=fold(d,p);x=d[ga.F].to_numpy();order=np.concatenate([np.flatnonzero(z==j)for j in range(5)])
        for j in range(5):
            h=z==j;assert set(map(tuple,x[h])).isdisjoint(map(tuple,x[~h]))and set(d.design_id[h]).isdisjoint(d.design_id[~h])
        X,ms,r=pa.masks(d)
        assert {k:int(v.sum())for k,v in ms.items()}==pa.expected[p]
        result[p]={'raw_input_sha256':sha(f),'ordered_held_membership_sha256':hash_names(d.design_id.to_numpy()[order]),'fold_counts':np.bincount(z).tolist(),'adjusted_group_counts':pa.expected[p]}
    wr(HERE/'INPUT_LOCK.json',dict(scope='Geometry/ID only; frozen prior masks and expected order before primary prediction read',lock_sha256=sha(HERE/'LOCK.md'),p=result))
    print('Geometry-only lock 2400 IDs × exact old folds and groups; no responses parsed')
def delta(a,b):
    if isinstance(a,dict):
        assert isinstance(b,dict)and set(a)==set(b),(set(a),set(b))
        return max((delta(a[k],b[k])for k in a),default=0.)
    if isinstance(a,list):
        assert isinstance(b,list)and len(a)==len(b)
        return max((delta(x,y)for x,y in zip(a,b)),default=0.)
    if isinstance(a,bool)or isinstance(a,(int,str))or a is None:
        assert a==b,(a,b)
        return 0.
    assert math.isfinite(a)and math.isfinite(b)
    return abs(a-b)
def glob_one(x,y,p):
    # y has three directly observed endpoint columns per method, common draws.
    lmask=(43-x[:,ga.F.index('Lg')]-2*x[:,ga.F.index('Tsp')]>=10)
    assert lmask.sum()==pa.expected[p]['full']
    raw=ga.rho(x,y);legal=ga.rho(x[lmask],y[lmask]);eta=ga.eta_corrected(x,y)
    rng=np.random.default_rng(ga.SEED[p]);draws=np.empty((ga.BOOT,8,y.shape[1]));ranks=np.empty_like(draws,dtype=int)
    for i in range(ga.BOOT):
        q=rng.integers(0,len(x),size=len(x))
        rr=ga.rho(x[q],y[q]);draws[i]=rr;ranks[i]=ga.ranks(abs(rr))
    out={}
    idx7=[i for i,f in enumerate(ga.F)if f!='W']
    for a,m in enumerate(MODEL):
        o={}
        for j,n in enumerate(GLOBAL_OUT):
            c=a*3+j;r=raw[:,c];ix=np.argsort(-abs(r),kind='stable');win,run=ix[:2]
            freq=float((ranks[:,win,c]==1).mean());lo,hi=np.quantile(draws[:,win,c],[.025,.975])
            rank7=[f for f in ga.ordered(abs(r))if f!='W']
            b7=np.argsort(-abs(draws[:,idx7,c]),axis=1,kind='stable')[:,0]
            w7=idx7.index(ga.F.index(rank7[0]))
            o[n]={'full_order_abs_rho':ga.ordered(abs(r)),'knob7_order_abs_rho':rank7,'rank7_top1_resample_frequency':float((b7==w7).mean()),'full_winner':ga.F[win],'runner_up':ga.F[run],
                  'winner_top1_frequency':freq,'winner_outranks_runner_frequency':float((abs(draws[:,win,c])>abs(draws[:,run,c])).mean()),
                  'full_top1_descriptive_gate':bool(abs(r[win])>=.15 and freq>=.9 and lo*hi>0),'full_exact_abs_ties_count':int(len(r)-len(np.unique(abs(r)))),
                  'legal_subset_order_abs_rho':ga.ordered(abs(legal[:,c])),'binned_adjusted_eta2_order':ga.ordered(eta[:,c]),
                  'by_feature':{f:{'signed_rho':float(r[i]),'row_bootstrap_rho_quantiles':np.quantile(draws[:,i,c],[.025,.5,.975]).tolist(),
                  'rank_quantiles':np.quantile(ranks[:,i,c],[.025,.5,.975],method='nearest').astype(int).tolist(),'top1_frequency':float((ranks[:,i,c]==1).mean()),'top3_frequency':float((ranks[:,i,c]<=3).mean()),
                  'legal_subset_rho':float(legal[i,c]),'binned_adjusted_eta2':float(eta[i,c])}for i,f in enumerate(ga.F)}}
        out[m]=o
    return out
def compare_order(old,new,names):
    return dict(top1_match=old[0]==new[0],top3_overlap=len(set(old[:3])&set(new[:3])),exact_order_match=old==new,
                rank_spearman=float(spearmanr([old.index(k)for k in names],[new.index(k)for k in names]).statistic))
def compare_point(a,b,ao,bo,names):
    d=np.abs(a-b);r=compare_order(ao,bo,names)
    return dict(**r,mean_abs_difference=float(d.mean()),max_abs_difference=float(d.max()),sign_matches=int(np.sum(np.sign(a)==np.sign(b))),effects=len(a))
def glob_compare(t,q):
    z={}
    for resp,a in t.items():
        b=q[resp];out={}
        for label,key,ordering in [('full','signed_rho','full_order_abs_rho'),('legal','legal_subset_rho','legal_subset_order_abs_rho')]:
            v=np.array([a['by_feature'][k][key]for k in ga.F]);w=np.array([b['by_feature'][k][key]for k in ga.F])
            out[label]=compare_point(v,w,a[ordering],b[ordering],ga.F)
        out['eta2_order_comparison']=compare_order(a['binned_adjusted_eta2_order'],b['binned_adjusted_eta2_order'],ga.F)
        act_stable=[];match=both_stable=0
        def is_stable(v):
            lo,_,hi=v['row_bootstrap_rho_quantiles']
            return abs(v['signed_rho'])>=.15 and lo*hi>0
        for k in ga.F:
            f,g=a['by_feature'][k],b['by_feature'][k]
            if is_stable(f):
                act_stable.append(k)
                ok=np.sign(f['signed_rho'])==np.sign(g['signed_rho'])
                match+=int(ok);both_stable+=int(ok and is_stable(g))
        out['actual_material_stable_count']=len(act_stable);out['material_stable_sign_match']=match;out['material_stable_both_match']=both_stable
        out['actual_winner_gate']=a['full_top1_descriptive_gate'];out['predicted_winner_gate']=b['full_top1_descriptive_gate'];out['actual_gated_winner_preserved']=a['full_top1_descriptive_gate']and b['full_top1_descriptive_gate']and a['full_winner']==b['full_winner']
        out['actual_winner']=a['full_winner'];out['predicted_winner']=b['full_winner']
        out['winner_top1_freq_actual']=a['winner_top1_frequency'];out['winner_top1_freq_pred']=b['winner_top1_frequency']
        z[resp]=out
    return z
def adj_one(d,y,p):
    X,groups,r=pa.masks(d)
    assert {k:int(v.sum())for k,v in groups.items()}==pa.expected[p]
    broad_sd=y[groups['full']].std(0);assert (broad_sd>0).all()
    q={g:pa.for_group(X[m],y[m],d.design_id.to_numpy()[m],broad_sd,r[m])for g,m in groups.items()}
    return {'groups':q,'primary_secondary_contrasts':{g:pa.contrast(q['full'],q[g])for g in ('r065','r075','r085')}}
def adj_compare(a,b):
    o={};con={}
    for g,t in a['groups'].items():
        q=b['groups'][g]
        assert t['support']==q['support']
        if not t['support']['supported']:
            o[g]={'status':'ABSTAIN'};continue
        v={}
        for k,x in t['effects'].items():
            y=q['effects'][k]
            u=np.array([x['signed_step_log10'][k2]for k2 in pa.knobs]);w=np.array([y['signed_step_log10'][k2]for k2 in pa.knobs])
            z=compare_point(u,w,x['rank_abs'],y['rank_abs'],pa.knobs)
            actual_material=[j for j,k2 in enumerate(pa.knobs)if x['stable_sign'][k2]and x['all_delete_abs_range_sd'][k2][0]>=.05]
            both=[j for j in actual_material if np.sign(u[j])==np.sign(w[j])]
            stab=[j for j in both if y['stable_sign'][pa.knobs[j]]]
            mat=[j for j in stab if y['all_delete_abs_range_sd'][pa.knobs[j]][0]>=.05]
            z.update(actual_stable_material_count=len(actual_material),actual_stable_material_sign_preserved=len(both),preserved_and_pred_stable=len(stab),preserved_and_pred_material=len(mat),
                     actual_stable_top3=x['stable_top3_under_deletion'],pred_stable_top3=y['stable_top3_under_deletion'],stable_top3_same_set=bool(set(x['rank_abs'][:3])==set(y['rank_abs'][:3])and x['stable_top3_under_deletion']and y['stable_top3_under_deletion']),
                     stable_sign_flag_matches=sum(x['stable_sign'][k2]==y['stable_sign'][k2]for k2 in pa.knobs),by_factor_abs_error={k2:float(abs(u[j]-w[j]))for j,k2 in enumerate(pa.knobs)})
            v[k]=z
        o[g]=v
    for g,x in a['primary_secondary_contrasts'].items():
        y=b['primary_secondary_contrasts'][g]
        if x.get('status')=='ABSTAIN':
            assert y.get('status')=='ABSTAIN';con[g]={'status':'ABSTAIN'};continue
        con[g]={}
        for k,u in x.items():
            v=y[k]
            def as_sets(key):
                if key=='stable_material_sign_reversals':A=set(u[key]);B=set(v[key])
                else:
                    A={(i['knob'],i['direction'])for i in u[key]};B={(i['knob'],i['direction'])for i in v[key]}
                return dict(actual=len(A),predicted=len(B),shared=len(A&B),missed=len(A-B),extra=len(B-A))
            con[g][k]={q:as_sets(q)for q in ('stable_material_sign_reversals','stable_material_magnitude_changes')}
    return {'groups':o,'contrasts':con}

def aggregate_comparison(comparisons,m):
    from itertools import chain
    g=[v for p in 'np'for v in comparisons[p][m]['global'].values()]
    aslots=[v for p in 'np'for gname,d in comparisons[p][m]['adjusted']['groups'].items()if d.get('status')!='ABSTAIN'for v in d.values()]
    def rank_summary(x):
        return dict(cells=len(x),top1_match=sum(q['top1_match']for q in x),top3_overlap=sum(q['top3_overlap']for q in x),top3_slots=3*len(x),
                    exact_order_matches=sum(q['exact_order_match']for q in x),mean_rank_spearman=float(np.mean([q['rank_spearman']for q in x])),
                    mean_abs_coefficient_difference=float(np.mean([q['mean_abs_difference']for q in x])),max_abs_coefficient_difference=max(q['max_abs_difference']for q in x),
                    sign_matches=sum(q['sign_matches']for q in x),effects=sum(q['effects']for q in x))
    sg={label:rank_summary([v[label]for v in g])for label in ('full','legal')}
    sg['eta2']=dict(top1_matches=sum(v['eta2_order_comparison']['top1_match']for v in g),top3_overlap=sum(v['eta2_order_comparison']['top3_overlap']for v in g),cells=len(g))
    sg['actual_stable_sign']={k:sum(v[k]for v in g)for k in ('actual_material_stable_count','material_stable_sign_match','material_stable_both_match')}
    sg['winner_gates']={k:sum(v[k]for v in g)for k in ('actual_winner_gate','predicted_winner_gate','actual_gated_winner_preserved')}
    sa=rank_summary(aslots)
    sa['stability']={k:sum(v[k]for v in aslots)for k in ('actual_stable_material_count','actual_stable_material_sign_preserved','preserved_and_pred_stable','preserved_and_pred_material','actual_stable_top3','pred_stable_top3','stable_top3_same_set','stable_sign_flag_matches')}
    cslots=[v for p in 'np'for gname,d in comparisons[p][m]['adjusted']['contrasts'].items()if d.get('status')!='ABSTAIN'for v in d.values()]
    sa['contrast_fidelity']={name:{k:sum(v[name][k]for v in cslots)for k in ('actual','predicted','shared','missed','extra')}for name in ('stable_material_sign_reversals','stable_material_magnitude_changes')}
    return dict(global_summary=sg,adjusted_summary=sa)
def score():
    lock=load(HERE/'INPUT_LOCK.json');assert lock['lock_sha256']==sha(HERE/'LOCK.md')
    pp=HAND/'PRIVATE_HELD_ENDPOINTS_NOT_SUBMISSION.csv';man=load(HAND/'PRIVATE_HANDOFF_MANIFEST.json');pr=load(HAND/'aggregate.json')
    assert man['fit_archive_parity'] and sha(pp)==man['file_sha256'] and pp.stat().st_size==man['file_bytes']and man['row_count']==2400
    assert pr['archive_parity']['max_abs_difference']==0 and pr['legacy_base_prior_match_max_abs']==0 and pr['exact_truth_and_fold_alignment']and pr['numeric_roundtrip_exact']
    assert pr['source_sha256']==sha(HAND/'replay.py')and pr['lock_sha256']==sha(HAND/'LOCK.md')
    assert all(sha(Path(k))==v for k,v in man['source_inputs_sha256'].items())
    oldg=load(BASE/'nominal_global_association_20261226/aggregate.json');olda=load(BASE/'task2_observed_partial_association_20261226/aggregate.json')
    assert ga.sha(Path(ga.__file__))==oldg['source_sha256']and ga.sha(Path(ga.__file__).parent/'LOCK.md')==oldg['lock_sha256']
    assert sha(Path(pa.__file__))==olda['code_sha256']and sha(Path(pa.__file__).parent/'LOCK.md')==olda['lock_sha256']
    cols=['design_id','type','fold',*[f'{m}_{s}'for m in MODEL for s in ALLRESP]]
    with pp.open()as f:assert f.readline().rstrip('\n\r').split(',')==man['columns']
    d0=pd.read_csv(pp,usecols=cols,dtype={'design_id':str,'type':str},float_precision='round_trip')
    assert len(d0)==2400 and not d0[['type','design_id']].duplicated().any()
    assert hashlib.sha256('\n'.join(f'{r.type}:{r.design_id}:{r.fold}'for r in d0[['type','design_id','fold']].itertuples(index=False)).encode()).hexdigest()==man['key_fold_order_sha256']
    assert d0.type.to_list()==['n']*1200+['p']*1200
    allrep={};comp={};parity={}
    for p in 'np':
        f=DATA/f'device_train_{p}.csv';assert lock['p'][p]['raw_input_sha256']==sha(f)==man['source_inputs_sha256'][str(f.resolve())]
        d=pd.read_csv(f,usecols=['design_id','type',*ga.F,*ALLRESP.values()],dtype={'design_id':str,'type':str})
        z=fold(d,p);order=np.concatenate([np.flatnonzero(z==j)for j in range(5)])
        a=d0.loc[d0.type.eq(p)].reset_index(drop=True)
        assert hash_names(d.design_id.to_numpy()[order])==lock['p'][p]['ordered_held_membership_sha256']
        assert np.array_equal(a.design_id,d.design_id.to_numpy()[order])and np.array_equal(a.fold.to_numpy(),z[order])
        v=a.set_index('design_id').loc[d.design_id].reset_index()
        assert np.array_equal(v.design_id,d.design_id)and np.array_equal(v.fold,z)
        for suffix,col in ALLRESP.items():
            assert np.array_equal(v['true_'+suffix].to_numpy(float),d[col].to_numpy(float)),('actual endpoint mismatch',p,suffix)
        gs=[];adj={}
        for m in MODEL:
            values=v[[m+'_'+s for s in ALLRESP]].to_numpy(float)
            assert np.isfinite(values).all()and (v[[m+'_'+s for s in ('Ion_A','Id_lowgate_A','Cgg_F')]].to_numpy(float)>0).all()
            gs.append(v[[m+'_'+s for s in GLOBAL_SUFFIX]].to_numpy(float))
            yy=v[[m+'_'+s for s in ADJ_SUFFIX]].to_numpy(float)
            yy[:,2:]=np.log10(yy[:,2:]);adj[m]=adj_one(d,yy,p)
        glo=glob_one(d[ga.F].to_numpy(float),np.column_stack(gs),p)
        gdelta=delta(ga.input_diag(d[ga.F].to_numpy(float)),oldg['by_polarity'][p]['input_diag'])
        for k in GLOBAL_OUT:gdelta=max(gdelta,delta(glo['true'][k],oldg['by_polarity'][p]['outcomes'][k]))
        adel=delta(adj['true'],olda['model_association'][p])
        assert max(gdelta,adel)<=1e-10,(gdelta,adel)
        parity[p]={'actual_global_scope_3_endpoint_parity_max_abs':gdelta,'actual_adjusted_prior_parity_max_abs':adel,'true_endpoint_arrays_exact':True,'row_fold_alignment_exact':True,'old_group_counts_same':True}
        allrep[p]={'global':glo,'adjusted':adj}
        comp[p]={m:{'global':glob_compare(glo['true'],glo[m]),'adjusted':adj_compare(adj['true'],adj[m])}for m in MODEL[1:]}
        print(p,'actual prior parity',parity[p],flush=True)
    summ={m:aggregate_comparison(comp,m)for m in MODEL[1:]}
    out={'scope':'Held OOF prediction interpretation fidelity vs provided synthetic nominal observations. Descriptive associations not physical causality, no candidate change or surrogate refit, no Vtsat noisy extracted CP included.', 'lock_sha256':sha(HERE/'LOCK.md'),'input_lock_sha256':sha(HERE/'INPUT_LOCK.json'),'source_sha256':sha(Path(__file__)),'primary_manifest_sha256':sha(HAND/'PRIVATE_HANDOFF_MANIFEST.json'),'primary_handoff_integrity_verified':True,'primary_archived_prediction_parity':pr['archive_parity'],'actual_prior_parity':parity,'all_per_polarity_association_records':allrep,'comparisons':comp,'summary_by_model':summ}
    assert sha(pp)==man['file_sha256']
    wr(HERE/'aggregate.json',out);print(json.dumps(summ,allow_nan=False),flush=True)
if __name__=='__main__':score()
