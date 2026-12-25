"""Independently evaluate fixed OOF response interpretation, no predictor fit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from collections import Counter
import argparse,hashlib,json
import numpy as np,pandas as pd
from scipy.stats import t,kendalltau
HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
KIT=next((BASE/'track1_in/extracted').iterdir())
PRIOR=HERE.parent/'observed_strata_association_20261226'/'aggregate.json'
HANDOFF=HERE.parent/'task1_oof_endpoint_handoff_20261227'/'PRIVATE_HELD_ENDPOINTS_NOT_SUBMISSION.csv'
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
IND=[0,2,3,4,5,7]; PRIMARY=[GEO[i] for i in IND]
OUT={'I_low_full_drain':('Id_vg0.325_vd0.650','Id_lowgate_A'),
     'I_high_full_drain':('Id_vg0.65_vd0.650','Ion_A'),
     'Cgg_high_gate':('Cgg_vd0_vg0.65','Cgg_F')}
CELLS=[('lowV_thick',False,False),('lowV_thin',False,True),('highV_thick',True,False),('highV_thin',True,True)]
EDGES={'Vth0_high_minus_low_thick':('lowV_thick','highV_thick'),
       'Vth0_high_minus_low_thin':('lowV_thin','highV_thin'),
       'Tsh_thin_minus_thick_lowV':('lowV_thick','lowV_thin'),
       'Tsh_thin_minus_thick_highV':('highV_thick','highV_thin')}
ARMS=['true','B_RBF','offset_RBF']; MARGIN=.01; TOL=1e-12
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(ok,msg):
    if not bool(ok):raise ValueError(msg)
def absrank(b,ix):
    return [GEO[i] for i in sorted(ix,key=lambda i:(-abs(b[i]),i))]
def supports(x,minimum,cap):
    A=np.c_[np.ones(len(x)),x-x.mean(0)]
    rank=int(np.linalg.matrix_rank(A));cond=float(np.linalg.cond(A));sd=float(x.std(0,ddof=1)[IND].min())
    return A,{'n':len(x),'rank':rank,'condition':cond,'min_ranked_factor_sd_global_units':sd,'passes':bool(len(x)>=minimum and rank==9 and cond<=cap and sd>=.5)}
def fit_qr(A,Y):
    # Independent QR solve rather than archived normal equation inversion.
    Q,R=np.linalg.qr(A,mode='reduced');L=np.linalg.solve(R,Q.T)
    B=L@Y
    H=np.einsum('ij,ij->i',Q,Q)
    require(np.all((H>=0)&(H<1)),'invalid leverage')
    resid=(Y-A@B)/(1-H)[:,None]
    SE=np.sqrt((L*L)@(resid*resid))
    require(np.isfinite(B).all() and np.isfinite(SE).all(),'nonfinite summaries')
    return B[1:],SE[1:]
def named(v):return dict(zip(GEO,map(float,v)))
def jsonread(path):return json.loads(path.read_text())
def values(d,keys):return np.asarray([d[k] for k in keys],float)
def same(a,b):return bool(np.allclose(a,b,rtol=0,atol=TOL))
def improvement(b,o):
    a=np.abs(np.array(b));z=np.abs(np.array(o))
    return {'improved':int((z<a-TOL).sum()),'tied':int((abs(z-a)<=TOL).sum()),'worsened':int((z>a+TOL).sum())}
def err_metrics(v):
    a=np.array(v)
    require(len(a)>0,'empty metric')
    return {'n':len(a),'MAE':float(np.mean(np.abs(a))),'RMSE':float(np.sqrt(np.mean(a*a))),
            'max_abs':float(np.max(np.abs(a))),'signed_mean':float(a.mean())}
def compare_errors(rows):
    b=[r['B_RBF']-r['true'] for r in rows];o=[r['offset_RBF']-r['true'] for r in rows]
    B=err_metrics(b);O=err_metrics(o)
    return {'B_RBF':B,'offset_RBF':O,'delta_MAE_offset_minus_B':O['MAE']-B['MAE'],
            'relative_reduction_MAE':None if B['MAE']==0 else float(1-O['MAE']/B['MAE']),
            'offset_nonincrease_MAE':bool(O['MAE']<=B['MAE']+TOL),'pointwise':improvement(b,o)}
def group_metrics(rows):
    res={'all':compare_errors(rows)}
    res['by_polarity']={p:compare_errors([r for r in rows if r['polarity']==p]) for p in 'np'}
    res['by_endpoint']={o:compare_errors([r for r in rows if r['endpoint']==o]) for o in OUT}
    res['by_pol_endpoint']={p+'_'+o:compare_errors([r for r in rows if r['polarity']==p and r['endpoint']==o]) for p in 'np' for o in OUT}
    return res
def manifest_checks(manifest):
    # Root passes verified manifest via named metadata. Avoid any model/fit loading.
    m=jsonread(manifest)
    return m
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--manifest',required=True,type=Path)
    cli.add_argument('--manifest-hash-key',required=True,help='dotted JSON key for SHA256 of the fixed CSV')
    cli.add_argument('--manifest-parity-key',required=True,help='dotted JSON key for all-success archived parity boolean')
    args=cli.parse_args()
    require((HERE/'LOCK.md').exists() and not (HERE/'aggregate.json').exists(),'missing lock or existing output')
    manifest=manifest_checks(args.manifest)
    def get(key):
        x=manifest
        for k in key.split('.'):x=x[k]
        return x
    require(get(args.manifest_hash_key)==sha(HANDOFF),'handoff SHA mismatch')
    require(get(args.manifest_parity_key) is True,'primary archived parity does not pass')
    h=pd.read_csv(HANDOFF,float_precision='round_trip',dtype={'design_id':str,'type':str})
    expected_cols={'design_id','type','fold'}|{a+'_'+v[1] for a in ARMS for v in OUT.values()}
    require(expected_cols.issubset(h.columns) and len(h)==2400 and set(h.type)=={'n','p'} and not h.duplicated(['type','design_id']).any(),'handoff schema/row/ID mismatch')
    prior=jsonread(PRIOR)
    allcells={};aledges={};sl=[];sls8=[];ed=[];rn=[];sw=[];input_audit={}
    max_b=max_se=max_con=max_half=max_embedded=0.
    for p in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id','type',*GEO,*[v[0] for v in OUT.values()]],dtype={'design_id':str,'type':str})
        require(len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all() and not d[GEO].duplicated().any(),'invalid supplied geometry')
        pv=h.loc[h.type==p].set_index('design_id');require(len(pv)==1200 and set(pv.index)==set(d.design_id),'ID mismatch')
        pv=pv.loc[list(d.design_id)]
        expect=np.empty(1200,int)
        order=sorted(range(len(d)),key=lambda i:hashlib.sha256(f"ASK2027-Task1-OOF-v1:{p}:{d.design_id.iloc[i]}".encode()).digest())
        expect[order]=np.arange(1200)%5
        require(np.array_equal(expect,pv.fold.to_numpy()) and np.array_equal(np.bincount(expect),np.full(5,240)),'historical OOF fold mismatch')
        x=d[GEO].to_numpy(float);require(np.isfinite(x).all() and (x.std(0,ddof=1)>0).all(),'invalid geometry values')
        x=(x-x.mean(0))/x.std(0,ddof=1)
        y0=d[[v[0] for v in OUT.values()]].to_numpy(float)
        yhad={a:pv[[a+'_'+v[1] for v in OUT.values()]].to_numpy(float) for a in ARMS}
        require(all(np.isfinite(y).all() and (y>0).all() for y in [y0,*yhad.values()]),'invalid positive endpoints')
        rerr=float(np.max(np.abs(yhad['true']-y0)/y0));require(rerr<=5e-15,'embedded label mismatch')
        max_embedded=max(max_embedded,rerr)
        yy=np.log10(np.concatenate([y0,yhad['B_RBF'],yhad['offset_RBF']],axis=1))
        allcells[p]={};input_audit[p]={'train_rows':len(d),'held_unique':len(pv),'fold_counts':np.bincount(expect).tolist(),'embedded_actual_max_rel':rerr,'source_sha256':sha(KIT/'data'/f'device_train_{p}.csv')}
        seen=[]
        for c,high,thin in CELLS:
            ix=np.flatnonzero(((d.Vth0>=.45).to_numpy()==high)&((d.Tsh<=5.5).to_numpy()==thin));seen.extend(ix)
            hs=sorted(ix,key=lambda i:hashlib.sha256(('ASK2027_observed_assoc_v1:'+d.design_id.iloc[i]).encode()).hexdigest())
            A,sup=supports(x[ix],60,10); halves=[np.array(hs[::2]),np.array(hs[1::2])]
            hh=[supports(x[j],30,20) for j in halves]
            require(sup['passes'] and all(q[1]['passes'] for q in hh),'prespecified support gate failure')
            old=prior['cells'][p][c]
            for new,previous in [(sup,old['input_support'])]+[(a[1],b) for a,b in zip(hh,old['hash_half_input_support'])]:
                require(new['n']==previous['n'] and new['rank']==previous['rank'] and new['passes']==previous['passes'] and same([new['condition'],new['min_ranked_factor_sd_global_units']],[previous['condition'],previous['min_ranked_factor_sd_global_units']]),'historical support mismatch')
            B,S=fit_qr(A,yy[ix]);BH=[fit_qr(aa,yy[ii])[0] for (aa,_),ii in zip(hh,halves)]
            crit=float(t.ppf(1-.05/(2*144),df=len(ix)-9))
            res={}
            for j,o in enumerate(OUT):
                entry={}
                for k,arm in enumerate(ARMS):
                    col=k*3+j;bb=B[:,col];ss=S[:,col];bbh=[q[:,col] for q in BH]
                    rank=absrank(bb,IND);winner=GEO.index(rank[0])
                    lo=np.maximum(0,np.abs(bb)-crit*ss);hi=np.abs(bb)+crit*ss
                    mar=float(lo[winner]-max(hi[i] for i in IND if i!=winner))
                    h_rank=[absrank(b,IND) for b in bbh]
                    rob=rank[0] if mar>=MARGIN and all(q[0]==rank[0] for q in h_rank) else None
                    entry[arm]={'coefficients':named(bb),'HC3_SE':named(ss),'primary_rank':rank,'full8_rank':absrank(bb,list(range(8))),
                                'half_coefficients':[named(a) for a in bbh],'half_ranks':h_rank,'robust_winner':rob,'margin':mar}
                ref=old['outputs'][o];actual=entry['true']
                max_b=max(max_b,float(np.max(np.abs(values(actual['coefficients'],GEO)-values(ref['coefficients'],GEO)))))
                max_se=max(max_se,float(np.max(np.abs(values(actual['HC3_SE'],GEO)-values(ref['HC3_SE'],GEO)))))
                max_half=max(max_half,max(float(np.max(np.abs(values(a,GEO)-values(b,GEO)))) for a,b in zip(actual['half_coefficients'],ref['hash_halves_coefficients'])))
                require(max(max_b,max_se,max_half)<=TOL and actual['primary_rank']==ref['primary_rank'] and actual['full8_rank']==ref['descriptive_full8_rank'] and actual['half_ranks']==ref['hash_halves_primary_ranks'] and actual['robust_winner']==ref['dominant_factor_certified_working_assumptions'] and same([actual['margin']],[ref['top_minus_max_competitor_interval_margin']]),'actual observed coefficients/rank fingerprint mismatch')
                ar={'polarity':p,'cell':c,'endpoint':o,'actual_top':actual['primary_rank'][0],'actual_robust':actual['robust_winner']}
                for arm in ARMS[1:]:
                    r=entry[arm];tau=float(kendalltau(values(actual['coefficients'],PRIMARY).__abs__(),values(r['coefficients'],PRIMARY).__abs__()).statistic)
                    require(np.isfinite(tau),'undefined Kendall tau')
                    ar[arm]={'top':r['primary_rank'][0],'robust':r['robust_winner'],'tau_b':tau}
                rn.append(ar)
                for k in GEO:
                    e={'polarity':p,'endpoint':o,'cell':c,'factor':k,**{a:entry[a]['coefficients'][k] for a in ARMS}}
                    sls8.append(e)
                    if k in PRIMARY:sl.append(e)
                res[o]=entry
            allcells[p][c]={'support':sup,'half_support':[q[1] for q in hh],'outcomes':res}
        require(sorted(seen)==list(range(1200)),'non-exhaustive strata')
        require([q['support']['n'] for q in allcells[p].values()]==([711,239,189,61] if p=='n' else [708,250,179,63]),'stratum membership mismatch')
        aledges[p]={}
        for k,(c0,c1) in EDGES.items():
            u,v=allcells[p][c0],allcells[p][c1]
            crit=float(t.ppf(1-.05/(2*144),df=min(u['support']['n']-9,v['support']['n']-9)))
            aledges[p][k]={}
            for o in OUT:
                groups={};rs={'polarity':p,'edge':k,'endpoint':o}
                for a in ARMS:
                    q0,q1=u['outcomes'][o][a],v['outcomes'][o][a];w0,w1=q0['robust_winner'],q1['robust_winner']
                    rs[a]=[w0,w1] if w0 and w1 and w0!=w1 else None
                sw.append(rs)
                require(rs['true']==prior['adjacent_edges'][p][k]['outputs'][o]['material_robust_rank_switch'],'actual robust switch mismatch')
                for f in PRIMARY:
                    r={'polarity':p,'endpoint':o,'edge':k,'factor':f};groups[f]={}
                    for a in ARMS:
                        q0,q1=u['outcomes'][o][a],v['outcomes'][o][a];di=q1['coefficients'][f]-q0['coefficients'][f]
                        lo=float(abs(di)-crit*np.hypot(q0['HC3_SE'][f],q1['HC3_SE'][f]))
                        half=[i[f]-j[f] for i,j in zip(q1['half_coefficients'],q0['half_coefficients'])]
                        gate=bool(lo>=MARGIN and all(np.sign(b)==np.sign(di) and np.sign(b)!=0 for b in half))
                        r[a]=di;r[a+'_gate']=gate;groups[f][a]={'difference':di,'simultaneous_lower':lo,'half_difference':half,'working_gate':gate}
                    ref=prior['adjacent_edges'][p][k]['outputs'][o]['contrasts'][f];actual=groups[f]['true']
                    max_con=max(max_con,abs(actual['difference']-ref['slope_difference_after_minus_before']),abs(actual['simultaneous_lower']-ref['abs_difference_simultaneous_lower_signed']),float(np.max(np.abs(np.array(actual['half_difference'])-np.array(ref['hash_half_differences'])))))
                    require(max_con<=TOL and actual['working_gate']==ref['material_heterogeneity_working_gate'],'actual observed edge fingerprint mismatch')
                    ed.append(r)
                aledges[p][k][o]=groups
    require(len(sl)==len(ed)==144 and len(rn)==len(sw)==24 and len(sls8)==192,'unexpected count')
    def direction_agreement(rows,a):return sum(int(np.sign(r[a])==np.sign(r['true'])) for r in rows)
    mat=[r for r in ed if r['true_gate']]
    observed_robust=[r for r in rn if r['actual_robust'] is not None]
    observed_switch=[r for r in sw if r['true'] is not None]
    directions={}
    for a in ARMS[1:]:
        dirs={
            'all_slope_sign':direction_agreement(sl,a),'all_slope_count':len(sl),
            'abs_slope_ge_margin_sign':direction_agreement([r for r in sl if abs(r['true'])>=MARGIN],a),'abs_slope_ge_margin_count':sum(abs(r['true'])>=MARGIN for r in sl),
            'all_contrast_sign':direction_agreement(ed,a),'all_contrast_count':len(ed),
            'descriptive_top_matches':sum(r[a]['top']==r['actual_top'] for r in rn),'descriptive_top_count':len(rn),
            'rank_tau_b_mean':float(np.mean([r[a]['tau_b'] for r in rn])),
            'actual_robust_winner_same':sum(r[a]['robust']==r['actual_robust'] for r in observed_robust),
            'actual_robust_winner_count':len(observed_robust),
            'actual_robust_winner_missed':sum(r[a]['robust'] is None for r in observed_robust),
            'contradictory_robust_winner':sum(r[a]['robust'] is not None and r[a]['robust']!=r['actual_robust'] for r in observed_robust),
            'extra_robust_winner_observed_undefined':sum(r[a]['robust'] is not None and r['actual_robust'] is None for r in rn),
            'robust_switch_recovery':sum(r[a]==r['true'] for r in observed_switch),
            'observed_robust_switch_count':len(observed_switch),
            'additional_robust_switch_observed_undefined':sum(r[a] is not None and r['true'] is None for r in sw),
            'actual_material_direction':direction_agreement(mat,a),'actual_material_count':len(mat),
            'actual_material_gate_same_sign':sum(int(r[a+'_gate'] and np.sign(r[a])==np.sign(r['true'])) for r in mat),
            'material_gate_not_recovered':sum(not(r[a+'_gate'] and np.sign(r[a])==np.sign(r['true'])) for r in mat),
            'material_opposite_sign':sum(int(np.sign(r[a])==-np.sign(r['true'])) for r in mat),
            'additional_material_gate_observed_undefined':sum(r[a+'_gate'] and not r['true_gate'] for r in ed)}
        directions[a]=dirs
    slerr=group_metrics(sl);ederr=group_metrics(ed)
    gr={
        'slope_MAE_strictly_improved':slerr['all']['delta_MAE_offset_minus_B']<0,
        'contrast_MAE_strictly_improved':ederr['all']['delta_MAE_offset_minus_B']<0,
        'all_six_slope_groups_nonincrease':all(x['offset_nonincrease_MAE'] for x in slerr['by_pol_endpoint'].values()),
        'all_six_contrast_groups_nonincrease':all(x['offset_nonincrease_MAE'] for x in ederr['by_pol_endpoint'].values())}
    for x in ['actual_robust_winner_same','actual_material_direction','actual_material_gate_same_sign']:
        gr['no_loss_'+x]=directions['offset_RBF'][x]>=directions['B_RBF'][x]
    for e in mat:
        for a in ARMS[1:]:e[a+'_to_actual_ratio']=e[a]/e['true']
    joint=[]
    for e in mat:
        if e['polarity']!='n':continue
        peer=[r for r in mat if r['polarity']=='p' and all(e[k]==r[k] for k in ['edge','endpoint','factor'])]
        if peer and np.sign(e['true'])==np.sign(peer[0]['true']):joint.append({'n':e,'p':peer[0]})
    summary={'scope':'paired historical TRAIN OOF descriptive interpretation, not causal or independent physical validation',
       'actual_fingerprint_max_abs':{'coefficients':max_b,'HC3_SE':max_se,'half_coefficients':max_half,'contrast_summary':max_con,'embedded_actual_relative':max_embedded},
       'support_counts_by_cell':{p:{k:v['support']['n'] for k,v in d.items()} for p,d in allcells.items()},
       'slopes_primary':slerr,'contrasts_primary':ederr,'slopes_all8_secondary':group_metrics(sls8),'directions':directions,
       'observed_material_edges':mat,'observed_bilateral_material_same_sign':joint,'robust_winner_examples':rn,'robust_switches':sw,
       'descriptive_practical_screen':gr,'all_pass':all(gr.values()),
       'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md'),
       'prior_observed_aggregate_sha256':sha(PRIOR),'handoff_csv_sha256':sha(HANDOFF),'primary_manifest_sha256':sha(args.manifest),'input_audit':input_audit}
    details={**summary,'all_cell_results':allcells,'all_edge_results':aledges,'primary_slopes':sl,'primary_adjacent_contrasts':ed}
    (HERE/'aggregate.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    (HERE/'compact.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'all_pass':summary['all_pass'],'gates':gr,'slopes':slerr['all'],'contrasts':ederr['all'],'directions':directions,'fingerprint':summary['actual_fingerprint_max_abs']},indent=2,allow_nan=False))
if __name__=='__main__': main()
