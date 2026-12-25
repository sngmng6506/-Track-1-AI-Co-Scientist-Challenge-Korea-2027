"""Direct supplied nominal-response association characterization. No predictions."""
from pathlib import Path
import hashlib, json, os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np,pandas as pd
from scipy.stats import t

HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
KIT=next((BASE/'track1_in/extracted').iterdir())
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
PRIMARY=['Lg','Tis','Tsp','ksp','logN','W']
IND=[GEO.index(k) for k in PRIMARY]
OUT={'I_low_full_drain':'Id_vg0.325_vd0.650','I_high_full_drain':'Id_vg0.65_vd0.650','Cgg_high_gate':'Cgg_vd0_vg0.65'}
CELLS=[('lowV_thick',False,False),('lowV_thin',False,True),('highV_thick',True,False),('highV_thin',True,True)]
EDGES={'Vth0_high_minus_low_thick':('lowV_thick','highV_thick'),
       'Vth0_high_minus_low_thin':('lowV_thin','highV_thin'),
       'Tsh_thin_minus_thick_lowV':('lowV_thick','lowV_thin'),
       'Tsh_thin_minus_thick_highV':('highV_thick','highV_thin')}
HASH='ASK2027_observed_assoc_v1:'
MARGIN=.01
NCOEF=144
NCON=144
def need(c,m):
    if not bool(c):raise ValueError(m)
def top(b,subset):
    return [GEO[i] for i in sorted(subset,key=lambda i:(-abs(b[i]), i))]
def design(x,minimum,cap):
    n=len(x); A=np.c_[np.ones(n),x-x.mean(0)]
    support={'n':n,'rank':int(np.linalg.matrix_rank(A)),'condition':float(np.linalg.cond(A)),
             'min_ranked_factor_sd_global_units':float(np.min(x.std(0,ddof=1)[IND]))}
    support['passes']=bool(n>=minimum and support['rank']==9 and support['condition']<=cap and support['min_ranked_factor_sd_global_units']>=.5)
    return A,support
def fit(A,y):
    # Residuals are used only to compute robust coefficient covariance.
    # No row-level fit/prediction vector emitted or evaluated.
    N=len(A); AI=np.linalg.inv(A.T@A)
    B=AI@A.T
    beta=B@y
    res=y-A@beta
    h=np.sum(A*(A@AI),axis=1)
    need(np.all((h>=0)&(h<1)),'singular HC3 leverage')
    R=res/(1-h)[:,None]
    se=np.sqrt((B**2)@(R**2))
    need(np.isfinite(beta).all() and np.isfinite(se).all(),'invalid coefficient')
    return beta[1:],se[1:]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compute():
    need((HERE/'LOCK.md').exists(),'precommit lock missing')
    need(not (HERE/'aggregate.json').exists(),'refuse existing aggregate overwrite')
    cells={};pre={};ed={}
    all_inputs={}
    # Read only geometry first, verify exact fixed partition and supports.
    for p in 'np':
        path=KIT/'data'/f'device_train_{p}.csv'
        d=pd.read_csv(path,usecols=['design_id','type',*GEO])
        need(len(d)==1200 and d.design_id.is_unique and d.type.eq(p).all()
             and not d[GEO].duplicated().any() and np.isfinite(d[GEO].to_numpy()).all(),'invalid supplied nominal geometry')
        x=d[GEO].to_numpy(float); gx=x.std(0,ddof=1)
        need((gx>0).all(),'invalid input scale')
        x=(x-x.mean(0))/gx
        masks={};inputs={}
        for name,high,thin in CELLS:
            idx=np.flatnonzero((d.Vth0.ge(.45).to_numpy()==high)&(d.Tsh.le(5.5).to_numpy()==thin))
            h=[hashlib.sha256((HASH+str(d.iloc[i].design_id)).encode()).hexdigest() for i in idx]
            ix=idx[np.argsort(h,kind='stable')]
            halves=[ix[::2],ix[1::2]]
            A,info=design(x[idx],60,10)
            ha=[design(x[a],30,20) for a in halves]
            inputs[name]={'idx':idx,'halves':halves,'A':A,'half_A':[q[0] for q in ha],
                        'support':info,'half_support':[q[1] for q in ha]}
        need(sorted(np.concatenate([v['idx'] for v in inputs.values()]).tolist())==list(range(1200)),'non-exhaustive strata')
        expected=[711,239,189,61] if p=='n' else [708,250,179,63]
        need([inputs[k]['support']['n'] for k,_,_ in CELLS]==expected,'input-only stratum fingerprint mismatch')
        all_inputs[p]=(d,inputs)
    # No result-specific choice. Read ONLY the three already locked labels
    # from provided nominal TRAIN; verify data alignment by IDs and schema.
    for p in 'np':
        d,inputs=all_inputs[p]
        y=pd.read_csv(KIT/'data'/f'device_train_{p}.csv',usecols=['design_id','type',*OUT.values()])
        need(y[['design_id','type']].equals(d[['design_id','type']]),'misaligned observed labels')
        z=y[list(OUT.values())].to_numpy(float)
        need(np.isfinite(z).all() and (z>0).all(),'invalid direct terminal measurement')
        z=np.log10(z)
        cells[p]={}
        for name,v in inputs.items():
            reg={}
            full_ok=v['support']['passes']; halves_ok=all(q['passes'] for q in v['half_support'])
            if not full_ok:
                cells[p][name]={'input_support':v['support'],'hash_half_input_support':v['half_support'],
                               'rank_certification_possible':False,'outputs':{}}
                continue
            b,s=fit(v['A'],z[v['idx']])
            hh=[fit(A,z[h])[0] for A,h in zip(v['half_A'],v['halves'])] if halves_ok else None
            crit=float(t.ppf(1-.05/(2*NCOEF),df=len(v['idx'])-9))
            for j,outcome in enumerate(OUT):
                bb=b[:,j];ss=s[:,j];lo=np.maximum(0.,abs(bb)-crit*ss);hi=abs(bb)+crit*ss
                rank=top(bb,IND); win=GEO.index(rank[0])
                comp=max(float(hi[i]) for i in IND if i!=win)
                robust_margin=float(lo[win]-comp)
                half_ranks=[top(h[:,j],IND) for h in hh] if hh is not None else None
                stable=bool(half_ranks is not None and all(q[0]==rank[0] for q in half_ranks))
                cert=bool(stable and robust_margin>=MARGIN)
                reg[outcome]={'coefficients':dict(zip(GEO,map(float,bb))),'HC3_SE':dict(zip(GEO,map(float,ss))),
                              'primary_simultaneous_absolute_slope_lower':{GEO[i]:float(lo[i]) for i in IND},
                              'primary_simultaneous_absolute_slope_upper':{GEO[i]:float(hi[i]) for i in IND},
                              'primary_rank':rank,'descriptive_full8_rank':top(bb,list(range(8))),
                              'hash_halves_primary_ranks':half_ranks,'hash_halves_coefficients':[dict(zip(GEO,map(float,h[:,j]))) for h in hh] if hh is not None else None,
                              'top_minus_max_competitor_interval_margin':robust_margin,
                              'material_margin':MARGIN,'dominant_factor_certified_working_assumptions':rank[0] if cert else None}
            cells[p][name]={'input_support':v['support'],'hash_half_input_support':v['half_support'],
                           'rank_certification_possible':bool(full_ok and halves_ok),'outputs':reg}
    for p in 'np':
        ed[p]={}
        for key,(c0,c1) in EDGES.items():
            a,b=cells[p][c0],cells[p][c1];outmap={}
            if not a['outputs'] or not b['outputs']:
                ed[p][key]={'supported':False,'outputs':{}}
                continue
            crit=float(t.ppf(1-.05/(2*NCON),df=min(a['input_support']['n']-9,b['input_support']['n']-9)))
            for o in OUT:
                qa,qb=a['outputs'][o],b['outputs'][o]
                c={}
                for k in PRIMARY:
                    diff=qb['coefficients'][k]-qa['coefficients'][k]
                    h=crit*np.hypot(qa['HC3_SE'][k],qb['HC3_SE'][k])
                    lo=abs(diff)-h
                    q0=qa['hash_halves_coefficients'];q1=qb['hash_halves_coefficients']
                    hd=[v1[k]-v0[k] for v0,v1 in zip(q0,q1)] if q0 is not None and q1 is not None else None
                    same=bool(hd is not None and all(np.sign(q)==np.sign(diff) and np.sign(q)!=0 for q in hd))
                    c[k]={'slope_difference_after_minus_before':diff,'abs_difference_simultaneous_lower_signed':float(lo),
                          'hash_half_differences':hd,'material_heterogeneity_working_gate':bool(lo>=MARGIN and same)}
                w0=qa['dominant_factor_certified_working_assumptions'];w1=qb['dominant_factor_certified_working_assumptions']
                outmap[o]={'descriptive_top':[qa['primary_rank'][0],qb['primary_rank'][0]],
                           'material_robust_rank_switch':[w0,w1] if w0 and w1 and w0!=w1 else None,
                           'contrasts':c}
            ed[p][key]={'supported':True,'outputs':outmap}
    shared=[]
    for key in EDGES:
        for o in OUT:
            a=ed['n'][key]['outputs'].get(o,{}).get('material_robust_rank_switch')
            b=ed['p'][key]['outputs'].get(o,{}).get('material_robust_rank_switch')
            if a is not None and a==b:shared.append({'edge':key,'outcome':o,'ordered_factors':a})
    # Optional rank style contrast across measured outcomes in same cell;
    # no additional significance tests.
    cross={}
    for p in 'np':
        cross[p]={}
        for name,_h,_t in CELLS:
            reg=cells[p][name]['outputs']
            topmap={o:r['dominant_factor_certified_working_assumptions'] for o,r in reg.items()}
            cross[p][name]={'dominant_factors_by_outcome':topmap,'distinct_supported_across_outcomes':len({x for x in topmap.values() if x is not None})>=2}
    result={'scope':'direct nominal TRAIN observational conditional linear-association characterization; not predictions, causal effects, independent physical results or score',
            'geometry_rows_per_polarity':1200,'fixed_cells':CELLS,'primary_factors':PRIMARY,'adjustment_factors':GEO,'direct_outcomes':OUT,
            'scaling':'within-polarity all-1200 predictor SD ddof1; log10 response',
            'family_approx_HC3_two_sided_alpha':.05,'coefficient_family':NCOEF,'adjacent_contrast_family':NCON,
            'material_margin_decade_per_global_SD':MARGIN,'cells':cells,'adjacent_edges':ed,
            'shared_replicated_switches':shared,'coefficient_rank_across_outcomes':cross,
            'source_sha256':sha(Path(__file__)),'lock_sha256':sha(HERE/'LOCK.md')}
    (HERE/'aggregate.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    comp={'scope':result['scope'],'primary_factors':PRIMARY,
          'certified_top_per_cell':{p:{k:{o:r['dominant_factor_certified_working_assumptions'] for o,r in q['outputs'].items()} for k,q in v.items()} for p,v in cells.items()},
          'observed_descriptive_top_by_cell':{p:{k:{o:r['primary_rank'][0] for o,r in q['outputs'].items()} for k,q in v.items()} for p,v in cells.items()},
          'support_counts':{p:{k:{'n':q['input_support']['n'],'full':q['input_support']['passes'],'rank_eligible':q['rank_certification_possible']} for k,q in v.items()} for p,v in cells.items()},
          'rank_switches_by_polarity':{p:[{'edge':k,'outcome':o,'ordered_factors':r['material_robust_rank_switch']} for k,q in v.items() for o,r in q['outputs'].items() if r['material_robust_rank_switch'] is not None] for p,v in ed.items()},
          'material_heterogeneity_count_by_polarity':{p:sum(r['material_heterogeneity_working_gate'] for q in v.values() for o in q['outputs'].values() for r in o['contrasts'].values()) for p,v in ed.items()},
          'bilateral_shared_rank_switches':shared,'coefficient_rank_across_outcomes':cross,
          'bilateral_material_same_direction_contrasts':[
             {'edge':k,'outcome':o,'factor':f,'n_delta':a['slope_difference_after_minus_before'],'p_delta':b['slope_difference_after_minus_before']}
             for k in EDGES for o in OUT for f in PRIMARY
             if (a:=ed['n'][k]['outputs'].get(o,{}).get('contrasts',{}).get(f))
             and (b:=ed['p'][k]['outputs'].get(o,{}).get('contrasts',{}).get(f))
             and a['material_heterogeneity_working_gate'] and b['material_heterogeneity_working_gate']
             and np.sign(a['slope_difference_after_minus_before'])==np.sign(b['slope_difference_after_minus_before'])
          ]}
    (HERE/'compact.json').write_text(json.dumps(comp,indent=2,allow_nan=False)+'\n')
    print(json.dumps(comp,indent=2,allow_nan=False))
if __name__=='__main__':
    compute()
