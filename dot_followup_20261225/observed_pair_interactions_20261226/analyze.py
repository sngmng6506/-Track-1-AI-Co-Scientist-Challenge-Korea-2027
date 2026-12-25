"""Fixed two-by-two provided observed label contrasts. No model fit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import hashlib,json,math
import numpy as np,pandas as pd
from scipy.stats import t
HERE=Path(__file__).resolve().parent
DATA=next((HERE.parents[1]/'track1_in/extracted').iterdir())/'data'
GEO=['Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W']
PAIRS=[('Lg','Vth0'),('Tsh','Vth0'),('W','Tsh'),('ksp','Tsp'),('Lg','logN')]
COLS=['logId_vd0.65_vg0.00','Id_vg0.325_vd0.650','Id_vg0.65_vd0.650','Cgg_vd0_vg0.65']
NAMES=['log_off','log_low','log_high','Cgg_fF']
COEFF={'main_x':np.array([-.5,-.5,.5,.5]),'main_y':np.array([-.5,.5,-.5,.5]),'interaction':np.array([1.,-1.,-1.,1.])}
FAMILY=120
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test(v,groups,n,scale):
    means=np.array([v[g].mean()for g in groups]);s2=np.array([v[g].var(ddof=1)for g in groups])
    out={}
    for k,c in COEFF.items():
        est=float(c@means);terms=c*c*s2/n;se2=float(terms.sum())
        df=float(se2**2/np.sum(terms**2/(n-1)))if se2>0 and np.sum(terms**2/(n-1))>0 else 0.
        assert math.isfinite(df) and df>0 and scale>0
        se=math.sqrt(se2)
        m1=float(t.ppf(.975,df)*se);m2=float(t.ppf(1-.05/(2*FAMILY),df)*se)
        out[k]={'estimate':est,'standardized':est/scale,'SE':se,'df':df,
                'nominal_CI95':[est-m1,est+m1],'bonf_CI95':[est-m2,est+m2],
                'nominal_CI95_standardized':[(est-m1)/scale,(est+m1)/scale],
                'bonf_CI95_standardized':[(est-m2)/scale,(est+m2)/scale]}
    ii=out['interaction'];D=ii['estimate'];mx=out['main_x']['estimate'];my=out['main_y']['estimate'];dom=max(abs(mx),abs(my));ratio=abs(D)/dom if dom>0 else None
    excludes=bool(ii['bonf_CI95'][0]>0 or ii['bonf_CI95'][1]<0)
    material=bool(abs(ii['standardized'])>=.10 and abs(D)>=.25*dom and excludes)
    return {'response_sd':float(scale),'contrasts':out,'interaction_over_dominant_main_abs':ratio,
            'additive_residual_abs_per_cell':abs(D)/4,'additive_residual_sd_fraction':abs(D)/4/scale,
            'nominal_interval_excludes_zero':bool(ii['nominal_CI95'][0]>0 or ii['nominal_CI95'][1]<0),
            'bonf_interval_excludes_zero':excludes,'material_gate':material}
def main():
    result={};hashes={}
    for p in 'np':
        f=DATA/f'device_train_{p}.csv';hashes[p]=sha(f)
        d=pd.read_csv(f,usecols=['design_id','type',*GEO,*COLS])
        assert len(d)==1200 and d.design_id.is_unique and not d[GEO].duplicated().any()
        assert d.type.nunique()==1
        x=d[GEO].to_numpy(float);raw=d[COLS].to_numpy(float)
        assert np.isfinite(x).all()and np.isfinite(raw).all()and np.all(raw[:,1:]>0)
        y=raw.copy();y[:,1:3]=np.log10(raw[:,1:3]);y[:,3]=1e15*raw[:,3]
        xsd=x.std(axis=0,ddof=1);scale=y.std(axis=0,ddof=1);assert np.all(xsd>0)and np.all(scale>0)
        result[p]={}
        for a,b in PAIRS:
            i,j=GEO.index(a),GEO.index(b)
            h=x[:,i]>np.median(x[:,i]);k=x[:,j]>np.median(x[:,j])
            groups=[(~h)&(~k),(~h)&k,h&(~k),h&k];counts=np.array([np.count_nonzero(g)for g in groups])
            assert counts.sum()==len(x)
            nuisance=[z for z in range(8)if z not in (i,j)]
            nuisance_span={GEO[z]:float(np.ptp([x[g,z].mean()for g in groups])/xsd[z])for z in nuisance}
            o={'cell_counts_00_01_10_11':counts.tolist(),'minimum_cell':int(counts.min()),
                'nuisance_cell_mean_max_span_sd':nuisance_span,'nuisance_span_max':max(nuisance_span.values()),
                'nuisance_imbalance_flag':bool(max(nuisance_span.values())>.25),'supported':bool(counts.min()>=100),'responses':{}}
            if o['supported']:
                for hidx,label in enumerate(NAMES):
                    v=test(y[:,hidx],groups,counts,scale[hidx])
                    if hidx<3:v['interaction_multiplicative_ratio']=10**v['contrasts']['interaction']['estimate']
                    o['responses'][label]=v
            result[p][a+'x'+b]=o
    bilateral=[]
    for a,b in PAIRS:
        pair=a+'x'+b
        if not all(result[p][pair]['supported']for p in 'np'):continue
        for y in NAMES:
            vals=[result[p][pair]['responses'][y]for p in 'np']
            if all(v['material_gate']for v in vals) and np.sign(vals[0]['contrasts']['interaction']['estimate'])==np.sign(vals[1]['contrasts']['interaction']['estimate']):
                bilateral.append(dict(pair=pair,response=y,sign=int(np.sign(vals[0]['contrasts']['interaction']['estimate'])),n_standardized=vals[0]['contrasts']['interaction']['standardized'],p_standardized=vals[1]['contrasts']['interaction']['standardized']))
    allresp=[v for p in 'np'for pair in result[p].values()for v in pair['responses'].values()]
    summ=dict(supported_pair_polarities=sum(o['supported']for p in 'np'for o in result[p].values()),planned_pair_polarities=10,nominal_interaction_excludes_zero=sum(v['nominal_interval_excludes_zero']for v in allresp),bonf_interaction_excludes_zero=sum(v['bonf_interval_excludes_zero']for v in allresp),material_interactions=sum(v['material_gate']for v in allresp),
              evaluated_interactions=len(allresp),bilateral_material=bilateral,imbalance_flag_pairs=sum(o['nuisance_imbalance_flag']for p in 'np'for o in result[p].values()),min_cell=int(min(o['minimum_cell']for p in 'np'for o in result[p].values())),max_nuisance_span_sd=float(max(o['nuisance_span_max']for p in 'np'for o in result[p].values())))
    o={'scope':'Provided observed synthetic-design nominal labels, coarse median bins descriptive only; no causality/same-leak/source circuit scores, no model fit, no candidates. Model-based t intervals not population guarantees under fixed design.', 'lock_sha256':sha(HERE/'LOCK.md'),'source_sha256':sha(Path(__file__)),'provided_input_sha256':hashes,'fixed_pairs':PAIRS,'outcomes':dict(zip(NAMES,COLS)),'contrast_family':FAMILY,'summary':summ,'per_polarity':result}
    with (HERE/'aggregate.json').open('x')as f:json.dump(o,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(summ,allow_nan=False))
if __name__=='__main__':main()
