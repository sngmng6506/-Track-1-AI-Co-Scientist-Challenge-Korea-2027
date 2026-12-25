"""Private alternative Task3 export (B + fixed held-group smooth_ls method).

No MC simulation, target test labels, hyperparameter selection or submission.
The scored Vtsat standard deviation uses precisely the 0.1-sigma central
geometry derivatives and nonnegative inverse-area variance LS used in the
held-group evaluation. All calibration uses supplied training groups only.
The unscored sigma_log10_Ion column uses a corresponding delta-method
propagation, not a separately validated claim. R11/R19 artifacts untouched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'practical'))
from smooth_leakage_circuit_model import fit_model, KIT, GEO
from root_pilot import decode, feature_raw
from cubic_pilot import offset
from smooth_interval import bounds, decode_smooth
from ioff_inverse_pilot import invert_vt
from mbcfet_kit.compact import SPEC, NSH, VDD, ids

AXES = ('Lg','Tsh','W','Tis')
SCALE = 0.1
LOCAL = SPEC['variation']['local_within_die_sigma']
FIELDS = ['design_id','type','sigma_Vtsat','sigma_log10_Ion']
INPUT_FIELDS = ['design_id','type',*GEO]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inv_area(frame):
    area = 2 * NSH * (frame['W'].to_numpy() + frame['Tsh'].to_numpy()) * frame['Lg'].to_numpy() * 1e-6
    if not (np.isfinite(area).all() and (area>0).all()):
        raise ValueError('invalid nominal area')
    return 1. / area

def read_frame(path, typ, count):
    # Input-only files are required to have exactly the advertised schema.
    data = pd.read_csv(path)
    if list(data)!=INPUT_FIELDS or len(data)!=count or not data['design_id'].is_unique or not (data['type']==typ).all():
        raise ValueError('invalid input file schema, size, id or polarity')
    if not np.isfinite(data[GEO].to_numpy()).all():
        raise ValueError('nonfinite geometry')
    return data

def metrics(cp):
    v = cp['Vt0'] - VDD * cp['dibl']
    curr = ids(cp,VDD,VDD)
    if not (np.isfinite(v).all() and np.isfinite(curr).all() and (curr>0).all()):
        raise ValueError('invalid compact outputs')
    return np.column_stack([v,np.log10(curr)])

def reference_vtsat(model, frame, typ):
    # Independent replay of the original all-fit version of fold code:
    # explicit 7-vector and original 48-step invert_vt (not adapter call).
    sx, poly, sp, sy, mdl, sh = model.m[typ]
    sio, lmio = model.off_m[typ]
    X = sp.transform(poly.transform(sx.transform(feature_raw(frame))))
    u = sy.inverse_transform(mdl.predict(X)) + offset(frame,True)
    latent = sio.inverse_transform(lmio.predict(X).reshape(-1,1)).ravel()
    yb = decode_smooth(latent,*bounds(decode(u,frame.W.to_numpy(),sh),ids,VDD))
    ub, dd = invert_vt(u,frame.W.to_numpy(),sh,yb)
    if ub is None or not dd['other6_bitwise_equal'] or not np.array_equal(ub[:,1:],u[:,1:]):
        raise ValueError('held-group method parity failed')
    return np.exp(ub[:,0])-VDD*np.exp(ub[:,1])

def geometry(model, frame, typ, reference=False):
    g = np.zeros((len(frame),2))
    diff = 0.
    for axis in AXES:
        sd = LOCAL[axis+'_nm']
        plus = frame.copy(); minus = frame.copy()
        plus[axis]+=SCALE*sd; minus[axis]-=SCALE*sd
        a,b = [metrics(model({key: f[key].to_numpy() for key in GEO},typ)) for f in (plus,minus)]
        if reference:
            ref = [reference_vtsat(model,f,typ) for f in (plus,minus)]
            diff = max(diff,float(np.max(np.abs(a[:,0]-ref[0]))),float(np.max(np.abs(b[:,0]-ref[1]))))
        g += ((a-b)/(2*SCALE))**2
    if not np.isfinite(g).all() or not (g>=0).all() or diff>1e-10:
        raise ValueError('invalid geometry derivative variance')
    return g,diff

def calibration(model):
    fit={}
    for typ in 'np':
        inputs = read_frame(KIT/'data'/f'mc_train_{typ}_inputs.csv',typ,80)
        samples = pd.read_csv(KIT/'data'/f'mc_samples_train_{typ}.csv',usecols=['design_id','sample','Vtsat'])
        if not (samples.groupby('design_id').size()==40).all() or len(samples)!=3200 or samples.duplicated(['design_id','sample']).any() or not np.isfinite(samples.Vtsat).all():
            raise ValueError('invalid provided calibration samples')
        stats = samples.groupby('design_id').Vtsat.var(ddof=1)
        if set(stats.index)!=set(inputs.design_id):
            raise ValueError('sample/geometry join mismatch')
        Y = stats.loc[inputs.design_id].to_numpy()
        if not np.all(Y>0):
            raise ValueError('invalid calibration sample variance')
        inv = inv_area(inputs)
        G,delta = geometry(model,inputs,typ,reference=True)
        a = max(0.,float(np.dot(inv,Y-G[:,0])/np.dot(inv,inv)))
        if not np.isfinite(a):
            raise ValueError('nonfinite calibration coefficient')
        fit[typ] = {'groups':80,'samples_per_group':40,'a_V2_um2':a,
                    'Avt_mV_um':1000*np.sqrt(a),
                    'nominal_vtsat_max_abs_adapter_vs_fold_V':delta,
                    'training_geometry_variance_mean_V2':float(G[:,0].mean())}
    return fit

def predict(model,fit):
    rows=[]; counts={}
    for typ in 'np':
        te = read_frame(KIT/'data'/f'mc_test_{typ}_inputs.csv',typ,20)
        G,_ = geometry(model,te,typ,reference=False)
        a=fit[typ]['a_V2_um2']; inv=inv_area(te)
        v=G[:,0]+a*inv
        # Geometry sensitivities are at zero local Vt fluctuation; additional
        # sigma = sqrt(a/area) is independent threshold shift, applied after B.
        # The unscored Ion column uses the doubled central difference at ±.1σ.
        d={key:te[key].to_numpy() for key in GEO}
        q=SCALE*np.sqrt(a*inv)
        plus=metrics(model(d,typ,{'dVt':q})); minus=metrics(model(d,typ,{'dVt':-q}))
        if not np.allclose((plus[:,0]-minus[:,0])/(2*SCALE),np.sqrt(a*inv),rtol=1e-9,atol=1e-12):
            raise ValueError('additive Vt perturbation parity failed')
        iv=G[:,1]+((plus[:,1]-minus[:,1])/(2*SCALE))**2
        if not (np.isfinite(v).all() and (v>0).all() and np.isfinite(iv).all() and (iv>0).all()):
            raise ValueError('invalid predicted sigma')
        rows.append(pd.DataFrame({'design_id':te.design_id,'type':te.type,'sigma_Vtsat':np.sqrt(v),'sigma_log10_Ion':np.sqrt(iv)}))
        counts[typ]=len(te)
    output=pd.concat(rows,ignore_index=True)
    template = pd.read_csv(KIT/'submission_templates'/'task3_sigma.csv',nrows=0)
    assert list(output)==list(template)==FIELDS and len(output)==40 and not output.duplicated(['design_id','type']).any()
    return output,counts

def run(outdir):
    # Never write to a submission or historical artifact directory.
    # Keep output beneath this private delivery directory or explicit temp
    # replay directory nested therein, and refuse overwriting existing files.
    outdir=Path(outdir).resolve()
    if outdir!=HERE and HERE not in outdir.parents:
        raise ValueError('output must remain under private delivery directory')
    outdir.mkdir(exist_ok=True,parents=True)
    csv=outdir/'task3_sigma_B_alternative.csv'
    report=outdir/'task3_b_export_checks.json'
    if csv.exists() or report.exists():
        raise FileExistsError('refusing to overwrite alternative files')
    model=fit_model()
    fit=calibration(model) # complete train-only fit before reading test inputs
    out,counts=predict(model,fit)
    body=out.to_csv(index=False,float_format='%.17g',lineterminator='\n')
    # Validate the generated CSV in memory before writing it.
    import io
    again=pd.read_csv(io.StringIO(body),float_precision='round_trip')
    if list(again)!=FIELDS or not again[['design_id','type']].equals(out[['design_id','type']]) or not np.array_equal(again[FIELDS[2:]].to_numpy(),out[FIELDS[2:]].to_numpy()):
        raise ValueError('lossy serializer or malformed output rows')
    csv.write_text(body,encoding='utf-8')
    summary={'status':'PRIVATE_ALTERNATIVE_FORMAT_CHECKED_NOT_SUBMITTED','fit':fit,
             'test_input_only_counts':counts,'rows':len(out),'invalid':0,'all_positive_finite':True,
             'order':'input order n followed by p','columns':FIELDS,
             'unscored_Ion':'delta method, not independently validated',
             'held_group_reference':'B smooth_ls previously 8 x 20 held groups and pooled MARE .0929386, RMSE 3.0498mV; noninferior not superior; not a blind score',
             'source_sha256':sha(Path(__file__)), 'csv_sha256':sha(csv),
             'input_sources':{x:sha(KIT/'data'/x) for typ in 'np' for x in (f'device_train_{typ}.csv',f'mc_train_{typ}_inputs.csv',f'mc_samples_train_{typ}.csv',f'mc_test_{typ}_inputs.csv')},
             'model_source_hashes':{x.name:sha(x) for x in [HERE.parent/'practical'/'smooth_leakage_circuit_model.py',HERE.parent/'pilot'/'root_pilot.py',HERE.parent/'recovered'/'cubic_pilot.py',HERE.parent/'recovered'/'ioff_inverse_pilot.py',HERE.parent/'bounded'/'smooth_interval.py']}}
    report.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(summary,allow_nan=False))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output-dir',type=Path,default=HERE); args=p.parse_args(); run(args.output_dir)
