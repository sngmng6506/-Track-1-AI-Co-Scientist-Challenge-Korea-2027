"""Independent input-only validation of four exact high-area geometry perturbations.
No model, simulator, training labels, or private row values emitted. Input features only.
"""
from pathlib import Path
from collections import Counter
import json,csv,hashlib,math,sys
import numpy as np
from scipy.spatial.distance import cdist
P=Path(__file__).resolve().parents[1];FRACTIONAL='--projection' in sys.argv;Q=P/('sram_high_area_trust_projection_20261226' if FRACTIONAL else 'sram_high_area_local_mechanism_20261226')
C=P/'sram_reviewer_mixed_portfolio_20261226';K=next((P.parent/'track1_in/extracted').glob('*/data/spec.json')).parent
KEYS=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0')
ROLES=('n','n','p','n','p')
N=0
def need(b,k):
    global N
    if not b:raise AssertionError(k)
    N+=1
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main():
    spec=load(K/'spec.json');r=load(Q/'PRIVATE_INPUT_LOCK.json');s=load(Q/'input_safe.json')
    binds={'source_file_sha256':Q/'input_check.py','lock_sha256':Q/'LOCK.md','prior_mixed_lock_sha256':C/'PRIVATE_POLICY_LOCK.json','original_dev_private_sha256':P/'sram_pg_intermediate_area_20261226/PRIVATE_panels.json','input_bank_sha256':P/'sram_supported_pool/private_full_residual_fd_passes.npz'}
    for k,p in binds.items():need(sha(p)==r[k],'input binding')
    x=load(C/'PRIVATE_POLICY_LOCK.json');need(r['current']==x['policies']['mixed'],'exact incumbent')
    z=[a for a in x['policies']['mixed'] if a['saving']==.02];need(len(z)==1,'single prespecified anchor')
    with np.load(binds['input_bank_sha256'],allow_pickle=False)as f:
        g=f['geometry'][z[0]['cell']];w=f['widths'][z[0]['cell']]
    ref=spec['reference_sram'];sp=spec['fixed']['sram_spacing_nm'];cpp=spec['irds']['CPP_nm']
    area=lambda ww:2*cpp*(2*max(ww[0],ww[1])+2*ww[2]+3*sp)*1e-6
    base_area=area((ref['W_PG'],ref['W_PD'],ref['W_PU']))
    train={}
    def normalize(a):
        x=np.array(a,float,copy=True);i=[0,1,2,3,4,7]
        need(np.all(x[...,i]>0),'positive log input features')
        x[...,i]=np.log(x[...,i]);return x
    for pol in ('n','p'):
        # Only source input columns parsed; never use labels or target data.
        with (K/f'device_train_{pol}.csv').open(newline='')as st:
            rd=csv.reader(st);h=next(rd);ii=[h.index(k)for k in (*KEYS,'W')]
            a=np.array([[float(row[i])for i in ii]for row in rd])
        need(a.shape==(1200,8),'input features shape')
        a=normalize(a);mu=a.mean(0);sd=a.std(0);need(np.all(sd>0),'feature dispersion')
        a=(a-mu)/sd;dist=cdist(a,a,'euclidean');np.fill_diagonal(dist,np.inf)
        q90=float(np.quantile(dist.min(1),.9));need(q90>0,'leave-one-out q90')
        train[pol]=(a,mu,sd,q90)
    expected=[(saving,kind,fraction) for saving in (.025,.0225)for kind in ('Tsp_minus_0p75','logN_minus_0p4') for fraction in ((.25,.5,.75,1.) if FRACTIONAL else (1.,))]
    need(len(r['rows'])==len(s['cells'])==len(expected)==(16 if FRACTIONAL else 4),'exact prelocked arms')
    count=Counter()
    for rr,ss,(a,kind,fraction) in zip(r['rows'],s['cells'],expected):
        gg=g.copy();ww=w.copy()
        if a!=.025:
            ww[0]=(ref['W_PU']+max(ref['W_PD'],ref['W_PG'])+1.5*sp)*(1-a)-ww[2]-1.5*sp
        gg[KEYS.index('Tsp' if kind.startswith('Tsp') else 'logN')]-=(.75 if kind.startswith('Tsp') else .4)*fraction
        need(rr['saving']==ss['saving']==a and rr['direction']==ss['direction']==kind,'fixed variant')
        if FRACTIONAL:need(rr['fraction']==ss['fraction']==fraction,'fixed fractional input')
        need(np.array_equal(gg,rr['geometry']) and np.array_equal(ww,rr['widths']),'exact input intervention')
        need(abs(1-area(ww)/base_area-a)<1e-12,'normalized SRAM area identity')
        legal=all(spec['bounds'][k][0]<=v<=spec['bounds'][k][1] for k,v in zip(KEYS,gg)) and all(spec['bounds']['W'][0]<=v<=spec['bounds']['W'][1] for v in ww) and cpp-gg[0]-2*gg[3]-2>=spec['process_rules']['min_contact_length_nm']
        need(legal==rr['nominal_legal']==ss['nominal_legal'],'exact nominal legal')
        passed=False
        if legal:
            checks=[]
            for role,pol in enumerate(ROLES):
                tr,mu,sd,q90=train[pol]
                u=(normalize(np.r_[gg,ww[role]])-mu)/sd
                d=float(cdist(u[None,:],tr).min())/q90
                checks.append(d<=1+1e-12)
            passed=all(checks)
        need(passed==rr['nominal_support']==ss['nominal_support'],'independent all-role nominal nearest support')
        count['legal']+=legal;count['supported']+=passed
    need(count['legal']==s['nominal_legal']==(10 if FRACTIONAL else 2) and count['supported']==s['legal_supported']==0,'aggregate exact input gate')
    need(s['new_model_calls']==0 and s['adopted'] is False,'no model work/adoption')
    if FRACTIONAL:need(r['chosen']==s['selected']==[] and s['selected_count']==0,'no input-supported chosen projection')
    out={'scope':'Independent input-only legal geometry, exact arm/lineage and all-role nominal nearest support; training inputs only, no labels/evaluator calls',
      'checks':N,'all_pass':True,'fixed_arms':len(expected),'nominal_legal':int(count['legal']),'legal_supported':int(count['supported']),'new_model_calls':0,'adopted':False,'decision':'STOP_PREDECLARED_INPUT_GATE','no_private_values_emitted':True}
    (Path(__file__).resolve().parent/('sram_high_area_projection_verification_safe.json' if FRACTIONAL else 'sram_high_area_input_verification_safe.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
if __name__=='__main__':main()
