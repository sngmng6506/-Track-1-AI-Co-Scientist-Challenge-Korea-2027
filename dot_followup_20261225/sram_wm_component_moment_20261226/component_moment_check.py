"""Fixed previous same-tape WM component-moment diagnostic; aggregate-only output."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,copy,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sram_mc_component_diagnostics'),str(HERE.parent/'sram_nonlinear_mc')]
from component_diagnostics import CapturedAudit
from nonlinear_mc import locked_inputs,fit_model,SEEDS,NMC,ARMS,DEV_KEYS,THRESHOLDS,sha
from mbcfet_kit.variation import sram_mc
PREFIX=(64,128,256,512)
def moments(M,sl,ddof=0):
    vm=M['vm'][sl]; vw=M['vw'][sl]; wm=M['wm'][sl]; n=len(wm)
    assert n>ddof and np.allclose(wm,vm-vw,rtol=0,atol=1e-15)
    s=np.var(wm,ddof=ddof)
    p=np.var(vm,ddof=ddof)+np.var(vw,ddof=ddof)
    cov=np.dot(vm-vm.mean(),vw-vw.mean())/(n-ddof)
    assert abs(p-s-2*cov)<1e-14
    return np.array([1e3*(wm.mean()-6*np.sqrt(s)),1e3*(wm.mean()-6*np.sqrt(p))]),float(1e6*cov)
def stat(z):
    a=np.asarray(z,float)
    assert len(a)>0 and np.isfinite(a).all()
    return {'mean':float(a.mean()),'median':float(np.median(a)),'p90':float(np.quantile(a,.9)),'max':float(a.max()),'min':float(a.min())}
def classifications(r,wm):
    out={}
    for nm,t in THRESHOLDS.items():
        pred_wm=wm>=t[1]
        true_wm=r['full'][1]>=t[1]
        pred_joint=bool(pred_wm and r['prefix_rm_current'][0]>=t[0] and r['prefix_rm_current'][1]>=t[2])
        true_joint=bool(np.all(r['full']>=t))
        for g,b,z in (('wm',pred_wm,true_wm),('joint',pred_joint,true_joint)):
            out[nm+'_'+g]=(int(b and not z),int(z and not b),int(b),int(z))
    return out
def aggregate(rows):
    vals={key:stat([r['cov_mV2'] for r in rows]) for key in ('prefix_covariance_mV2',)}
    errors={}
    for lab,prefix,ref,pi,ri in (
        ('primary_standard','p0','held0',0,0),
        ('primary_independent','p0','held0',1,0),
        ('ddof1_standard','p1','held0',0,0),
        ('ddof1_independent','p1','held0',1,0),
        ('held_product_standard','p0','held0',0,1),
        ('held_product_independent','p0','held0',1,1),
        ('full_standard','p0','full_wm_repeat',0,0),
        ('full_independent','p0','full_wm_repeat',1,0)
    ):
        err=np.array([r[prefix][pi]-r[ref][ri] for r in rows])
        errors[lab]={'abs_error_mV':stat(abs(err)),'signed_error_mV':stat(err)}
    vals['errors']=errors
    vals['primary_mean_abs_error_reduction_pct']=100*(1-errors['primary_independent']['abs_error_mV']['mean']/errors['primary_standard']['abs_error_mV']['mean'])
    vals['primary_p90_abs_error_delta_mV']=errors['primary_independent']['abs_error_mV']['p90']-errors['primary_standard']['abs_error_mV']['p90']
    vals['classification_vs_full']={}
    for name,key,j in (('standard','p0',0),('independent_product','p0',1),('independent_product_ddof1','p1',1)):
        rr=[classifications(r,r[key][j]) for r in rows]
        vals['classification_vs_full'][name]={a:dict(zip(('false_pass','false_fail','prefix_pass','full_pass'),map(int,np.sum([x[a] for x in rr],axis=0)))) for a in rr[0]}
    vals['n_observations']=len(rows)
    return vals
def main():
    inputs={}
    for line in (HERE/'INPUT_LOCK.sha256').read_text().splitlines():
        q,p=line.split(maxsplit=1)
        assert sha(HERE/p)==q,p
        inputs[Path(p).name]=q
    x,A,upstream=locked_inputs()
    previous=json.loads((HERE.parent/'sram_nonlinear_mc'/'PRIVATE_seed_cell_metrics.json').read_text())[ARMS[1]]
    model=copy.copy(fit_model('kit_area')); model.avt_mode=ARMS[1]; model.avt=A[ARMS[1]].copy()
    rows=[]; parity_max=0.0; identity_max=0.0;tape_hash={}
    assert len(x['geometry'])==5 and len(SEEDS)==4 and NMC==2000
    for si,seed in enumerate(SEEDS):
        for c in range(5):
            d=dict(zip(DEV_KEYS,x['geometry'][c].tolist()))
            w=x['widths'][c]; audit=CapturedAudit(model)
            M=sram_mc(audit,d,float(w[2]),float(w[1]),float(w[0]),NMC,np.random.default_rng(seed))
            assert audit.n==5 and len(audit.cp)==5 and all(np.asarray(z).shape==(NMC,) and np.isfinite(z).all() for z in M.values())
            if seed not in tape_hash:
                tape_hash[seed]=audit.h.hexdigest()
            assert audit.h.hexdigest()==tape_hash[seed]
            previous_c=previous[si][c]
            full=np.array([1e3*(M['rm'].mean()-6*M['rm'].std()),1e3*(M['wm'].mean()-6*M['wm'].std()),1e6*np.median(M['iread'])])
            parity=float(np.max(abs(full-np.array(list(previous_c['metrics'].values())))))
            parity_max=max(parity_max,parity)
            assert parity<1e-9 and previous_c['valid'] and previous_c['seed']==seed and previous_c['cell']==c
            assert int(audit.mask.sum())==previous_c['support_box_exit_count']
            assert bool(np.all(full>=THRESHOLDS['strict']))==previous_c['strict'] and bool(np.all(full>=THRESHOLDS['raw']))==previous_c['raw']
            identity_max=max(identity_max,float(np.max(abs(M['wm']-(M['vm']-M['vw'])))))
            for n in PREFIX:
                ps=slice(0,n); hs=slice(n,None)
                p0,cov=moments(M,ps,0); p1,_=moments(M,ps,1); held0,_=moments(M,hs,0)
                assert abs(p0[0]-1e3*(M['wm'][ps].mean()-6*M['wm'][ps].std()))<1e-9
                pc=(1e3*(M['rm'][ps].mean()-6*M['rm'][ps].std()),1e6*np.median(M['iread'][ps]))
                rows.append(dict(n=n,p0=p0,p1=p1,held0=held0,cov_mV2=cov,full=full,full_wm_repeat=[full[1],full[1]],prefix_rm_current=pc))
        print('completed prior tape',si+1,'/4',flush=True)
    per={str(n):aggregate([r for r in rows if r['n']==n]) for n in PREFIX}
    overall=aggregate(rows)
    cc=overall['classification_vs_full']
    fp={k:cc['independent_product'][k]['false_pass']<=cc['standard'][k]['false_pass'] for k in cc['standard']}
    conditions={'pooled_mae_reduction_ge_20pct':overall['primary_mean_abs_error_reduction_pct']>=20,
                'every_prefix_p90_increase_le_1mV':all(v['primary_p90_abs_error_delta_mV']<=1 for v in per.values()),
                'no_increase_any_pooled_false_pass_category':all(fp.values())}
    result={'scope':'Five unchanged prior points × four same 2000-draw full-residual tapes, disjoint held remainder for each prefix; overlapping prefixes and shared tape across cells are not independent. Model-only aggregate diagnostic, no new samples, population truth, decisions, coordinates, or guard changes.',
            'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'input_hashes':inputs,'upstream_inputs':upstream,
            'previous_helper_calls_replayed':20,'previous_memberships_replayed':40000,'old_full_metrics_max_abs_delta':parity_max,
            'per_draw_wm_component_identity_max_abs_V':identity_max,
            'prefix_sizes':PREFIX,'overall':overall,'per_prefix':per,'gate_conditions':conditions,'false_pass_no_increase_per_category':fp,'gate_pass':all(conditions.values())}
    (HERE/'public_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'gate_pass':result['gate_pass'],'gate_conditions':conditions,'overall':overall,'per_prefix_primary':{k:{'mae_reduction_pct':v['primary_mean_abs_error_reduction_pct'],'p90_delta_mV':v['primary_p90_abs_error_delta_mV']} for k,v in per.items()}},indent=2),flush=True)
if __name__=='__main__':main()
