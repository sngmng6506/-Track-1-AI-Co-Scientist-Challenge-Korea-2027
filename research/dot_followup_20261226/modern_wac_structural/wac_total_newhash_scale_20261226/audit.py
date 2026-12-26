"""Matched common RMS scale vs standardized on previously fixed newhash partitions."""
import os,sys,json,hashlib,time,importlib.util,importlib.metadata
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
P=Path('track1_private').resolve();HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(P/'wac_offset_transfer'),str(P/'task1_vt_offset'),str(P/'delivery'),str(P/'wac_depth_hold')]
import wac_offset_transfer as prior
import offset_checkpoint_export as oc
from wac_restricted import b,c,KEYS,GEO,decode,encode,metrics,mask
from wac_depth import direct,score
def import_file(name,p):
    sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
EFILE=P/'wac_tabm_total_scale_ablation_20261226'/'audit.py';CFILE=P/'wac_matched_total_classical_20261226'/'audit.py'
ext=import_file('extended_total_tabm',EFILE)
classic=import_file('matched_total_classic',CFILE)
CFG=(8,32,2,0.,.002,.0003,'huber',256)
END=('ion_mare','ioff_log_mae');PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
def need(ok,msg):
    if not bool(ok):raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,out):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def get_masks(d,p):
    x=d[GEO].to_numpy(dtype=np.float64)
    need(np.isfinite(x).all() and len(set(map(tuple,x)))==800,'unique finite geometry')
    prefix=f'ASK-WAC-TOTAL-NEWHASH-v1:{p}:'.encode('ascii')
    hs=[hashlib.sha256(prefix+np.asarray(row,dtype='<f8').tobytes()).digest() for row in x]
    need(len(set(hs))==800,'unique geometry hashes')
    order=sorted(range(len(x)),key=lambda i:hs[i]);masks=[]
    for fold in range(2):
        h=np.zeros(800,bool);h[order[fold*160:(fold+1)*160]]=True;masks.append(h)
    need(not np.any(masks[0]&masks[1]),'new held fold overlap')
    return masks
def run_cell(d,zb,X,w,p,pi,fold,h,prev):
    t=~h;tr=d.loc[t];te=d.loc[h]
    need((t.sum(),h.sum())==(640,160),'split size')
    need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[GEO].to_numpy())).isdisjoint(map(tuple,te[GEO].to_numpy())),'geometry/id leak')
    overlap={lab:int(np.sum(h&mask(d,lab,p))) for lab in prior.PANELS};need(all(v<160 for v in overlap.values()),'new held equals old panel')
    zt=encode({k:tr[k].to_numpy() for k in KEYS});out={};diags={}
    seed=2026122611450+1000*pi+100*fold+2000
    for name,shared in (('standardized',False),('shared_RMS',True)):
        def record(ep,z):
            need(ep==256,'wrong fixed epoch');out[name]=z
        diags[name]=ext.fit(zb[t],zb[h],zt,X[t],X[h],w[t],w[h],seed,CFG,(256,),record,shared)
    sd=np.array(diags['standardized']['target_sd'])
    need(np.array_equal(sd,np.array(diags['shared_RMS']['target_sd'])),'matched target SD')
    need(np.array_equal(sd,np.array(diags['standardized']['applied_scale'])),'standardized scale mismatch')
    need(np.array_equal(np.full_like(sd,np.sqrt(np.mean(sd**2))),np.array(diags['shared_RMS']['applied_scale'])),'shared scale mismatch')
    # Remaining models have same train split; no held label evaluated until all are trained.
    zc,dc=classic.fit(classic.prepare(zb[t],zb[h],zt,X[t],X[h],w[t],w[h]),(.1,None))
    zr=prior.apply_wac(zb[t],zb[h],zt,X[t],X[h],w[t],w[h])
    dp,_=direct(tr,te[GEO+['wac']])
    target=ext.truth(te)
    ms=ext.eval_metrics(out['standardized'],te,target);mv=ext.eval_metrics(out['shared_RMS'],te,target);mc=ext.eval_metrics(zc,te,target);mr=ext.eval_metrics(zr,te,target)
    ds=score(te[['Ion','Ioff']].to_numpy(),dp[-1]);md={'ion_mare':ds['Ion_MARE'],'ioff_log_mae':ds['Ioff_log_MAE']}
    need(all(np.isfinite(x) and x>=0 for x in md.values()),'invalid direct')
    ref=prev['cells'][p+'_newhash'+str(fold)]
    need(overlap==ref['overlap_with_prior_held_counts'],'newhash overlap changed')
    par={a:max(abs(v[k]-ref[name][k]) for k in v) for a,v,name in (
        ('standardized',ms,'TabM'),('restricted',mr,'restricted'),('direct_RBF',md,'direct_RBF'),('fixed_3total_ridge',mc,'fixed_3total_ridge'))}
    need(all(q<=(1e-10 if a=='direct_RBF' else 1e-13) for a,q in par.items()),'newhash control parity')
    g={**{'vs_restricted_'+k:bool(mv[k]<=1.05*mr[k]) for k in END+PRIO},**{'vs_direct_RBF_'+k:bool(mv[k]<=1.05*md[k]) for k in END}}
    gc={k:bool(mv[k]<=1.05*mc[k]) for k in END+PRIO}
    gs={k:bool(mv[k]<=1.05*ms[k]) for k in END+PRIO}
    return {'train':640,'held':160,'overlap_with_prior_held_counts':overlap,'restricted':mr,'direct_RBF':md,
        'fixed_3total_ridge':mc,'standardized':ms,'shared_RMS':mv,'diagnostics':diags,'matched_classical_diagnostics':dc,
        'parity':par,'no_harm_gates':g,'matched_classical_no_harm_gates':gc,'matched_scale_no_harm_gates':gs}
def summarize(cells):
    need(len(cells)==4,'incomplete')
    groups={'all4':list(cells),'n2':[k for k in cells if k.startswith('n_')],'p2':[k for k in cells if k.startswith('p_')]}
    means={};gg={}
    for gr,names in groups.items():
        m={a:{k:float(np.mean([cells[n][a][k] for n in names])) for k in cells[names[0]][a]} for a in ('restricted','direct_RBF','fixed_3total_ridge','standardized','shared_RMS')}
        means[gr]=m;gg[gr]={a+'_'+k:bool(m['shared_RMS'][k]<=.95*m[a][k]) for a in ('restricted','direct_RBF','fixed_3total_ridge','standardized') for k in END}
    core={k:v for k,v in gg['all4'].items() if k.startswith(('restricted_','direct_RBF_'))}
    match={k:v for k,v in gg['all4'].items() if k.startswith('fixed_3total_ridge_')}
    scale={k:v for k,v in gg['all4'].items() if k.startswith('standardized_')}
    d1=sum(sum(v['no_harm_gates'].values()) for v in cells.values());d2=sum(sum(v['matched_classical_no_harm_gates'].values()) for v in cells.values())
    d3=sum(sum(v['matched_scale_no_harm_gates'].values()) for v in cells.values())
    out={'scope':'Matched common RMS scale vs standardized on already examined four geometry hash partitions of reused WAC TRAIN only; no independent circuit or fresh data, no held tuning, no optimum or official score.',
         'version':importlib.metadata.version('tabm'),'torch':ext.torch.__version__,'config':dict(zip(ext.FIELD,CFG)),
         'geometry_cols':GEO,'same_polarity_held_overlap':0,
         'groups':means,'gates_all4':core,'matched_classical_gates_all4':match,'matched_scale_gates_all4':scale,'group_gates':gg,
         'cell_no_harm_pass':d1,'cell_no_harm_total':36,'matched_classical_no_harm_pass':d2,'matched_classical_no_harm_total':28,
         'matched_scale_no_harm_pass':d3,'matched_scale_no_harm_total':28,'research_gate':bool(all(core.values()) and d1==36 and all(match.values()) and d2==28 and all(scale.values()) and d3==28),'cells':cells,'adopted':False}
    atomic(HERE/'aggregate.json',out);print('COMPLETE',json.dumps({k:v for k,v in out.items() if k!='cells'},allow_nan=False),flush=True)
def main():
    need(importlib.metadata.version('tabm')=='0.0.3','wrong release')
    oldp=P/'wac_offset_transfer'/'aggregate.json';priorp=P/'wac_tabm_aggregate_extended_20261226'/'aggregate.json';prevp=P/'wac_total_newhash_20261226'/'aggregate.json'
    old=json.loads(oldp.read_text());prev=json.loads(prevp.read_text());rec=json.loads(priorp.read_text())['inner_config_aggregates']
    need([(q['config_id'],q['selected_count']) for q in rec if q['selected_count']]==[(1,8)],'prior inner recipe mismatch')
    need(tuple(rec[1]['config'][k] for k in ext.FIELD)==CFG and rec[1]['mean_best_epoch']==256,'frozen recipe mismatch')
    source={'source_sha256':P/'wac_offset_transfer'/'wac_offset_transfer.py','prior_wac_restricted_source_sha256':P/'wac_restricted'/'wac_restricted.py','offset_circuit_model_sha256':P/'task1_vt_offset'/'offset_circuit_model.py'}
    need(all(sha(v)==old[k] for k,v in source.items()),'prior source mismatch')
    ck=P/'task1_vt_offset'/'checkpoint_private';allowed={p:(b.KIT/'data'/f'wac_train_{p}.csv').resolve() for p in 'np'}
    paths=[ck/oc.BASE_NAME,ck/oc.OFFSET_NAME,*allowed.values(),*source.values(),oldp,priorp,prevp,P/'wac_total_newhash_20261226'/'audit.py',EFILE,CFILE,P/'wac_depth_hold'/'wac_depth.py',HERE/'LOCK.md',Path(__file__).resolve()]
    before={str(q):sha(q) for q in paths};dest=HERE/'partial_private.json'
    if dest.exists():
        part=json.loads(dest.read_text());need(part['private_bindings']==before,'resume mismatch');cells=part['cells']
    else:cells={}
    reader=pd.read_csv;reads=[]
    def guard(path,*a,**kw):
        res=Path(path).resolve();need(res in set(allowed.values()),'unexpected CSV read');reads.append(res);return reader(path,*a,**kw)
    pd.read_csv=guard
    try:
        nom,_,_=oc.load(ck)
        for pi,p in enumerate('np'):
            d=pd.read_csv(allowed[p]);need(len(d)==800 and d.design_id.is_unique and not d[GEO+['wac']].duplicated().any(),'WAC contract')
            need(d.wac.between(0,1).all(),'depth contract')
            geom=d[GEO].copy();zb=prior.predict_nominal(nom,geom,p);X=b.feature_raw(geom);w=d.wac.to_numpy()
            hs=get_masks(d,p)
            for fold,h in enumerate(hs):
                name=p+'_newhash'+str(fold)
                if name in cells:continue
                q=run_cell(d,zb,X,w,p,pi,fold,h,prev);cells[name]=q
                need(before=={str(q):sha(q) for q in paths},'source/input mutation')
                atomic(dest,{'complete':len(cells)==4,'private_bindings':before,'cells':cells})
                print(name,'CHECKPOINT',len(cells),q['shared_RMS']['ion_mare'],q['shared_RMS']['ioff_log_mae'],sum(q['no_harm_gates'].values()),flush=True)
        need(set(reads)==set(allowed.values()) and len(reads)==2,'unexpected reads')
        need(before=={str(q):sha(q) for q in paths},'source/input mutation')
        summarize(cells)
    finally:pd.read_csv=reader
if __name__=='__main__':main()
