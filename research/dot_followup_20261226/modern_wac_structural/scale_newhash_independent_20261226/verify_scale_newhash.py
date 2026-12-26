"""Independent static scale and new geometry-split audit. No model imports/training/inference."""
from pathlib import Path
import json,hashlib,math,statistics,struct
import pandas as pd
P=Path('track1_private').resolve();OUT=Path(__file__).resolve().parent
END=('ion_mare','ioff_log_mae')
ALL=END+('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
PANELS=('low','high','random','random_new')
CFG={'k':8,'width':32,'blocks':2,'dropout':0.,'lr':.002,'weight_decay':.0003,'loss':'huber','max_epochs':256}
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def close(a,b,m,t=1e-14):
    need(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=t),m)
def load(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(d,n):
    a=load(d/'aggregate.json');b=load(d/'partial_private.json')
    need(b['complete'] and len(b['cells'])==n and a['cells']==b['cells'],'atomic final cells')
    need(all(digest(p)==v for p,v in b['private_bindings'].items()),'immutable source/input')
    need(a['version']=='0.0.3' and not a['adopted'],'version/no adoption')
    return a
def valid(m,keys):need(set(m)==set(keys) and all(math.isfinite(x) and x>=0 for x in m.values()),'metric validity')
def data():
    out={}
    for p in 'np':
        (f,)=Path('track1_in').glob(f'extracted/*/data/wac_train_{p}.csv')
        # Same documented decimal parser, independent byte serialization via struct.pack.
        d=pd.read_csv(f,usecols=['design_id',*GEO,'wac'])
        rows=[(str(i),tuple(map(float,x)),float(w)) for i,x,w in zip(d.design_id,d[list(GEO)].itertuples(index=False,name=None),d.wac)]
        need(len(rows)==len({i for i,_,_ in rows})==len({g for _,g,_ in rows})==800,'unique geometry')
        need(all(math.isfinite(v) for _,g,w in rows for v in (*g,w)),'finite input-only geometry')
        out[p]=rows
    return out
def qtile(x,q):
    a=sorted(x);f=(len(a)-1)*q;i=math.floor(f);r=f-i
    return a[i]*(1-r)+a[math.ceil(f)]*r
def oldmask(rows,p,lab):
    depth={i:w for i,_,w in rows}
    if lab=='low':cut=qtile(list(depth.values()),.2);return {i for i,w in depth.items() if w<=cut}
    if lab=='high':cut=qtile(list(depth.values()),.8);return {i for i,w in depth.items() if w>=cut}
    salt='ASK-WAC-RESTRICT-v1' if lab=='random_new' else 'ASK-WAC-ANCHOR-v1'
    return set(sorted(depth,key=lambda i:hashlib.sha256(f'{salt}:{p}:{i}'.encode()).digest())[:160])
def splitcheck(rows,h,train,held):
    ids={i for i,_,_ in rows};t=ids-h;gp={i:g for i,g,_ in rows}
    need(len(t)==train==640 and len(h)==held==160,'partition sizes')
    need(not t&h and not {gp[i] for i in t}&{gp[i] for i in h},'partition geometry and ID')
def newmasks(rows,p):
    prefix=f'ASK-WAC-TOTAL-NEWHASH-v1:{p}:'.encode('ascii')
    hashes={i:hashlib.sha256(prefix+struct.pack('<8d',*g)).digest() for i,g,_ in rows}
    need(len(set(hashes.values()))==800,'hash uniqueness')
    order=sorted(hashes,key=hashes.get)
    folds=[set(order[:160]),set(order[160:320])]
    need(len(folds[0])==len(folds[1])==160 and not folds[0]&folds[1],'new folds disjoint')
    return folds
def diag(d):
    need(d['parameters']==3456 and d['train_steps']==256*5 and d['train_wall_s']>0,'TabM architecture/steps/time')
    need(d['zero_depth_exact'] and d['intrinsic_exact'] and d['total_log_closure_le_1e-14'] and d['share_log_closure_le_1e-14'],'zero/core/total/share')
def means_check(a,groups,arms):
    vals={}
    for gr,ns in groups.items():
        v={arm:{k:statistics.mean(a['cells'][n][arm][k] for n in ns) for k in a['cells'][ns[0]][arm]} for arm in arms}
        for arm,ms in v.items():
            for k,x in ms.items():close(x,a['groups'][gr][arm][k],'group means')
        vals[gr]=v
    return vals
def scale_audit():
    global count
    count=0;d=P/'wac_tabm_total_scale_ablation_20261226';a=atomic(d,8)
    prior=load(P/'wac_tabm_aggregate_extended_20261226'/'aggregate.json')
    old=load(P/'wac_offset_transfer'/'aggregate.json');strong=load(P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json')
    s=(d/'audit.py').read_text()
    for tok in ('StandardScaler().fit(Xt)','residual=totals(zt)-totals(zbt);sc=residual.std(axis=0)','if shared:sc=np.full_like(sc,np.sqrt(np.mean(sc**2)))','y=torch.tensor(residual/sc','m(x)*w[:,None,None]','seed,cfg,[ep],store,shared','historical[\'selected_config\']==1','seed=2026122611450+1000*pi+100*vi+2000','held_truth=truth(te)'):
        need(tok in s,'source recipe')
    R=data();cp=ab=0;replay=0.
    need(a['epoch']==256 and a['batch']==128,'locked budget')
    for n,v in a['cells'].items():
        p,lab=n.split('_',1);splitcheck(R[p],oldmask(R[p],p,lab),v['train'],v['held'])
        need(v['seed']==2026122611450+1000*'np'.index(p)+100*PANELS.index(lab)+2000 and v['config']==CFG and v['epoch']==256,'locked recipe seed')
        h=prior['cells'][n];need(h['selected_config']==1 and h['selected_epoch']==256,'prior unique choice')
        ds,dr=v['diagnostics']['standardized'],v['diagnostics']['shared_RMS'];diag(ds);diag(dr)
        sd=ds['target_sd'];need(sd==dr['target_sd'] and sd==ds['applied_scale'] and len(sd)==3 and all(math.isfinite(x) and x>0 for x in sd),'matched train SD and original scale')
        rms=math.sqrt(statistics.mean(x*x for x in sd));need(len(dr['applied_scale'])==3 and all(x>0 for x in dr['applied_scale']),'positive RMS')
        for x in dr['applied_scale']:close(x,rms,'RMS scale formula')
        for arm in ('restricted','standardized','shared_RMS'):valid(v[arm],ALL)
        valid(v['direct_RBF'],END)
        for k in ALL:
            close(v['restricted'][k],old['cells'][n]['metrics']['restricted_offset'][k],'old restricted')
            close(v['standardized'][k],h['TabM'][k],'prior standardized replay')
            replay=max(replay,abs(v['standardized'][k]-h['TabM'][k]))
        for k,m in zip(END,('Ion_MARE','Ioff_log_MAE')):close(v['direct_RBF'][k],strong['cells'][n]['endpoint']['direct_RBF'][m],'old direct')
        need(v['parity']['standardized']<=1e-13 and v['parity']['restricted']<=1e-13 and v['parity']['direct_RBF']<=1e-10,'recorded parity')
        g={f'vs_restricted_{k}':v['shared_RMS'][k]<=1.05*v['restricted'][k] for k in ALL}
        g.update({f'vs_direct_RBF_{k}':v['shared_RMS'][k]<=1.05*v['direct_RBF'][k] for k in END})
        h={k:v['shared_RMS'][k]<=1.05*v['standardized'][k] for k in ALL}
        need(g==v['no_harm_gates'] and h==v['scale_no_harm'],'cell gates');cp+=sum(g.values());ab+=sum(h.values())
    groups={'all8':list(a['cells']),'depth4':[n for n in a['cells'] if n.endswith(('_low','_high'))],'hash4':[n for n in a['cells'] if n.endswith(('_random','_random_new'))]}
    means=means_check(a,groups,('restricted','direct_RBF','standardized','shared_RMS'))
    for gr,m in means.items():
        g={f'{b}_{k}':m['shared_RMS'][k]<=.95*m[b][k] for b in ('restricted','direct_RBF') for k in END}
        ag={k:m['shared_RMS'][k]<=.95*m['standardized'][k] for k in END}
        need(g==a['diagnostic_group_gates'][gr] and ag==a['scale_ablation_gates'][gr],'group gates')
        if gr=='all8':need(g==a['gates_all8'],'mandatory group gate')
    need(a['cell_no_harm_pass']==cp and a['cell_no_harm_total']==72 and a['scale_no_harm_pass']==ab and a['scale_no_harm_total']==56,'gate counts')
    need(a['research_gate']==(cp==72 and all(a['gates_all8'].values())) and a['scale_relevance_gate']==(ab==56 and all(a['scale_ablation_gates']['all8'].values())),'final gates')
    out={'scope':'Static verification of matched scale source, receipt scales, arithmetic and parity only','checks_passed':count,'prior_standardized_replay_max_difference':replay,'cell_noharm':cp,'scale_noharm':ab,'pooled_pass':sum(a['gates_all8'].values()),'scale_pooled_pass':sum(a['scale_ablation_gates']['all8'].values()),'research_gate':a['research_gate'],'scale_relevance_gate':a['scale_relevance_gate']}
    (OUT/'scale8_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
def newhash_audit():
    global count
    count=0;d=P/'wac_total_newhash_20261226';a=atomic(d,4)
    ex=load(P/'wac_tabm_aggregate_extended_20261226'/'aggregate.json')
    need(a['config']==CFG and tuple(a['geometry_cols'])==GEO and a['same_polarity_held_overlap']==0,'locked recipe')
    need(ex['inner_config_aggregates'][1]['selected_count']==8 and ex['inner_config_aggregates'][1]['mean_best_epoch']==256 and ex['inner_config_aggregates'][1]['config']==CFG,'prior recipe')
    src=(d/'audit.py').read_text()
    for tok in ('d[GEO].to_numpy(dtype=np.float64)','dtype=\'<f8\'','prefix+np.asarray(row','order[fold*160:(fold+1)*160]','ext.fit(zb[t],zb[h],zt,X[t],X[h],w[t],w[h]','CFG,(256,),record','classic.prepare(zb[t],zb[h],zt,X[t],X[h]','(.1,None)','prior.apply_wac(zb[t],zb[h],zt,X[t],X[h]','direct(tr,te[GEO+'):
        need(tok in src,'source split and fit-only training')
    R=data();cp=bp=0;over=[]
    for p,rows in R.items():
        folds=newmasks(rows,p)
        for f,h in enumerate(folds):
            n=p+'_newhash'+str(f);v=a['cells'][n];splitcheck(rows,h,v['train'],v['held'])
            o={lab:len(h&oldmask(rows,p,lab)) for lab in PANELS}
            need(o==v['overlap_with_prior_held_counts'] and max(o.values())<160,'overlap count')
            over.extend(o.values());diag(v['TabM_diagnostics'])
            b=v['matched_classical_diagnostics']
            need(b['alpha']==.1 and b['lambda'] is None and b['train_rows']==640 and b['intrinsic_exact'] and b['zero_depth_exact'] and b['total_log_closure_abs']<=1e-14 and b['share_log_closure_abs']<=1e-14,'matched classical')
            for arm in ('restricted','fixed_3total_ridge','TabM'):valid(v[arm],ALL)
            valid(v['direct_RBF'],END)
            g={f'vs_restricted_{k}':v['TabM'][k]<=1.05*v['restricted'][k] for k in ALL}
            g.update({f'vs_direct_RBF_{k}':v['TabM'][k]<=1.05*v['direct_RBF'][k] for k in END})
            b={k:v['TabM'][k]<=1.05*v['fixed_3total_ridge'][k] for k in ALL}
            need(g==v['no_harm_gates'] and b==v['matched_classical_no_harm_gates'],'cell gates');cp+=sum(g.values());bp+=sum(b.values())
    groups={'all4':list(a['cells']),'n2':[n for n in a['cells'] if n.startswith('n_')],'p2':[n for n in a['cells'] if n.startswith('p_')]}
    means=means_check(a,groups,('restricted','direct_RBF','fixed_3total_ridge','TabM'))
    for gr,m in means.items():
        g={f'{b}_{k}':m['TabM'][k]<=.95*m[b][k] for b in ('restricted','direct_RBF','fixed_3total_ridge') for k in END}
        need(g==a['group_gates'][gr],'group gates')
        if gr=='all4':
            core={k:v for k,v in g.items() if k.startswith(('restricted_','direct_RBF_'))};match={k:v for k,v in g.items() if k.startswith('fixed_3total_ridge_')}
            need(core==a['gates_all4'] and match==a['matched_classical_gates_all4'],'mandatory gates')
    need(a['cell_no_harm_pass']==cp and a['cell_no_harm_total']==36 and a['matched_classical_no_harm_pass']==bp and a['matched_classical_no_harm_total']==28,'gate counts')
    need(a['research_gate']==(cp==36 and bp==28 and all(core.values()) and all(match.values())),'research gate')
    out={'scope':'Static geometry byte hash and overlap reconstruction, training source and matched comparator recipe audit (no numeric replay on new folds), aggregate arithmetic','checks_passed':count,'prior_overlap_min':min(over),'prior_overlap_max':max(over),'same_polarity_overlap':0,'cell_noharm':cp,'matched_noharm':bp,'pooled_pass':sum(core.values()),'matched_pooled_pass':sum(match.values()),'research_gate':a['research_gate']}
    (OUT/'newhash4_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
def newhash_scale_audit():
    global count
    count=0;d=P/'wac_total_newhash_scale_20261226';a=atomic(d,4)
    prev=load(P/'wac_total_newhash_20261226'/'aggregate.json')
    need(a['config']==CFG and tuple(a['geometry_cols'])==GEO and a['same_polarity_held_overlap']==0,'locked recipe')
    src=(d/'audit.py').read_text();orig=(P/'wac_total_newhash_20261226'/'audit.py').read_text()
    old_mask=orig[orig.index('def get_masks'):orig.index('def run_cell')]
    need(src[src.index('def get_masks'):src.index('def run_cell')]==old_mask,'exact newhash mask source')
    for tok in ("EFILE=P/'wac_tabm_total_scale_ablation_20261226'/'audit.py'","('standardized',False),('shared_RMS',True)",'seed=2026122611450+1000*pi+100*fold+2000','seed,CFG,(256,),record,shared','classic.prepare(zb[t],zb[h],zt,X[t],X[h]','(.1,None)','prior.apply_wac(zb[t],zb[h],zt,X[t],X[h]','direct(tr,te[GEO+','target=ext.truth(te)'):
        need(tok in src,'source scale replay protocol')
    R=data();cp=bp=sp=0;replay=0.;over=[]
    for p,rows in R.items():
        for f,h in enumerate(newmasks(rows,p)):
            n=p+'_newhash'+str(f);v=a['cells'][n];old=prev['cells'][n]
            splitcheck(rows,h,v['train'],v['held'])
            o={lab:len(h&oldmask(rows,p,lab)) for lab in PANELS}
            need(o==v['overlap_with_prior_held_counts']==old['overlap_with_prior_held_counts'],'exact prior overlap');over.extend(o.values())
            ds,dr=v['diagnostics']['standardized'],v['diagnostics']['shared_RMS'];diag(ds);diag(dr)
            sd=ds['target_sd'];need(sd==dr['target_sd'] and sd==ds['applied_scale'] and len(sd)==3 and all(math.isfinite(x) and x>0 for x in sd),'matched train SD')
            rms=math.sqrt(statistics.mean(x*x for x in sd));need(len(dr['applied_scale'])==3,'matched scale dimension')
            for x in dr['applied_scale']:close(x,rms,'RMS formula')
            b=v['matched_classical_diagnostics']
            need(b['alpha']==.1 and b['lambda'] is None and b['train_rows']==640 and b['intrinsic_exact'] and b['zero_depth_exact'] and b['total_log_closure_abs']<=1e-14 and b['share_log_closure_abs']<=1e-14,'matched classical')
            for arm in ('restricted','fixed_3total_ridge','standardized','shared_RMS'):valid(v[arm],ALL)
            valid(v['direct_RBF'],END)
            for arm,alias in (('restricted','restricted'),('fixed_3total_ridge','fixed_3total_ridge'),('standardized','TabM'),('direct_RBF','direct_RBF')):
                delta=0.
                for k in v[arm]:
                    x,y=v[arm][k],old[alias][k];close(x,y,'prior exact comparator replay')
                    delta=max(delta,abs(x-y))
                close(delta,v['parity'][arm],'parity receipt')
                need(v['parity'][arm]<= (1e-10 if arm=='direct_RBF' else 1e-13),'parity bound')
                replay=max(replay,delta)
            g={f'vs_restricted_{k}':v['shared_RMS'][k]<=1.05*v['restricted'][k] for k in ALL}
            g.update({f'vs_direct_RBF_{k}':v['shared_RMS'][k]<=1.05*v['direct_RBF'][k] for k in END})
            b={k:v['shared_RMS'][k]<=1.05*v['fixed_3total_ridge'][k] for k in ALL};s={k:v['shared_RMS'][k]<=1.05*v['standardized'][k] for k in ALL}
            need(g==v['no_harm_gates'] and b==v['matched_classical_no_harm_gates'] and s==v['matched_scale_no_harm_gates'],'cell gates')
            cp+=sum(g.values());bp+=sum(b.values());sp+=sum(s.values())
    groups={'all4':list(a['cells']),'n2':[n for n in a['cells'] if n.startswith('n_')],'p2':[n for n in a['cells'] if n.startswith('p_')]}
    means=means_check(a,groups,('restricted','direct_RBF','fixed_3total_ridge','standardized','shared_RMS'))
    for gr,m in means.items():
        g={f'{b}_{k}':m['shared_RMS'][k]<=.95*m[b][k] for b in ('restricted','direct_RBF','fixed_3total_ridge','standardized') for k in END}
        need(g==a['group_gates'][gr],'group gates')
        if gr=='all4':
            core={k:v for k,v in g.items() if k.startswith(('restricted_','direct_RBF_'))};match={k:v for k,v in g.items() if k.startswith('fixed_3total_ridge_')};scale={k:v for k,v in g.items() if k.startswith('standardized_')}
            need(core==a['gates_all4'] and match==a['matched_classical_gates_all4'] and scale==a['matched_scale_gates_all4'],'mandatory gates')
    need(a['cell_no_harm_pass']==cp and a['cell_no_harm_total']==36 and a['matched_classical_no_harm_pass']==bp and a['matched_classical_no_harm_total']==28 and a['matched_scale_no_harm_pass']==sp and a['matched_scale_no_harm_total']==28,'gate counts')
    need(a['research_gate']==(cp==36 and bp==28 and sp==28 and all(core.values()) and all(match.values()) and all(scale.values())),'research gate')
    out={'scope':'Static exact new-hash replay, scale receipts, geometry masks, previous comparator parity and all gate arithmetic','checks_passed':count,'prior_replay_max_difference':replay,'prior_overlap_min':min(over),'prior_overlap_max':max(over),'same_polarity_overlap':0,'cell_noharm':cp,'matched_noharm':bp,'scale_noharm':sp,'pooled_pass':sum(core.values()),'matched_pooled_pass':sum(match.values()),'scale_pooled_pass':sum(scale.values()),'research_gate':a['research_gate']}
    (OUT/'newhash4_scale_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':scale_audit();newhash_audit();newhash_scale_audit()
