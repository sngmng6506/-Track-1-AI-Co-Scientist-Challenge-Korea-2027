"""Static crossfit stacking audit; never import fitting code or call models."""
from pathlib import Path
import csv,json,hashlib,math,statistics,collections
P=Path('track1_private').resolve()
D=P/'wac_total_crossfit_hybrid_20261226';OUT=Path(__file__).resolve().parent
END=('ion_mare','ioff_log_mae')
PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
ALL=END+PRIO
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
PANELS=('low','high','random','random_new')
EPOCHS=(0,64,128)
BASES=((.1,None),(.1,.01))
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def close(a,b,m):need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14),m)
def load(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def qtile(x,q):
    a=sorted(x);f=(len(a)-1)*q;i=math.floor(f);r=f-i
    return a[i]*(1-r)+a[math.ceil(f)]*r
def vals(m):need(set(m)==set(ALL) and all(math.isfinite(v) and v>=0 for v in m.values()),'metrics')
def selscore(m,r):
    v=[m[k]/max(r[k],1e-12) for k in ALL]
    return .4*(v[0]+v[1])+.2*sum(v[2:])/5+.5*sum(max(x-1.05,0) for x in v[2:])/5
def closures(r):
    need(r['total_log_closure_abs']<=1e-14 and r['share_log_closure_abs']<=1e-14 and r['intrinsic_exact'],'total/share/core')
def classical(d,n,base):
    need((d['alpha'],d['lambda'])==BASES[base] and d['train_rows']==n,'base config/budget')
    need(d['zero_depth_exact'] and d['wall_s']>0,'base zero/time')
    closures(d)
    if BASES[base][1] is not None:need(d['kernel_relative_residual']<=1e-10 and d['min_cholesky_diag']>0 and d['lengthscale']>0,'kernel positivity/residual')
def check_stack(di,ids,p,lab,phase,base,epochs):
    n=len(ids);order=sorted(ids,key=lambda i:hashlib.sha256(f'ASK-WAC-TOTAL-STACK-v1:{p}:{lab}:{phase}:{i}'.encode()).digest())
    folds=[set(order[j::4]) for j in range(4)]
    need(len(set.union(*folds))==n and sum(map(len,folds))==n,'exact OOF cover')
    xf=di['crossfit'];need(xf['covered']==n and xf['min_coverage']==1==xf['max_coverage'] and len(xf['folds'])==4,'OOF coverage receipt')
    need(xf['mean_oof_log_total_abs_error']>=0 and xf['wall_s']>0,'OOF diagnostics')
    for h,r in zip(folds,xf['folds']):
        t=set(ids)-h
        need(len(t)==r['train']==3*n//4 and len(h)==r['validation']==n//4 and not t&h,'OOF fold split counts')
        need(r['zero_depth_exact'],'base zero')
        closures(r)
    classical(di['classical'],n,base)
    need(di['neural_steps']==max(epochs)*(n//128) and di['neural_parameters']==(0 if max(epochs)==0 else 3456),'neural steps/parameters')
    need(di['zero_depth_exact'] and len(di['prediction_closure'])==len(epochs),'neural checkpoint/zero')
    need(di['neural_wall_s']>=0,'neural timing')
    for r in di['prediction_closure']:closures(r)
def main():
    raw=load(D/'partial_private.json');cells=raw['cells'];complete=raw['complete']
    need(bool(complete)==(len(cells)==8),'completeness')
    need(all(digest(k)==v for k,v in raw['private_bindings'].items()),'immutable source/input')
    old=load(P/'wac_offset_transfer'/'aggregate.json')
    strong=load(P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json')
    match=load(P/'wac_matched_total_classical_20261226'/'aggregate.json')
    s=(D/'audit.py').read_text()
    for token in ('zt[t],Xt[t],Xt[h]','residual=totals(zt)-totals(bt)-pred','StandardScaler().fit(Xt)','sc=residual.std(axis=0)','EPOCHS=(0,64,128)','callback(ep,z)'):
        need(token in s,'source OOF selection contract')
    data={}
    for p in 'np':
        (file,)=Path('track1_in').glob(f'extracted/*/data/wac_train_{p}.csv')
        with file.open() as f:data[p]=[(r['design_id'],tuple(map(float,(r[k] for k in GEO))),float(r['wac'])) for r in csv.DictReader(f)]
        need(len(data[p])==len({i for i,_,_ in data[p]})==len({g for _,g,_ in data[p]})==800,'unique input geometry')
    checks={};cp=bp=0
    for name,v in cells.items():
        p,lab=name.split('_',1);rows=data[p];depth={i:w for i,_,w in rows}
        if lab=='low':cut=qtile(list(depth.values()),.2);h={i for i,w in depth.items() if w<=cut}
        elif lab=='high':cut=qtile(list(depth.values()),.8);h={i for i,w in depth.items() if w>=cut}
        else:
            salt='ASK-WAC-RESTRICT-v1' if lab=='random_new' else 'ASK-WAC-ANCHOR-v1'
            h=set(sorted(depth,key=lambda i:hashlib.sha256(f'{salt}:{p}:{i}'.encode()).digest())[:160])
        t=set(depth)-h
        dh=lambda i:hashlib.sha256(f'ASK-WAC-TABM-NESTED-v1:{p}:{lab}:{i}'.encode()).digest()
        iv=set(sorted(t,key=lambda i:(depth[i],dh(i)) if lab=='low' else (-depth[i],dh(i)) if lab=='high' else (dh(i),))[:128]);it=t-iv
        need([len(t),len(h),len(it),len(iv)]==[v['train'],v['held'],v['inner_fit'],v['inner_val']]==[640,160,512,128],'split sizes')
        need(not h&it and not h&iv and not it&iv,'ID splits')
        gp={i:g for i,g,_ in rows}
        need(not {gp[i] for i in h}&{gp[i] for i in t} and not {gp[i] for i in it}&{gp[i] for i in iv},'geometry splits')
        if lab=='low':need(max(depth[i] for i in iv)<=min(depth[i] for i in it),'low inner')
        if lab=='high':need(min(depth[i] for i in iv)>=max(depth[i] for i in it),'high inner')
        need(v['inner_validation']==('depth_tail' if lab in ('low','high') else 'hash'),'inner strategy')
        vals(v['inner_restricted']);ranks=[]
        need(len(v['inner_search'])==2,'two bases')
        for base,rec in enumerate(v['inner_search']):
            need(rec['base']==base and tuple(e['epoch'] for e in rec['epochs'])==EPOCHS,'inner base/checkpoint')
            check_stack(rec['diag'],it,p,lab,'inner',base,EPOCHS)
            for e in rec['epochs']:
                need(e['base']==base,'inner epoch base')
                vals(e['metrics'])
                close(e['score'],selscore(e['metrics'],v['inner_restricted']),'inner score')
                ranks.append((e['score'],e['epoch'],base))
        _,ep,base=min(ranks)
        need((ep,base)==(v['selected_epoch'],v['selected_base']),'selected argmin')
        check_stack(v['diagnostics'],t,p,lab,'outer',base,(ep,))
        classical(v['fixed_classical_diagnostics'],640,0)
        for arm in ('hybrid','chosen_classical','fixed_3total_ridge','restricted'):vals(v[arm])
        for k in ALL:
            close(v['fixed_3total_ridge'][k],match['cells'][name]['fixed_ridge'][k],'fixed Ridge parity')
            close(v['restricted'][k],old['cells'][name]['metrics']['restricted_offset'][k],'restricted parity')
            if ep==0:close(v['hybrid'][k],v['chosen_classical'][k],'epoch0 identity')
        for k,r in zip(END,('Ion_MARE','Ioff_log_MAE')):close(v['direct_RBF'][k],strong['cells'][name]['endpoint']['direct_RBF'][r],'direct archived')
        need(v['parity']['direct_RBF']<=1e-10 and v['parity']['restricted']<=1e-13 and v['parity']['fixed_3total_ridge']<=1e-13,'parity bounds')
        g={f'vs_restricted_{k}':v['hybrid'][k]<=1.05*v['restricted'][k] for k in ALL}
        g.update({f'vs_direct_RBF_{k}':v['hybrid'][k]<=1.05*v['direct_RBF'][k] for k in END})
        b={k:v['hybrid'][k]<=1.05*v['chosen_classical'][k] for k in ALL}
        need(g==v['no_harm_gates'] and b==v['vs_chosen_classical_no_harm'],'cell gates')
        cp+=sum(g.values());bp+=sum(b.values());checks[name]={'base':base,'epoch':ep,'noharm':sum(g.values())}
    if complete:
        a=load(D/'aggregate.json');need(a['cells']==cells and not a['adopted'],'final atomic/no adoption')
        need(tuple(map(tuple,a['bases']))==BASES and tuple(a['epochs'])==EPOCHS,'final config')
        groups={'all8':list(cells),'depth4':[n for n in cells if n.endswith(('_low','_high'))],'hash4':[n for n in cells if n.endswith(('_random','_random_new'))]}
        core={}
        for gr,ns in groups.items():
            means={arm:{k:statistics.mean(cells[n][arm][k] for n in ns) for k in cells[ns[0]][arm]} for arm in ('restricted','direct_RBF','fixed_3total_ridge','chosen_classical','hybrid')}
            for arm,m in means.items():
                for k,x in m.items():close(x,a['groups'][gr][arm][k],'group mean')
            g={f'{arm}_{k}':means['hybrid'][k]<=.95*means[arm][k] for arm in ('restricted','direct_RBF','chosen_classical','fixed_3total_ridge') for k in END}
            need(g==a['diagnostic_group_gates'][gr],'group gates')
            if gr=='all8':core={k:v for k,v in g.items() if k.startswith(('restricted_','direct_RBF_'))}
            for base in range(2):
                for ei,ep in enumerate(EPOCHS):close(a['inner_scores'][gr][f'base{base}_epoch{ep}'],statistics.mean(cells[n]['inner_search'][base]['epochs'][ei]['score'] for n in ns),'inner group scores')
        need(a['selected_counts']==dict(collections.Counter(f"base{v['selected_base']}_epoch{v['selected_epoch']}" for v in cells.values())),'selection counts')
        need(core==a['gates_all8'],'core gate')
        need(a['cell_no_harm_pass']==cp and a['cell_no_harm_total']==72 and a['vs_chosen_classical_no_harm_pass']==bp and a['vs_chosen_classical_no_harm_total']==56,'cell counts')
        need(a['research_gate']==(all(core.values()) and cp==72),'research gate')
        summary={'mandatory_pooled_pass':sum(core.values()),'mandatory_cell_pass':cp,'chosen_classical_cell_pass':bp,'research_gate':a['research_gate']}
    else:summary={'status':'INCOMPLETE no final outcome'}
    res={'scope':'Static source/receipt checks; OOF inputs independent split rebuild, no model repeats; no private rows exposed','checks_passed':count,'complete':complete,'cells':checks,**summary}
    (OUT/'crossfit_verification_safe.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res))
if __name__=='__main__':main()
