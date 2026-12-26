"""Static architecture-controlled total model audit; no prediction/training replay."""
from pathlib import Path
import csv,json,hashlib,math,statistics,re
P=Path('track1_private').resolve();D=P/'wac_structured_totals_tabm_locked';OUT=Path(__file__).resolve().parent
END=('ion_mare','ioff_log_mae')
ALL=END+('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
ARMS=('direct3','geometry_poly9','depth_poly9','classical_total')
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
PANELS=('low','high','random','random_new')
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def close(a,b,m):need(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14),m)
def load(p):return json.loads(Path(p).read_text())
def qtile(x,q):
    a=sorted(x);f=(len(a)-1)*q;i=math.floor(f);r=f-i
    return a[i]*(1-r)+a[math.ceil(f)]*r
def params(d_out):
    # BatchEnsemble 9->32->32, k=8, independent per-member output heads
    return 9*32+8*(9+2*32)+32**2+8*3*32+8*(32+1)*d_out
def main():
    source=(D/'audit.py').read_text()
    for token in ('d=np.zeros(len(w)) if arm==\'geometry_poly9\' else 2*w-1','d_out=3 if arm==\'direct3\' else 9',
                  'u.reshape(len(w),K,3,3)*basis','torch.stack([w,w*w,w*w*w]','q[part]=cp[part]*fac[:,j]',
                  'StandardScaler().fit(X)','sc=R.std(axis=0)','te=split_read(path,g,h)','seed,(),best,False'):
        need(token in source,'architecture/train source')
    need(source.index('te=split_read(path,g,h)')>source.index('for arm in ARMS:'),'held-label read after fitting')
    old=load(P/'wac_offset_transfer'/'aggregate.json');strong=load(P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json')
    classical=load(P/'wac_matched_total_classical_20261226'/'aggregate.json')
    cells={};final=None
    for line in (D/'run.log').read_text().splitlines():
        if line.startswith('AGGREGATE '):final=json.loads(line.split(' ',1)[1])
        elif re.match(r'^[np]_(low|high|random|random_new) \{',line):
            name,obj=line.split(' ',1);need(name not in cells,'duplicate logs');cells[name]=json.loads(obj)
    data={}
    for p in 'np':
        (file,)=Path('track1_in').glob(f'extracted/*/data/wac_train_{p}.csv')
        with file.open() as f:data[p]=[(r['design_id'],tuple(map(float,(r[k] for k in GEO))),float(r['wac'])) for r in csv.DictReader(f)]
        need(len(data[p])==len({i for i,_,_ in data[p]})==len({g for _,g,_ in data[p]})==800,'input unique geometry')
    gate_n={a:0 for a in ARMS};safe={};max_class=0.
    for name,v in cells.items():
        p,lab=name.split('_',1);rows=data[p];depth={i:w for i,_,w in rows}
        if lab=='low':cut=qtile(list(depth.values()),.2);h={i for i,w in depth.items() if w<=cut}
        elif lab=='high':cut=qtile(list(depth.values()),.8);h={i for i,w in depth.items() if w>=cut}
        else:
            salt='ASK-WAC-RESTRICT-v1' if lab=='random_new' else 'ASK-WAC-ANCHOR-v1'
            h=set(sorted(depth,key=lambda i:hashlib.sha256(f'{salt}:{p}:{i}'.encode()).digest())[:160])
        t=set(depth)-h
        if lab in ('low','high'):
            order=sorted(t,key=lambda i:(depth[i],i));iv=set(order[:128] if lab=='low' else order[-128:])
        else:
            iv=set(sorted(t,key=lambda i:hashlib.sha256(f'ASK-WAC-TOTAL-INNER-v1:{p}:{lab}:{i}'.encode()).digest())[:128])
        it=t-iv
        need([len(t),len(h),len(it),len(iv)]==[v['train'],v['held'],512,128]==[640,160,512,128],'split sizes')
        need(not h&it and not h&iv and not it&iv,'ID splits')
        gp={i:g for i,g,_ in rows}
        need(not {gp[i] for i in h}&{gp[i] for i in t} and not {gp[i] for i in it}&{gp[i] for i in iv},'geometry splits')
        if lab=='low':need(max(depth[i] for i in iv)<=min(depth[i] for i in it),'low inner edge')
        if lab=='high':need(min(depth[i] for i in iv)>=max(depth[i] for i in it),'high inner edge')
        need(set(v['diagnostics'])==set(ARMS[:3]),'diagnostic arms')
        for a in ARMS[:3]:
            d=v['diagnostics'][a];vals={int(k):x for k,x in d['inner_val'].items()}
            need(set(vals)=={32,64,128} and all(math.isfinite(x) and x>=0 for x in vals.values()),'inner MSE cutoffs')
            ep=min(vals,key=lambda e:(vals[e],e))
            need(d['selected_epochs']==ep,'argmin')
            need(d['params']==params(3 if a=='direct3' else 9),'architecture parameter count')
            need(d['inner_steps']==128*8 and d['outer_steps']==ep*10,'step counts')
            need(d['gradient_error']<1e-5 and d['gradient_error']>=0 and d['fit_wall_s']>0 and d['zero_depth_exact'],'FD/zero/runtime summary')
        need(v['diagnostics']['geometry_poly9']['params']==v['diagnostics']['depth_poly9']['params'],'matched network capacity')
        for a in ARMS:
            d=v['closure'][a];need(d['total_max_relative']<=1e-14 and d['share_max_absolute']<=1e-14,'closure receipt')
            m=v['metrics'][a];need(set(m)==set(ALL) and all(math.isfinite(x) and x>=0 for x in m.values()),'finite metrics')
        for k in ALL:
            close(v['metrics']['restricted'][k],old['cells'][name]['metrics']['restricted_offset'][k],'restricted parity')
            max_class=max(max_class,abs(v['metrics']['classical_total'][k]-classical['cells'][name]['fixed_ridge'][k]))
            close(v['metrics']['classical_total'][k],classical['cells'][name]['fixed_ridge'][k],'matched historical total Ridge parity')
        for k,r in zip(END,('Ion_MARE','Ioff_log_MAE')):close(v['metrics']['direct_RBF'][k],strong['cells'][name]['endpoint']['direct_RBF'][r],'direct parity')
        for a in ARMS:
            g={f'{b}_{k}':v['metrics'][a][k]<=1.05*v['metrics'][b][k] for b,ks in (('restricted',ALL),('direct_RBF',END)) for k in ks}
            need(g==v['no_harm_gates'][a],'cell noharm')
            gate_n[a]+=sum(g.values())
        for a in ('direct3','depth_poly9','classical_total'):
            g={k:v['metrics']['geometry_poly9'][k]<=1.05*v['metrics'][a][k] for k in ALL}
            need(g==v['structured_vs_controls_noharm'][a],'structure diagnostic noharm')
        safe[name]={a:v['diagnostics'][a]['selected_epochs'] for a in ARMS[:3]}
    if final:
        need(final['cells']==cells and cells==load(D/'partial_safe.json') and len(cells)==8,'final atomic log binding')
        need(final['tabm']=='0.0.3' and not final['adopted'],'version no adoption')
        cfg=final['config'];need((cfg['k'],cfg['width'],tuple(cfg['inner_epochs']),cfg['n_blocks'],cfg['dropout'],cfg['lr'],cfg['weight_decay'],cfg['batch_size'])==(8,32,(32,64,128),2,0.,.002,.0003,64),'config')
        groups={'all8':list(cells),'depth4':[n for n in cells if n.endswith(('_low','_high'))],'hash4':[n for n in cells if n.endswith(('_random','_random_new'))]}
        gg={}
        for gr,ns in groups.items():
            means={a:{k:statistics.mean(cells[n]['metrics'][a][k] for n in ns) for k in cells[ns[0]]['metrics'][a]} for a in (*ARMS,'restricted','direct_RBF')}
            for a,m in means.items():
                for k,x in m.items():close(x,final['means'][gr][a][k],'group means')
            g={a:{f'{b}_{k}':means[a][k]<=.95*means[b][k] for b in ('restricted','direct_RBF') for k in END} for a in ARMS}
            need(g==final['group_improvement_gates'][gr],'group gates')
            gg[gr]=g
            for a in ('direct3','depth_poly9','classical_total'):
                for k in ALL:close(means['geometry_poly9'][k]/means[a][k]-1,final['geometry_structure_relative_vs_controls'][gr][a][k],'structure effect')
        need(gate_n==final['gate_count'] and final['gate_total']==72,'gate counts')
        gate={a:gate_n[a]==72 and all(gg['all8'][a].values()) for a in ARMS}
        need(gate==final['research_gate'],'research gates')
        need(final['parity_max']['restricted']<=1e-13 and final['parity_max']['direct_RBF']<=1e-10,'old parity bounds')
        summary={'complete':True,'mandatory_pooled_pass':{a:sum(gg['all8'][a].values()) for a in ARMS},'cell_pass':gate_n,'research_gate':gate}
    else:summary={'complete':False,'status':'INCOMPLETE no final comparison'}
    out={'scope':'Static architecture/aggregate audit, no duplicate fitting, simulation or private row exposure. Gradient receipt only.', 'checks_passed':count,'cells':safe,'historical_fixed_ridge_metric_max_difference':max_class,**summary}
    (OUT/'structure_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
