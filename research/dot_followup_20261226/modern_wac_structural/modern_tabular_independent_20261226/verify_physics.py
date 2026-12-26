"""Physics-aligned TabM static aggregate checks (no model/simulator calls)."""
from pathlib import Path
import csv, json, hashlib, math, statistics, re, difflib
P=Path('track1_private').resolve()
D=P/'wac_tabm_physics_loss_20261226'
OUT=Path(__file__).resolve().parent
END=('ion_mare','ioff_log_mae')
PRIO=('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
ALL=END+PRIO
PANELS=('low','high','random','random_new')
LAM=(0.,.1,1.,10.)
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
count=0
def need(x,msg):
    global count
    if not x:raise AssertionError(msg)
    count+=1
def close(a,b,msg):
    need(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14),msg)
def load(p):return json.loads(Path(p).read_text())
def quantile(x,q):
    a=sorted(x);j=(len(a)-1)*q;i=math.floor(j);u=j-i
    return a[i]*(1-u)+a[math.ceil(j)]*u
def validmetrics(m):
    need(set(m)==set(ALL),'metric schema')
    need(all(math.isfinite(x) and x>=0 for x in m.values()),'finite nonnegative metrics')
def diagcheck(d,rows):
    need(d['steps']==48*(rows//64) and d['parameters']==4512,'fixed training budget/architecture')
    need(d['zero_depth_exact'] and d['core_frozen_exact'] and d['wall_s']>0,'physical/runtime receipt')
    need(math.isfinite(d['cp_MSE']) and d['cp_MSE']>=0 and math.isfinite(d['endpoint_scaled_MSE']) and d['endpoint_scaled_MSE']>=0,'training metric valid')
    need(len(d['endpoint_train_scales_decades'])==2 and all(math.isfinite(s) and s>=1e-5 for s in d['endpoint_train_scales_decades']),'train scales floor')
def main():
    oldsrc=(D/'audit_before_numeric_check_fix.py').read_text()
    src=(D/'audit_physics.py').read_text()
    want=oldsrc.replace('def log_endpoint(rs,core,gate,derivative=True):','def log_endpoint(rs,core,gate,derivative=True,iters=24):')
    want=want.replace('I=c.ids(cp,gate,c.VDD)','I=c.ids(cp,gate,c.VDD,iters=iters)')
    want=want.replace('log_endpoint(np.exp(r+h),core,gate,False)-log_endpoint(np.exp(r-h),core,gate,False)','log_endpoint(np.exp(r+h),core,gate,False,48)-log_endpoint(np.exp(r-h),core,gate,False,48)')
    want=want.replace("'checked_train_rows':len(r),'fd_log_step':h}","'checked_train_rows':len(r),'fd_log_step':h,'fd_check_root_iters':48,'forward_root_iters':24}")
    need(src==want,'only pretraining FD precision and diagnostic fix')
    fail=(D/'BEFORE_TRAINING_FD_CHECK_FAILURE.log').read_text()
    need('train-only implicit log-Rs FD mismatch' in fail and 'CELL ' not in fail,'original pretraining failure retained')
    old=load(P/'wac_offset_transfer'/'aggregate.json')
    strong=load(P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json')
    raw={};final=None
    for line in (D/'run.log').read_text().splitlines():
        if line.startswith('CELL '):
            _,n,obj=line.split(' ',2)
            need(n not in raw,'duplicate cell')
            raw[n]=json.loads(obj)
        elif line.startswith('AGGREGATE '):final=json.loads(line.split(' ',1)[1])
    data={}
    for p in 'np':
        (file,)=Path('track1_in').glob(f'extracted/*/data/wac_train_{p}.csv')
        with file.open() as f:
            data[p]=[(r['design_id'],tuple(map(float,(r[k] for k in GEO))),float(r['wac'])) for r in csv.DictReader(f)]
        need(len(data[p])==len({i for i,_,_ in data[p]})==len({g for _,g,_ in data[p]})==800,'ID/geometry cardinality')
    cells={};counts={'CP_only':0,'selected':0}
    for n,v in raw.items():
        p,lab=n.split('_',1);rows=data[p]
        if lab=='low':
            cut=quantile([w for _,_,w in rows],.2);h={i for i,_,w in rows if w<=cut}
        elif lab=='high':
            cut=quantile([w for _,_,w in rows],.8);h={i for i,_,w in rows if w>=cut}
        else:
            salt='ASK-WAC-RESTRICT-v1' if lab=='random_new' else 'ASK-WAC-ANCHOR-v1'
            h=set(sorted([i for i,_,_ in rows],key=lambda i:hashlib.sha256(f'{salt}:{p}:{i}'.encode()).digest())[:160])
        t={i for i,_,_ in rows}-h
        iv=set(sorted(t,key=lambda i:hashlib.sha256(f'ASK-WAC-TABM-PHYSICS-v1:{p}:{lab}:{i}'.encode()).digest())[:128])
        it=t-iv
        need([len(t),len(h),len(it),len(iv)]==[v['train'],v['held'],v['inner_train'],v['inner_held']]==[640,160,512,128],'split sizes')
        need(not h&it and not h&iv and not it&iv,'ID split disjoint')
        gp={i:g for i,g,_ in rows}
        need(not {gp[i] for i in h}&{gp[i] for i in t},'outer geometry split disjoint')
        need(not {gp[i] for i in it}&{gp[i] for i in iv},'inner geometry split disjoint')
        for k,r in v['gradient_train_only'].items():
            need(k in ('Ion','Ioff'),'gradient endpoints')
            need(r['parity_max_abs_log10']<=5e-14 and r['checked_train_rows']==32 and r['fd_log_step']==.01,'gradient forward parity/size')
            need(r['fd_check_root_iters']==48 and r['forward_root_iters']==24,'FD vs forward precision')
            need(math.isfinite(r['fd_max_abs_decades_per_log_Rs']) and math.isfinite(r['fd_max_relative_where_derivative_gt_1e-6']),'FD finite summary')
            # Source records per-row OR check, only maxima available to auditor; cannot prove all per-row ratios here.
        validmetrics(v['inner_restricted'])
        need(tuple(map(float,v['inner']))==LAM,'fixed lambda grid')
        rank=[];scales=[]
        for a in LAM:
            r=v['inner'][str(a)];validmetrics(r['metrics']);diagcheck(r['diagnostics'],512)
            fails=sum(r['metrics'][k]>1.05*v['inner_restricted'][k] for k in PRIO)
            need(r['CP_proxy_no_harm_failures']==fails,'inner priority')
            s=sum(r['metrics'][k]/max(v['inner_restricted'][k],1e-15) for k in END)
            close(s,r['endpoint_ratio_sum'],'inner endpoint criterion')
            rank.append((fails,s,a))
            scales.append(r['diagnostics']['endpoint_train_scales_decades'])
        need(all(x==scales[0] for x in scales),'same inner train loss scales all lambda')
        selected=min(rank)[2]
        need(selected==v['selected_lambda'],'lambda selection')
        diagcheck(v['diagnostic_control'],640);diagcheck(v['diagnostic_selected'],640)
        need(v['diagnostic_control']['endpoint_train_scales_decades']==v['diagnostic_selected']['endpoint_train_scales_decades'],'same outer train scales')
        if selected==0:
            need(v['diagnostic_control']==v['diagnostic_selected'] and v['CP_only']==v['selected'],'lambda0 identical ablation')
        for k in ALL:close(v['restricted'][k],old['cells'][n]['metrics']['restricted_offset'][k],'restricted archived')
        for k,key in zip(END,('Ion_MARE','Ioff_log_MAE')):
            close(v['direct_RBF'][k],strong['cells'][n]['endpoint']['direct_RBF'][key],'direct archived')
        need(v['parity']['restricted']<=1e-13 and v['parity']['direct_RBF']<=1e-10,'exact archived parity')
        for arm in counts:
            validmetrics(v[arm]);g={f'vs_restricted_{k}':v[arm][k]<=1.05*v['restricted'][k] for k in ALL}
            g.update({f'vs_direct_RBF_{k}':v[arm][k]<=1.05*v['direct_RBF'][k] for k in END})
            need(g==v['gates_'+arm],'cell gates')
            counts[arm]+=sum(g.values())
        cells[n]={'selected_lambda':selected,'selected_cell_pass':sum(v['gates_selected'].values())}
    if final is not None:
        need(raw==final['cells'] and len(raw)==8,'final complete log binding')
        partial=D/'partial_safe.json'
        if partial.exists():need(raw==load(partial),'atomic private receipt matches final')
        need(final['tabm_version']=='0.0.3' and not final['adopted'],'version/adoption')
        cfg=final['config'];need((cfg['epoch'],cfg['batch'],cfg['k'],cfg['width'],cfg['n_blocks'],cfg['lr'],cfg['weight_decay'],cfg['dropout'],tuple(cfg['lambdas']))==(48,64,8,32,2,.002,.0003,0.,LAM),'locked config')
        groups={'all8':list(raw),'depth4':[n for n in raw if n.endswith(('_low','_high'))],'hash4':[n for n in raw if n.endswith(('_random','_random_new'))]}
        gg={}
        for gr,ns in groups.items():
            means={arm:{k:statistics.mean(raw[n][arm][k] for n in ns) for k in raw[ns[0]][arm]} for arm in ('restricted','direct_RBF','CP_only','selected')}
            for arm,m in means.items():
                for k,x in m.items():close(x,final['groups'][gr][arm][k],'group means')
            g={arm:{f'{b}_{k}':means[arm][k]<=.95*means[b][k] for b in ('restricted','direct_RBF') for k in END} for arm in counts}
            need(g==final['pooled_gates'][gr],'pooled gates')
            gg[gr]=g
        need(counts==final['cell_no_harm_count'] and final['cell_no_harm_total']==72,'cell count')
        gate=counts['selected']==72 and all(gg['all8']['selected'].values())
        need(gate==final['research_gate'],'research gate')
        summary={'complete':True,'cell_no_harm_count':counts,'pooled_pass':sum(gg['all8']['selected'].values()),'research_gate':gate}
    else:summary={'complete':False,'status':'No final aggregate; no research outcome.'}
    out={'scope':'Static source, split reconstruction and aggregate verification; no duplicate training or model/evaluator calls. Per-row derivative claims not independently re-executed.',
         'checks_passed':count,'cells':cells,**summary}
    (OUT/'physics_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
