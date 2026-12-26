"""Independent static recalculation of TabM nested HPO, no training or model calls."""
from pathlib import Path
import csv, json, hashlib, math, statistics
P = Path("track1_private").resolve()
D = P / "wac_tabm_matched_longer_20261226"
OUT = Path(__file__).resolve().parent
END = ('ion_mare','ioff_log_mae')
PRIO = ('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
ALL = END + PRIO
GRID=[(4,128,2,.1,.001,.003,'mse',192),(4,128,2,.1,.001,.003,'huber',192),
 (8,64,1,0.,.003,.0001,'mse',192),(8,64,1,0.,.003,.0001,'huber',192)]
FIELDS = ('k','width','blocks','dropout','lr','weight_decay','loss','max_epochs')
PANELS = ('low','high','random','random_new')
GEO = ('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
count = 0
def need(x,msg):
    global count
    if not x: raise AssertionError(msg)
    count+=1
def close(a,b,msg):
    need(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-14), msg)
def load(x):return json.loads(Path(x).read_text())
def digest(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def quantile(x,q):
    a=sorted(x);j=(len(a)-1)*q;j0=math.floor(j);u=j-j0
    return a[j0]*(1-u)+a[math.ceil(j)]*u
def metric_checks(m):
    need(set(m)==set(ALL),'metric schema')
    need(all(math.isfinite(m[k]) and m[k]>=0 for k in ALL),'invalid metric')
def score(m,ref):
    r = [m[k]/max(ref[k],1e-12) for k in ALL]
    return .4*(r[0]+r[1])+.2*sum(r[2:])/5+.5*sum(max(x-1.05,0) for x in r[2:])/5
def params(cfg):
    # BatchEnsemble linear backbone, shared weight & rank-one per-member scaling/bias;
    # per-member LinearEnsemble output from 7 nonintrinsic CP coordinates.
    k,w,l,*_ = cfg
    return 9*w+k*(9+2*w)+(l-1)*(w*w+3*k*w)+k*7*(w+1)
def main():
    receipt=load(D/'partial_private.json')
    raw_cells=receipt['cells'];complete=receipt['complete']
    need(bool(complete)==(len(raw_cells)==8),'partial completion contract')
    need(set(raw_cells).issubset({p+'_'+lab for p in 'np' for lab in PANELS}),'panel names')
    need(all(digest(p)==s for p,s in receipt['private_bindings'].items()),'source/input digest mismatch')
    old=load(P/'wac_offset_transfer'/'aggregate.json')
    strong=load(P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json')
    old_single=load(P/'wac_tabm_locked'/'aggregate.json')
    # Recompute split sets from input-only fields; no labels/training.
    data={}
    for p in 'np':
        (file,)=Path('track1_in').glob(f'extracted/*/data/wac_train_{p}.csv')
        with file.open() as f:
            data[p]=[(r['design_id'],tuple(map(float,(r[k] for k in GEO))),float(r['wac'])) for r in csv.DictReader(f)]
        need(len(data[p])==800,'WAC cardinality')
        need(len({i for i,_,_ in data[p]})==800,'ID uniqueness')
        need(len({g for _,g,_ in data[p]})==800,'geometry uniqueness')
    cells={}
    for name,v in raw_cells.items():
        p,lab=name.split('_',1); rows=data[p]
        if lab=='low':
            cut=quantile([w for _,_,w in rows],.2); h={i for i,_,w in rows if w<=cut}
        elif lab=='high':
            cut=quantile([w for _,_,w in rows],.8); h={i for i,_,w in rows if w>=cut}
        else:
            salt='ASK-WAC-RESTRICT-v1' if lab=='random_new' else 'ASK-WAC-ANCHOR-v1'
            h=set(sorted([i for i,_,_ in rows], key=lambda i:hashlib.sha256(f'{salt}:{p}:{i}'.encode()).digest())[:160])
        t={i for i,_,_ in rows}-h
        depth={i:w for i,_,w in rows}
        dh=lambda i:hashlib.sha256(f'ASK-WAC-TABM-NESTED-v1:{p}:{lab}:{i}'.encode()).digest()
        inner_v=set(sorted(t,key=lambda i: (depth[i],dh(i)) if lab=='low' else (-depth[i],dh(i)) if lab=='high' else (dh(i),))[:128])
        inner_t=t-inner_v
        if lab=='low':need(max(depth[i] for i in inner_v)<=min(depth[i] for i in inner_t),'low inner tail')
        if lab=='high':need(min(depth[i] for i in inner_v)>=max(depth[i] for i in inner_t),'high inner tail')
        need([len(t),len(h),len(inner_t),len(inner_v)]==[v['train'],v['held'],v['inner_fit'],v['inner_val']]==[640,160,512,128],'split sizes')
        need(not inner_t&h and not inner_v&h and not inner_t&inner_v,'split overlaps')
        groups={i:g for i,g,_ in rows}
        need(not {groups[i] for i in h}&{groups[i] for i in t},'outer geometry overlap')
        need(not {groups[i] for i in inner_t}&{groups[i] for i in inner_v},'inner geometry overlap')
        ref=v['inner_restricted'];metric_checks(ref)
        need(len(v['inner_search'])==4,'config count')
        wins=[]
        for ci,(record,cfg) in enumerate(zip(v['inner_search'],GRID)):
            need(record['config_id']==ci,'config identity')
            expected_epochs=[e for e in (96,192) if e<=cfg[-1]]
            need([r['epoch'] for r in record['epochs']]==expected_epochs,'epoch budget')
            diag=record['diag'];need(diag['train_steps']==cfg[-1]*8,'inner step count')
            need(diag['parameters']==params(cfg),'inner parameters')
            need(diag['zero_depth_exact'] and diag['intrinsic_exact'] and diag['train_wall_s']>0,'inner physical/runtime check')
            for r in record['epochs']:
                metric_checks(r['metrics'])
                close(r['score'],score(r['metrics'],ref),'inner objective')
                wins.append((r['score'],r['epoch'],ci,r))
            best=min(record['epochs'],key=lambda r:(r['score'],r['epoch']))
            need(best==record['best'],'inner best checkpoint')
        _,ep,ci,_=min(wins,key=lambda z:z[:3])
        need((ci,ep)==(v['selected_config'],v['selected_epoch']),'selected argmin')
        diag=v['diagnostics'];need(diag['train_steps']==ep*10 and diag['parameters']==params(GRID[ci]),'outer refit budget')
        need(diag['zero_depth_exact'] and diag['intrinsic_exact'] and diag['train_wall_s']>0,'outer physical/runtime check')
        for m in ('TabM','restricted'):metric_checks(v[m])
        for k in ALL:
            close(v['restricted'][k],old['cells'][name]['metrics']['restricted_offset'][k],'restricted archived parity')
            close(v['restricted'][k],old_single['cells'][name]['restricted'][k],'restricted previous experiment parity')
        for k,n in zip(END,('Ion_MARE','Ioff_log_MAE')):
            close(v['direct_RBF'][k],strong['cells'][name]['endpoint']['direct_RBF'][n],'direct archived parity')
            close(v['direct_RBF'][k],old_single['cells'][name]['direct_RBF'][k],'direct previous experiment parity')
        need(v['parity']['restricted']<=1e-13 and v['parity']['direct_RBF']<=1e-10,'parity bounds')
        gates={f'vs_restricted_{k}':v['TabM'][k]<=1.05*v['restricted'][k] for k in ALL}
        gates.update({f'vs_direct_RBF_{k}':v['TabM'][k]<=1.05*v['direct_RBF'][k] for k in END})
        need(gates==v['no_harm_gates'],'cell gates')
        cells[name]={'selected_config':ci,'selected_epoch':ep,'inner_cutoffs':len(wins),'cell_pass':sum(gates.values())}
    if complete:
        a=load(D/'aggregate.json');need(a['cells']==raw_cells,'final/atomic cells mismatch')
        need(a['version']=='0.0.3' and not a['adopted'],'version/adoption')
        groups={'all8':list(raw_cells),'depth4':[n for n in raw_cells if n.endswith(('_low','_high'))],
            'hash4':[n for n in raw_cells if n.endswith(('_random','_random_new'))]}
        gg={}
        for gr,names in groups.items():
            expected={arm:{k:statistics.mean(raw_cells[n][arm][k] for n in names) for k in raw_cells[names[0]][arm]} for arm in ('restricted','direct_RBF','TabM')}
            for arm,m in expected.items():
                for k,x in m.items():close(x,a['groups'][gr][arm][k],'group means')
            g={f'{arm}_{k}':expected['TabM'][k]<=.95*expected[arm][k] for arm in ('restricted','direct_RBF') for k in END}
            need(g==a['diagnostic_group_gates'][gr],'pooled gates')
            gg[gr]=g
        need(gg['all8']==a['gates_all8'],'mandatory pooled gate')
        cpass=sum(z['cell_pass'] for z in cells.values())
        need(cpass==a['cell_no_harm_pass'] and a['cell_no_harm_total']==72,'mandatory cell count')
        final_gate=all(gg['all8'].values()) and cpass==72
        need(final_gate==a['research_gate'],'research gate')
        for ci,cfg in enumerate(GRID):
            record=a['inner_config_aggregates'][ci];best=[v['inner_search'][ci]['best'] for v in raw_cells.values()]
            need(record['config_id']==ci and record['config']==dict(zip(FIELDS,cfg)),'summary config')
            close(record['mean_inner_score'],statistics.mean(z['score'] for z in best),'summary inner score')
            close(record['mean_best_epoch'],statistics.mean(z['epoch'] for z in best),'summary inner epoch')
            for k in ALL:close(record['mean_inner_metrics'][k],statistics.mean(z['metrics'][k] for z in best),'summary inner metric')
            need(record['selected_count']==sum(z['selected_config']==ci for z in cells.values()),'selection frequency')
        for gr,ns in groups.items():
            for i,j,aid in ((0,1,3),(2,3,7)):
                for pos,ep in enumerate((96,192)):
                    x=[raw_cells[n]['inner_search'][i]['epochs'][pos]['score'] for n in ns]
                    y=[raw_cells[n]['inner_search'][j]['epochs'][pos]['score'] for n in ns]
                    r=a['matched_inner_loss'][gr][f'{aid}_{ep}']
                    close(r['mean_MSE_score'],statistics.mean(x),'matched mse mean')
                    close(r['mean_Huber_score'],statistics.mean(y),'matched huber mean')
                    close(r['mean_Huber_minus_MSE'],statistics.mean(b-z for z,b in zip(x,y)),'matched delta')
                    need(r['Huber_lower']==sum(b<z for z,b in zip(x,y)) and r['ties']==sum(b==z for z,b in zip(x,y)) and r['panels']==len(ns),'matched count')
        for i,r in enumerate(a['inner_96_vs_192']):
            x=[q['inner_search'][i]['epochs'][0]['score'] for q in raw_cells.values()]
            y=[q['inner_search'][i]['epochs'][1]['score'] for q in raw_cells.values()]
            close(r['mean_96_score'],statistics.mean(x),'96 mean')
            close(r['mean_192_score'],statistics.mean(y),'192 mean')
            close(r['mean_192_minus_96'],statistics.mean(b-z for z,b in zip(x,y)),'longer delta')
            need(r['192_lower']==sum(b<z for z,b in zip(x,y)) and r['ties']==sum(b==z for z,b in zip(x,y)) and r['panels']==8,'longer count')
        summary={'mandatory_pooled_pass':sum(gg['all8'].values()),'mandatory_cell_pass':cpass,'research_gate':final_gate}
    else:
        summary={'status':'INCOMPLETE - no final gate or comparison'}
    out={'scope':'Static receipt & metric recalculation only; no additional model training, validation predictions, or private row exposure.','complete':complete,'cells':cells,'checks_passed':count,**summary}
    (OUT/'matched_longer_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
