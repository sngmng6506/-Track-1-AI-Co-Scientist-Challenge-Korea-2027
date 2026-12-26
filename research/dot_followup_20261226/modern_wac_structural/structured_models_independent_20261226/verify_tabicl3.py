"""Independent static TabICLv2 audit of local checkpoint and aggregate records; no inference."""
import json, math, statistics, re
from pathlib import Path
import hashlib
P=Path('track1_private').resolve()
D=P/'wac_tabicl_aggregate_locked_20261226'; OUT=Path(__file__).resolve().parent
END=('ion_mare','ioff_log_mae')
ALL=END+('Rs_mare','Cside_mare','Cint_mare','Ieff_cp_proxy_mare','self_polarity_delay_cp_proxy_mare')
PILOT=('n_low','p_high')
DIGEST='0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'
count=0
def need(x,msg):
    global count
    if not x:raise AssertionError(msg)
    count+=1
def close(x,y,msg):need(math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-14),'metric '+msg)
def load(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    pkg=P/'modern_tabular_env'/'venv'/'lib'
    (meta,)=pkg.glob('python*/site-packages/tabicl-2.2.1.dist-info/METADATA')
    m=meta.read_text()
    need('Name: tabicl\n' in m and 'Version: 2.2.1\n' in m and 'License: BSD 3-Clause License\n' in m,'official installed metadata')
    weights=P/'modern_tabular_env'/'weights'/'tabicl-regressor-v2-20260212.ckpt'
    need(weights.stat().st_size==114324594 and digest(weights)==DIGEST,'checkpoint local size/digest')
    s=(D/'audit.py').read_text()
    for token in ('model_path=CHECKPOINT','allow_auto_download=False',"device='cpu'","HF_HUB_OFFLINE",
                  'socket.socket.connect=local_connect','socket.socket.connect_ex=local_connect_ex',
                  'StandardScaler().fit(Xt)','m.fit(xtr,y[:,j])','delta[wh==0.]=0.',
                  'PILOT=(\'n\',\'low\')'):
        # the PILOT tuple contains an additional nesting parenthesis
        token="PILOT=(('n','low'),('p','high'))" if token.startswith('PILOT=') else token
        need(token in s,'source protocol')
    old=load(P/'wac_offset_transfer'/'aggregate.json')
    strong=load(P/'wac_composition_strong_baseline_audit_20261226'/'aggregate.json')
    cells={};a=None
    for line in (D/'run.log').read_text().splitlines():
        if line.startswith('AGGREGATE '):a=json.loads(line.split(' ',1)[1])
        elif re.match(r'^[np]_(low|high|random|random_new) \{',line):
            name,data=line.split(' ',1)
            need(name not in cells,'duplicated cell receipts')
            cells[name]=json.loads(data)
    cpass=0;pilot_pass=0
    for n,v in cells.items():
        need(v['train']==640 and v['held']==160,'panel sizes')
        d=v['diagnostics']
        need(d['heads']==3 and len(d['head_wall_s'])==3 and all(t>0 for t in d['head_wall_s']),'three local scalar heads')
        need(d['total_wall_s']>=sum(d['head_wall_s'])-1e-9 and d['peak_rss_MiB']>0,'runtime/peak memory')
        need(d['zero_depth_exact'] and d['intrinsic_exact'] and d['total_log_closure_le_1e_14'] and d['share_log_closure_le_1e_14'],'physical identities')
        for arm in ('restricted','TabICLv2'):
            need(set(v[arm])==set(ALL) and all(math.isfinite(v[arm][k]) and v[arm][k]>=0 for k in ALL),'finite metrics')
        for k in ALL:close(v['restricted'][k],old['cells'][n]['metrics']['restricted_offset'][k],'restricted archived')
        for k,name in zip(END,('Ion_MARE','Ioff_log_MAE')):
            close(v['direct_RBF'][k],strong['cells'][n]['endpoint']['direct_RBF'][name],'direct archived')
        g={f'vs_restricted_{k}':v['TabICLv2'][k]<=1.05*v['restricted'][k] for k in ALL}
        g.update({f'vs_direct_RBF_{k}':v['TabICLv2'][k]<=1.05*v['direct_RBF'][k] for k in END})
        need(g==v['no_harm_gates'],'cell gates')
        cpass+=sum(g.values())
        if n in PILOT:pilot_pass+=sum(g.values())
    if a:
        need(cells==a['cells'],'aggregate exactly bound to cell logs')
        p=load(D/'partial_private.json');need(cells==p['cells'],'atomic cell receipt parity')
        need(all(digest(Path(pth))==v for pth,v in p['private_bindings'].items()),'source/input digest parity')
        need(a==load(D/'aggregate.json'),'final aggregate parity')
        need(set(PILOT)<=set(cells),'pilot complete')
        need(a['checkpoint_sha256']==DIGEST and a['version']=='2.2.1' and not a['adopted'],'version/adoption')
        gate=pilot_pass==18
        need(a['pilot_no_harm_pass']==pilot_pass and a['pilot_no_harm_total']==18 and a['pilot_gate']==gate and a['expanded']==gate,'pilot gate')
        need(len(cells)==(8 if gate else 2),'expansion decision')
        groups={'pilot2':PILOT}
        if gate:groups.update(all8=list(cells),depth4=[k for k in cells if k.endswith(('_low','_high'))],hash4=[k for k in cells if k.endswith(('_random','_random_new'))])
        group_gates={}
        for gr,names in groups.items():
            means={arm:{k:statistics.mean(cells[n][arm][k] for n in names) for k in cells[names[0]][arm]} for arm in ('restricted','direct_RBF','TabICLv2')}
            for arm,rec in means.items():
                for k,x in rec.items(): close(x,a['groups'][gr][arm][k],'group means')
            g={f'{arm}_{k}':means['TabICLv2'][k]<=.95*means[arm][k] for arm in ('restricted','direct_RBF') for k in END}
            need(g==a['diagnostic_group_gates'][gr],'pooled gates')
            group_gates[gr]=g
        need(a['cell_no_harm_pass']==cpass and a['cell_no_harm_total']==len(cells)*9,'cell noharm count')
        need(a['research_gate']==(gate and cpass==72 and all(group_gates['all8'].values())),'research gate')
        need(a['parity_max']['restricted']<=1e-13 and a['parity_max']['direct_RBF']<=1e-10,'source parity')
        summary={'pilot_complete':True,'pilot_no_harm_pass':pilot_pass,'expanded':gate,'research_gate':a['research_gate'],'cell_no_harm_pass':cpass,'cell_no_harm_total':len(cells)*9}
    else:summary={'pilot_complete':False,'status':'No final aggregate yet; no inference conclusion.'}
    out={'scope':'Static source, local public checkpoint and aggregate metric checks; no inference or model training repeated.','checks_passed':count,'panel_count':len(cells),**summary}
    (OUT/'tabicl3_verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
