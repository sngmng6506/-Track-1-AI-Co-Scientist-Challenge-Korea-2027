"""Prelocked complementary nominal FO3 proxies on observed paired held curves; no actual circuit truth."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import sys,hashlib,json,subprocess
from pathlib import Path
import numpy as np,pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import kendalltau
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sram_observed_write_root'))
from observed_write_root import prepare,predictions,metric_diff,r,need,ARMS,metrics,errors
from mbcfet_kit.compact import VDD,VD_GRID,C_WIRE,FANOUT,BOUNDS,process_ok,logic_metrics
CAPS=(3e-9,6e-9)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def positive(a):return np.all(np.isfinite(a)) and (a>0).all()
def device(y):
    need(y.shape[1]==58 and np.isfinite(y).all(),'curve schema')
    v=y[:,36:44];need((np.diff(v,axis=1)>=0).all(),'nonmonotone observed/predicted full gate; HOLD')
    hi=np.searchsorted(VD_GRID,VDD/2);lo=hi-1
    t=(VDD/2-VD_GRID[lo])/(VD_GRID[hi]-VD_GRID[lo])
    mid=v[:,lo]*(1-t)+v[:,hi]*t
    pch=PchipInterpolator(VD_GRID,v,axis=1,extrapolate=False)(VDD/2)
    ieff=.5*(mid+y[:,35]);ieffp=.5*(pch+y[:,35])
    cap=(1.5*y[:,57]+1.9*y[:,44])/.85
    leak=10**y[:,14]
    need(all(positive(x) for x in (ieff,ieffp,cap,leak)),'nonpositive device proxy')
    return dict(ieff=ieff,ieffp=ieffp,cap=cap,leak=leak)
def exact_cap(f):return (3*.7*f['Cint'].to_numpy()+8*(f.Cgc.to_numpy()+f.Cfr.to_numpy()+f.Cis.to_numpy()))
def pair(pn,pp,wn,wp,rks=('ieff','cap')):
    cl=pn[rks[1]]+pp[rks[1]]+0.15e-18*(wn+wp+20.)+C_WIRE
    tpd=.25*VDD*cl*(1/pn[rks[0]]+1/pp[rks[0]])
    leak=.5*(pn['leak']+pp['leak']);need(positive(cl) and positive(tpd) and positive(leak),'nonpositive pair proxy')
    return dict(tpd=tpd,leak=leak,cl=cl)
def stats(v):
    v=np.asarray(v,float);need(v.size>0 and np.isfinite(v).all(),'invalid metric')
    return dict(mean=float(v.mean()),p95=float(np.quantile(v,.95)),max=float(v.max()))
def err(p,o):
    z=p/o-1.;return dict(MARE=float(abs(z).mean()),p95_relative=float(np.quantile(abs(z),.95)),signed_relative=float(z.mean()))
def timing(pred,obs,leg):
    if len(obs['tpd'][leg])>=2:
        kt=float(kendalltau(obs['tpd'][leg],pred['tpd'][leg]).statistic);need(np.isfinite(kt),'rank')
    else:kt=None
    el=np.log10(pred['leak']/obs['leak'])
    return dict(tpd=err(pred['tpd'],obs['tpd']),cl=err(pred['cl'],obs['cl']),leak_log_abs=stats(abs(el)),
        leak_optimism=stats(np.maximum(-el,0)),legal_kendall_tau=kt)
def top5(v,allowed):
    a=np.flatnonzero(allowed);ix=np.argsort(v[a],kind='stable');return a[ix[:5]]
def select(p,o,leg,cap):
    actual=leg&(o['leak']<=cap);proposal=leg&(p['leak']<=cap);ora=top5(o['tpd'],actual);pick=top5(p['tpd'],proposal)
    overlap=len(set(ora)&set(pick));bad=int((~actual[pick]).sum())
    top1=float(o['tpd'][pick[0]]/o['tpd'][ora[0]]-1) if len(ora) and len(pick) and actual[pick[0]] else None
    reg=float(o['tpd'][pick].mean()/o['tpd'][ora].mean()-1) if len(ora)==len(pick)==5 and bad==0 else None
    kt=float(kendalltau(o['tpd'][actual],p['tpd'][actual]).statistic) if actual.sum()>=2 else None
    if kt is not None:need(np.isfinite(kt),'conditional rank')
    return dict(actual_feasible=int(actual.sum()),pred_feasible=int(proposal.sum()),false_eligible=int((proposal&~actual).sum()),missed_eligible=int((actual&~proposal).sum()),
                picks=len(pick),oracle_picks=len(ora),unsafe_picks=bad,shortage=max(0,len(ora)-len(pick)),overlap=overlap,
                oracle_recall=overlap/len(ora) if len(ora) else None,top1_valid_regret=top1,top5_all_valid_regret=reg,actual_feasible_kendall_tau=kt)
def sensitivity(obs,alt,legal):
    z={}
    for cap in CAPS:
        allowed=legal&(obs['leak']<=cap);a=top5(obs['tpd'],allowed);b=top5(alt['tpd'],allowed)
        z[str(round(cap*1e9))]={'primary_top5':len(a),'alternate_overlap':len(set(a)&set(b))}
    return z
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    inputs,folds,pairs,sig=prepare()
    legal={}
    for j in range(5):
        hs={p:inputs[p].loc[folds[p]==j] for p in 'np'};ii={'n':pairs[j][0],'p':pairs[j][1]};ok={}
        for p in 'np':
            h=hs[p];inside=np.logical_and.reduce([(h[k].to_numpy()>=BOUNDS[k][0])&(h[k].to_numpy()<=BOUNDS[k][1]) for k in r.GEO]);ok[p]=inside&process_ok({k:h[k].to_numpy() for k in r.GEO})
        legal[j]=ok['n'][ii['n']]&ok['p'][ii['p']]
    legalhash=hashlib.sha256(b''.join(np.ascontiguousarray(legal[j],dtype=np.uint8).tobytes() for j in range(5))).hexdigest()
    setup={'pairing_sha256':sig,'frozen_both_legal_counts':[int(legal[j].sum()) for j in range(5)],'legal_mask_sha256':legalhash}
    lock=HERE/'PAIR_LEGAL_LOCK.json'
    if lock.exists():need(json.loads(lock.read_text())==setup,'pair legal drift')
    else:lock.write_text(json.dumps(setup,indent=2)+'\n')
    print('INPUT_ONLY_PAIR_LOCK',setup,flush=True)
    d={p:pd.read_csv(r.KIT/'data'/f'device_train_{p}.csv') for p in 'np'};old=json.loads((HERE.parent/'task1_vt_offset_oof'/'aggregate.json').read_text())
    cols={p:[k for k in d[p] if k.startswith(('logId_','Id_','Cgg_'))] for p in 'np'}
    for p in 'np':
        need(inputs[p].equals(d[p][inputs[p].columns]) and len(cols[p])==58 and cols[p][14]=='logId_vd0.65_vg0.00' and cols[p][35]=='Id_vg0.325_vd0.650' and all(k.startswith('Id_vg0.65_vd')for k in cols[p][36:44]) and all(k.startswith('Cgg_')for k in cols[p][44:58]),'read order/curve schema')
    raw={a:{'pair':[],'ex':[],'dev':{p:[] for p in 'np'}} for a in ARMS};obslist=[];altlist=[];obsdev={p:[] for p in 'np'};fs=[];fp=[]
    for j in range(5):
        nidx,pidx,di=pairs[j];ii={'n':nidx,'p':pidx};h={};arms={};s={};obsd={}
        for p in 'np':
            st=folds[p]==j;tr,te=d[p].loc[~st],d[p].loc[st];h[p]=te[r.GEO].copy()
            need(set(tr.design_id).isdisjoint(te.design_id) and set(map(tuple,tr[r.GEO].to_numpy())).isdisjoint(set(map(tuple,h[p].to_numpy()))),'held leak')
            arms[p],er=predictions(tr,h[p],cols[p]);need(set(arms[p])==set(ARMS) and not er,'held model');s[p]=r.shares(tr);y=te[cols[p]].to_numpy(float)
            z=device(y);z['noisy_cp_cap']=exact_cap(te);need(positive(z['noisy_cp_cap']),'observed extracted cap invalid');obsd[p]={k:v[ii[p]]for k,v in z.items()};obsdev[p].append(obsd[p])
            for a in ARMS:
                f=arms[p][a][1];m=metrics(y,f,errors(y,f));delta=metric_diff(m,old['cells'][p+'_'+str(j)]['metrics'][a]);need(delta<=1e-10,'prior metric mismatch');fp.append(delta)
        wn=h['n'].W.to_numpy()[nidx];wp=h['p'].W.to_numpy()[pidx]
        o=pair(obsd['n'],obsd['p'],wn,wp);a0=pair(obsd['n'],obsd['p'],wn,wp,('ieffp','cap'));a1=pair(obsd['n'],obsd['p'],wn,wp,('ieff','noisy_cp_cap'))
        obslist.append(o);altlist.append((a0,a1))
        f={'pairs':len(wn),'both_legal':int(legal[j].sum()),'observed_proxy_sensitivity':{'PCHIP':{'delay':err(a0['tpd'],o['tpd']),'decision':sensitivity(o,a0,legal[j])},
          'extracted_CP_cap':{'delay':err(a1['tpd'],o['tpd']),'decision':sensitivity(o,a1,legal[j])}},'models':{}}
        for a in ARMS:
            dev={};cp={}
            for p in 'np':
                z=device(arms[p][a][1]);dev[p]={k:v[ii[p]]for k,v in z.items()};raw[a]['dev'][p].append(dev[p])
                cp[p]={k:v[ii[p]] for k,v in r.decode(arms[p][a][0],h[p].W.to_numpy(),s[p]).items()}
            pp=pair(dev['n'],dev['p'],wn,wp);ex=logic_metrics(cp['n'],cp['p'])
            need(np.max(abs(np.log10(pp['leak']/ex['leak'])))<1e-10 and positive(ex['tpd']),'exact leak mismatch')
            raw[a]['pair'].append(pp);raw[a]['ex'].append(ex)
            f['models'][a]={'same_grid':timing(pp,o,legal[j]),'exact_to_primary_proxy':err(ex['tpd'],o['tpd']),'exact_to_PCHIP_proxy':err(ex['tpd'],a0['tpd']),
                'exact_to_extracted_CP_cap_proxy':err(ex['tpd'],a1['tpd']),'exact_grid_shift':err(ex['tpd'],pp['tpd']),
                'selection':{str(round(cap*1e9)):select(pp,o,legal[j],cap) for cap in CAPS}}
        fs.append(f);print('FOLD',j,[(a,f['models'][a]['same_grid']['tpd']['MARE'],[f['models'][a]['selection'][c]['overlap']for c in ('3','6')])for a in ARMS],flush=True)
    cat=lambda aa:{k:np.concatenate([r[k]for r in aa])for k in aa[0]}
    o=cat(obslist);a0=cat([a[0]for a in altlist]);a1=cat([a[1]for a in altlist]);lg=np.concatenate(list(legal.values()))
    ag={};devpool={p:cat(obsdev[p])for p in 'np'}
    for a in ARMS:
        pp=cat(raw[a]['pair']);ex=cat(raw[a]['ex']);dev={p:cat(raw[a]['dev'][p])for p in 'np'}
        selection={}
        for cap in ('3','6'):
            rr=[f['models'][a]['selection'][cap]for f in fs];sums={k:sum(t[k]for t in rr) for k in ('actual_feasible','pred_feasible','false_eligible','missed_eligible','picks','oracle_picks','unsafe_picks','shortage','overlap')}
            sums['recall']=sums['overlap']/sums['oracle_picks'] if sums['oracle_picks'] else None
            for k in ('top1_valid_regret','top5_all_valid_regret'):
                z=[t[k]for t in rr if t[k]is not None];sums[k+'_defined_folds']=len(z);sums[k+'_mean_over_defined']=float(np.mean(z)) if len(z) else None
            selection[cap]=sums
        ag[a]={'same_grid':timing(pp,o,lg),'exact_to_primary_proxy':err(ex['tpd'],o['tpd']),'exact_to_PCHIP_proxy':err(ex['tpd'],a0['tpd']),
               'exact_to_extracted_CP_cap_proxy':err(ex['tpd'],a1['tpd']),'exact_grid_shift':err(ex['tpd'],pp['tpd']),'selection':selection,
               'per_device':{p:{k:err(dev[p][k],devpool[p][k])for k in ('ieff','cap')} for p in 'np'}}
    sensitivity0={'PCHIP':err(a0['tpd'],o['tpd']),'extracted_CP_cap':err(a1['tpd'],o['tpd'])}
    for kind,z in sensitivity0.items():
        z['oracle_selection_overlap']={cap:{'primary_top5':sum(f['observed_proxy_sensitivity'][kind]['decision'][cap]['primary_top5']for f in fs),'alternate_overlap':sum(f['observed_proxy_sensitivity'][kind]['decision'][cap]['alternate_overlap']for f in fs)}for cap in ('3','6')}
    gates={};x=ag['offset_RBF']
    for b0 in ('B','B_RBF'):
        b=ag[b0];g={'timing_MARE_ge10pct_gain':x['same_grid']['tpd']['MARE']<=.9*b['same_grid']['tpd']['MARE'],
                    'timing_p95_nonincrease':x['same_grid']['tpd']['p95_relative']<=b['same_grid']['tpd']['p95_relative']}
        for cap in ('3','6'):
            g[cap+'_false_eligible_per_fold_nonincrease']=all(f['models']['offset_RBF']['selection'][cap]['false_eligible']<=f['models'][b0]['selection'][cap]['false_eligible']for f in fs)
            g[cap+'_false_eligible_pooled_nonincrease']=x['selection'][cap]['false_eligible']<=b['selection'][cap]['false_eligible']
            for t in ('unsafe_picks','shortage'):
                g[cap+'_'+t+'_nonincrease']=x['selection'][cap][t]<=b['selection'][cap][t]
            g[cap+'_overlap_nondecrease']=x['selection'][cap]['overlap']>=b['selection'][cap]['overlap']
        gates[b0]=g
    out={'scope':'Artificial geometry-matched pairs on supplied held nominal curves; proxy timing/leakage, no actual common-geometry inverter, MC p99 or official score','pair_lock':setup,'archived_metric_pairs_checked':len(fp),'archive_max_diff':max(fp),
         'source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'folds':fs,'models':ag,'observed_proxy_sensitivity':sensitivity0,'gates':gates,
         'PCHIP_difference_exceeds_same_grid_MARE_gain_vs_B_RBF':sensitivity0['PCHIP']['MARE']>max(0.,ag['B_RBF']['same_grid']['tpd']['MARE']-x['same_grid']['tpd']['MARE']),
         'CP_cap_difference_exceeds_same_grid_MARE_gain_vs_B_RBF':sensitivity0['extracted_CP_cap']['MARE']>max(0.,ag['B_RBF']['same_grid']['tpd']['MARE']-x['same_grid']['tpd']['MARE'])}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('RESULT',[(a,ag[a]['same_grid']['tpd'],ag[a]['selection'])for a in ARMS],gates,flush=True)
if __name__=='__main__':main()
