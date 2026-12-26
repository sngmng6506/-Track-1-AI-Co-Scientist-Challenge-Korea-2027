"""Task3 QLIKE static train partition, archive, aggregate and gate audit; no prediction calls."""
from pathlib import Path
import hashlib, json, math, statistics
import pandas as pd
P=Path('track1_private').resolve()
D=P/'task3_logvar_qlike_20261226';OUT=Path(__file__).resolve().parent
GEO=('Lg','Tsh','Tis','Tsp','ksp','logN','Vth0','W')
NAMES=('constant','logvar_QLIKE')
count=0
def need(x,m):
    global count
    if not x:raise AssertionError(m)
    count+=1
def close(a,b,m):
    need(math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-13),m)
def load(p):return json.loads(Path(p).read_text())
def main():
    a=load(D/'aggregate.json')
    old=load(P/'sram_avt_contract'/'aggregate.json')
    stronger=load(P/'vt_offset_task3'/'aggregate.json')
    log=(D/'run.log').read_text().splitlines()
    fin=[json.loads(l.split(' ',1)[1]) for l in log if l.startswith('AGGREGATE ')]
    need(len(fin)==1 and fin[0]==a,'final exact log binding')
    folds=[]
    for l in log:
        if l.startswith('FOLD '):
            _,p,f,r=l.split(' ',3);r=json.loads(r)
            need(r['polarity']==p and r['fold']==int(f),'fold log identity');folds.append(r)
    need(folds==a['folds'] and len(folds)==8,'fold log parity')
    need(not a['adopted'] and a['fixed_config']['ridge']==.25 and a['fixed_config']['beta_bound']==.14 and a['fixed_config']['n_draws']==40,'fixed recipe no adoption')
    src=(D/'audit.py').read_text();collect=(P/'task3_shared_shape'/'shared_shape.py').read_text()
    for tok in ("v['relative'][t].copy()","v['geom'][t].copy()","v['Y'][t].copy()","w=2*v['w'].copy()", "fac,_=factors(z,z[t],w,beta)", "norm=np.dot(w,e)","l+=.25*np.mean(np.log(v)+Y/v)","gr+=.25*np.mean(((v-Y)*r/v**2)[:,None]*(z-mean),axis=0)","RIDGE=.25;BETA_BOUND=.14","bounds=[(-BETA_BOUND,BETA_BOUND)]*2"):
        need(tok in src,'common beta train-only source')
    for tok in ('held=fold==k;train=~held','~d.design_id.isin(sid)&~pd.Series','assert len(tr)==1180','pred,_=q.fit(tr,cols)','Y=y.var(axis=1,ddof=1)','(Y-geom)[train]','w=inv[train]**2/den','center=np.sum(w[:,None]*z[train],axis=0)'):
        need(tok in collect,'original training partition and variance source')
    groups={}
    for p in 'np':
        (ff,)=Path('track1_in').glob(f'extracted/*/data/mc_train_{p}_inputs.csv')
        r=pd.read_csv(ff,usecols=['design_id',*GEO]);need(len(r)==80 and r.design_id.is_unique and not r[list(GEO)].duplicated().any(),'MC groups unique')
        (nf,)=Path('track1_in').glob(f'extracted/*/data/device_train_{p}.csv')
        n=pd.read_csv(nf,usecols=['design_id',*GEO]);need(len(n)==1200 and n.design_id.is_unique,'nominal ID count')
        (sf,)=Path('track1_in').glob(f'extracted/*/data/mc_samples_train_{p}.csv')
        sample=pd.read_csv(sf,usecols=['design_id','sample']);need(len(sample)==3200 and set(sample.design_id)==set(r.design_id) and not sample.duplicated().any() and sample.groupby('design_id').size().eq(40).all(),'40 sample index slots only')
        order=sorted(r.design_id,key=lambda i:hashlib.sha256(f'ASK2027-task3-variance-v1:{i}'.encode()).digest())
        sets=[set(order[k::4]) for k in range(4)]
        need(len(set.union(*sets))==80 and sum(map(len,sets))==80,'exact held coverage')
        groups[p]=sets
        geom={i:tuple(g) for i,g in zip(r.design_id,r[list(GEO)].itertuples(index=False,name=None))}
        for k,h in enumerate(sets):
            t=set(r.design_id)-h;hg={geom[i] for i in h};tg={geom[i] for i in t}
            need(len(h)==20 and len(t)==60 and not h&t and not tg&hg,'MC split disjoint')
            remain=[(i,tuple(g)) for i,g in zip(n.design_id,n[list(GEO)].itertuples(index=False,name=None)) if i not in h and tuple(g) not in hg]
            need(len(remain)==1180 and not {i for i,g in remain}&h and not {g for i,g in remain}&hg,'nominal held exclusion ID+geometry')
    maxfp=0.;diag={}
    for rec in folds:
        p,k=rec['polarity'],rec['fold'];need(rec['train_groups']==60 and rec['held_groups']==20,'fold group receipt')
        close(rec['train_weighted_multiplier'],1.,'train weighted mean')
        for key in ('fullbox_multiplier_range','held_multiplier_range'):
            lo,hi=rec[key];need(math.exp(-.56)-1e-12<=lo<=hi<=math.exp(.56)+1e-12,'positive correction envelope')
        need(0<=rec['negative_signed_training_residual_groups']<=60,'negative train group count')
        d=rec['fit_diag'];need(d['max_fd_abs']<1e-8 and d['kkt']<1e-7 and d['train_penalized_loss_gain']>=-1e-12 and d['iterations']<=200,'optimizer diagnostics (receipt only)')
        if k in diag:need(d==diag[k],'common beta fit diagnostic across polarities')
        else:diag[k]=d
        o=next(v for v in old['folds'] if v['polarity']==p and v['fold']==k)
        for key,x in o['metrics']['residual_plus_geometry'].items():
            close(rec['metrics']['constant'][key],x,'archived fold baseline')
            maxfp=max(maxfp,abs(rec['metrics']['constant'][key]-x))
        for arm in NAMES:
            m=rec['metrics'][arm];need(all(math.isfinite(v) for v in m.values()),'finite metrics')
            need(m['SD_MARE']>=0 and m['SD_RMSE_mV']>=0 and m['SD_mean_mV']>0 and m['observed_SD_mean_mV']>0,'valid SD')
            close(m['SD_mean_mV']-m['observed_SD_mean_mV'],m['SD_bias_mV'],'signed SD bias')
        close(rec['metrics'][NAMES[0]]['observed_SD_mean_mV'],rec['metrics'][NAMES[1]]['observed_SD_mean_mV'],'same observed target')
    need(len(diag)==4,'shared fits')
    need(maxfp<=a['parity_max']+1e-13 and a['parity_max']<1e-9,'archived parity receipt')
    for p in ('n','p','np'):
        fs=[r for r in folds if r['polarity'] in p]
        target=a['pooled'] if p=='np' else a['per_polarity'][p]
        for arm in NAMES:
            for k,x in target[arm].items():
                vals=[r['metrics'][arm][k] for r in fs]
                expected=math.sqrt(statistics.mean(z*z for z in vals)) if k=='SD_RMSE_mV' else statistics.mean(vals)
                close(x,expected,'equal-group pooled or polarity metric')
    for k,x in old['pooled']['residual_plus_geometry'].items():close(a['pooled']['constant'][k],x,'archived pooled constant')
    pa=a['pooled'];pb=a['per_polarity'];c=NAMES[1];b=NAMES[0]
    strong=stronger['variance_SD_pooled']['B_RBF']
    strongpol={v['pol']:v for v in stronger['variance_SD_per_polarity'] if v['method']=='B_RBF'}
    g={'pooled_MARE_ge5pct_gain':pa[c]['SD_MARE']<=.95*pa[b]['SD_MARE'],'pooled_RMSE_nonloss':pa[c]['SD_RMSE_mV']<=pa[b]['SD_RMSE_mV']}
    s={'pooled_MARE_ge5pct_gain':pa[c]['SD_MARE']<=.95*strong['MARE'],'pooled_RMSE_nonloss':pa[c]['SD_RMSE_mV']<=strong['RMSE_mV']}
    q={}
    for p in 'np':
        for k,alias in (('SD_MARE','MARE'),('SD_RMSE_mV','RMSE_mV')):
            g[f'{p}_{k}_within1pct']=pb[p][c][k]<=1.01*pb[p][b][k]
            s[f'{p}_{k}_within1pct']=pb[p][c][k]<=1.01*strongpol[p][alias]
        q[p+'_proper_score_ge_0.02_gain']=pb[p][c]['centered_variance_score']<=pb[p][b]['centered_variance_score']-.02
    need(g==a['gates'] and s==a['gates_strong_B_RBF'] and q==a['proper_score_gates'],'mandatory gate arithmetic')
    need(a['all_gate_pass']==(all(g.values()) and all(s.values()) and all(q.values())),'final gate')
    need(0<=a['paired_group_win_count']<=160,'paired win count in range only (no per-group values)')
    out={'scope':'Static source, held nominal/group exclusions and aggregate replay. FD/KKT receipt only; paired win count range only, no raw per-group values. No model reruns.',
         'checks_passed':count,'baseline_fold_max_abs_difference':maxfp,'matched_gate_pass_count':sum(g.values()),'strong_gate_pass_count':sum(s.values()),'proper_gate_pass_count':sum(q.values()),'research_gate':a['all_gate_pass'],'paired_win_count_reported':a['paired_group_win_count']}
    (OUT/'verification_safe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
