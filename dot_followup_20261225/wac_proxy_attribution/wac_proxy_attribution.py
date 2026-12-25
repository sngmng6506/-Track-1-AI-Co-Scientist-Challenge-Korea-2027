"""Held noisy-CP self-delay proxy attribution, fixed models only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,itertools,math,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wac_restricted'))
import wac_restricted as wr
b=wr.b;c=wr.c
KEYS=wr.KEYS;GEO=wr.GEO
CPGROUP={'Cint':('Cint',),'Cside':('Cgc','Cfr','Cis'),'Rs':('Rc','Rv','Rx'),'intrinsic':('Vt0','dibl','n','K')}
def need(x,msg):
    if not bool(x):raise ValueError(msg)
def clone(cp):return {k:np.asarray(v).copy() for k,v in cp.items()}
def load(cp):return c.FANOUT*(1.4*cp['Cint']+4*cp['Cside'])+4*cp['Cside']+2*cp['Cj']+c.C_WIRE
def ieff(cp):return c.extract(cp)['Ieff']
def delay(cp,W=None):
    t=load(cp)*c.VDD/(2*ieff(cp))
    need(np.isfinite(t).all() and (t>0).all(),'invalid delay')
    return t
def err(p,y):
    e=np.log(p/y);return dict(mare=float(np.mean(np.abs(p/y-1))),log_mse=float(np.mean(e**2)),log_rmse=float(np.sqrt(np.mean(e**2))),log_mae=float(np.mean(np.abs(e))),mean_log=float(np.mean(e)))
def endpoint_mismatch(truth,te):
    obs=c.extract(truth)
    return {k:err(obs[k],te[k].to_numpy())for k in ('Ion','Ioff')}
def shapley(loss,names):
    N=len(names);ans={}
    for j,n in enumerate(names):
        total=0
        others=[i for i in range(N) if i!=j]
        for m in range(len(others)+1):
            w=math.factorial(m)*math.factorial(N-m-1)/math.factorial(N)
            for subset in itertools.combinations(others,m):
                bit=sum(1<<i for i in subset)
                total+=w*(loss[bit]-loss[bit|1<<j])
        ans[n]=float(total)
    need(abs(sum(ans.values())-(loss[0]-loss[-1]))<1e-12,'Shapley sum')
    return ans
def cp_sub(p,t,groups,W):
    q=clone(p)
    for g in groups:
        for key in CPGROUP[g]:q[key]=t[key]
    return c.finalize(q,W)
def attribution(p,t,W):
    y=delay(t);base=delay(p);P=c.logic_metrics(p,p)['tpd'];Y=c.logic_metrics(t,t)['tpd']
    need(np.allclose(base,P,rtol=1e-13,atol=1e-30) and np.allclose(y,Y,rtol=1e-13,atol=1e-30),'proxy logic mismatch')
    Lp,Lt=load(p),load(t);Ip,It=ieff(p),ieff(t)
    drive=err(c.VDD*Lp/(2*It),y)
    single={'Ieff':drive}
    for tag in CPGROUP:single[tag]=err(delay(cp_sub(p,t,[tag],W)),y)
    names3=('Cint','Cside','Ieff');ls3=[]
    for bit in range(8):
        cp=cp_sub(p,t,[n for i,n in enumerate(names3[:2])if bit>>i&1],W)
        I=It if bit>>2&1 else Ip
        ls3.append(err(load(cp)*c.VDD/(2*I),y)['log_mse'])
    names4=tuple(CPGROUP);ls4=[]
    for bit in range(16):
        q=cp_sub(p,t,[n for i,n in enumerate(names4)if bit>>i&1],W)
        ls4.append(err(delay(q),y)['log_mse'])
    eb=err(base,y);need(abs(ls3[0]-eb['log_mse'])<1e-12 and abs(ls4[0]-eb['log_mse'])<1e-12 and abs(ls3[-1])<1e-20 and abs(ls4[-1])<1e-20,'subset endpoints')
    el=np.log(Lp/Lt);ei=np.log(Ip/It)
    z={'load_second_moment':float(np.mean(el**2)),'drive_second_moment':float(np.mean(ei**2)),'negative_two_crossmoment':float(-2*np.mean(el*ei))}
    need(abs(sum(z.values())-eb['log_mse'])<1e-12,'exact log error identity')
    return dict(base=eb,single=single,shapley3=shapley(ls3,names3),shapley4=shapley(ls4,names4),log_identity=z)
def noise_scenario(t,W):
    # Log-parameter coordinate derivatives, assuming hypothetical independent
    # equal-SD centered extraction perturbations. No distribution fitted.
    h=1e-4;d={}
    for k in KEYS:
        p=clone(t);q=clone(t);p[k]*=np.exp(h);q[k]*=np.exp(-h)
        p=c.finalize(p,W);q=c.finalize(q,W)
        d[k]=(np.log(delay(p))-np.log(delay(q)))/(2*h)
    groups={k:np.sum([d[j]**2 for j in js],axis=0)for k,js in CPGROUP.items()}
    total=sum(groups.values())
    return dict(total_sensitivity2_mean=float(np.mean(total)),groups_sensitivity2_mean={k:float(np.mean(v))for k,v in groups.items()},
                rms_sd_at_1pct=float(np.sqrt(np.mean(total))*.01),rms_sd_at_2pct=float(np.sqrt(np.mean(total))*.02),
                group_shares={k:float(np.mean(v)/np.mean(total))for k,v in groups.items()})
def main():
    prior=json.loads((HERE.parent/'wac_restricted/aggregate.json').read_text())['cells']
    nom=b.fit_model('kit_area');cells={}
    for p in 'np':
        d=pd.read_csv(b.KIT/'data'/f'wac_train_{p}.csv')
        need(len(d)==800 and d.design_id.is_unique,'WAC IDs')
        base=nom({k:d[k].to_numpy()for k in GEO},p);zb=wr.encode(base);zt=wr.encode({k:d[k].to_numpy()for k in KEYS});X=b.feature_raw(d);w=d.wac.to_numpy()
        for label in ('low','high'):
            h=wr.mask(d,label,p);t=~h;te=d.loc[h];W=te.W.to_numpy()
            need(h.sum()==160 and t.sum()==640 and set(d.design_id[t]).isdisjoint(set(te.design_id)),'held split')
            need(set(map(tuple,d.loc[t,GEO].to_numpy())).isdisjoint(set(map(tuple,te[GEO].to_numpy()))),'geometry overlap')
            sx=StandardScaler().fit(X[t]);x=sx.transform(X);xx=np.column_stack([x,w]);sw=StandardScaler().fit(xx[t]);xx=sw.transform(xx)
            poly=PolynomialFeatures(3,include_bias=False).fit(xx[t]);f=poly.transform(xx);sf=StandardScaler().fit(f[t]);f=sf.transform(f)
            sy=StandardScaler().fit(zt[t]);md=Ridge(alpha=.1).fit(f[t],sy.transform(zt[t]));direct=sy.inverse_transform(md.predict(f[h]))
            fa=wr.anchor_features(x,w);res=zt-zb;scale=np.std(res[t],axis=0);need((scale>0).all(),'residual scale')
            ma=Ridge(alpha=.1,fit_intercept=False).fit(fa[t],res[t]/scale);restricted=zb[h]+ma.predict(fa[h])*scale
            cols=[KEYS.index(k)for k in ('Vt0','dibl','n','K')];restricted[:,cols]=zb[h][:,cols]
            truth=c.finalize({k:te[k].to_numpy()for k in KEYS},W);key=p+'_'+label
            row={'held':len(te),'supplied_CP_endpoint_mismatch':endpoint_mismatch(truth,te),'hypothetical_noise':noise_scenario(truth,W),'models':{}}
            for name,z in [('direct_WAC',direct),('restricted_B',restricted)]:
                pp=wr.decode(z,W);m=wr.metrics(pp,te,truth)
                need(all(abs(v-prior[key]['metrics'][name][k])<1e-10 for k,v in m.items()),'archived model parity')
                row['models'][name]=attribution(pp,truth,W)
            cells[key]=row
            print(key,json.dumps(row,allow_nan=False),flush=True)
    out={'cells':cells,'equal_cell':{},'archive_parity':'all four cells and both models, all old metrics <=1e-10'}
    for name in ('direct_WAC','restricted_B'):
        rr=[z['models'][name]for z in cells.values()]
        avg=lambda xs:float(np.mean(xs))
        a={'base':{k:avg([x['base'][k]for x in rr])for k in rr[0]['base']},
           'single':{k:{j:avg([x['single'][k][j]for x in rr])for j in rr[0]['single'][k]} for k in rr[0]['single']},
           'shapley3':{k:avg([x['shapley3'][k]for x in rr])for k in rr[0]['shapley3']},
           'shapley4':{k:avg([x['shapley4'][k]for x in rr])for k in rr[0]['shapley4']},
           'log_identity':{k:avg([x['log_identity'][k]for x in rr])for k in rr[0]['log_identity']}}
        a['shapley3_fraction']={k:v/a['base']['log_mse']for k,v in a['shapley3'].items()};a['shapley4_fraction']={k:v/a['base']['log_mse']for k,v in a['shapley4'].items()}
        a['single_mare_drop_fraction']={k:1-v['mare']/a['base']['mare']for k,v in a['single'].items()}
        a['single_log_mse_drop_fraction']={k:1-v['log_mse']/a['base']['log_mse']for k,v in a['single'].items()}
        out['equal_cell'][name]=a
    rr=[z['hypothetical_noise']for z in cells.values()];T=float(np.mean([z['total_sensitivity2_mean']for z in rr]))
    groups={k:float(np.mean([z['groups_sensitivity2_mean'][k]for z in rr]))for k in CPGROUP}
    out['hypothetical_noise_equal_cell']={'rms_sd_1pct':float(.01*np.sqrt(T)),'rms_sd_2pct':float(.02*np.sqrt(T)),
                                           'group_shares':{k:v/T for k,v in groups.items()}}
    out['cp_endpoint_mismatch_equal_cell']={k:{j:float(np.mean([z['supplied_CP_endpoint_mismatch'][k][j]for z in cells.values()])) for j in next(iter(cells.values()))['supplied_CP_endpoint_mismatch'][k]} for k in ('Ion','Ioff')}
    (HERE/'attribution_aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('AGGREGATE',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
