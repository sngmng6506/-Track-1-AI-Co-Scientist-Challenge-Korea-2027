"""H4b original held pair supplied/curve SS and tradeoff diagnostics. No fits."""
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'logic_observed_pareto'))
from h4a_pareto import prev,old,metrics as h4a_metrics,obs_stats
from mbcfet_kit.compact import VDD,PHIT
NAMES=('SS_supplied_mV_dec','SS_curve_lowVd_mV_dec','SS_curve_highVd_mV_dec','DIBL_V_per_V','K_noisy_A_per_V','Rs_noisy_ohm','low_I_log','high_I_proxy_log','Ioff_log','Cgg_high_log','Cgg_zero_log','load_proxy_log')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def st(y):
    a=np.asarray(y,float);assert np.isfinite(a).all() and a.size>0
    return {'mean':float(a.mean()),'median':float(np.median(a)),'p95_abs':float(np.quantile(abs(a),.95))}
def stats(z,aa,bb):
    d=z[bb]-z[aa]
    out={'pairs':len(aa),'metrics':{k:{'delta':st(d[:,i]),'sign':[int((d[:,i]>0).sum()),int((d[:,i]==0).sum()),int((d[:,i]<0).sum())]}for i,k in enumerate(NAMES)}}
    for i,k in enumerate(NAMES[:6]):
        # positive scales except DIBL may round near zero; relative only where nonzero.
        v=z[aa,i];out['metrics'][k]['relative_delta_pct']=st(100*d[:,i]/v)if (v>0).all()else None
    im=d[:,:3]<0;imall=im.all(1);low=d[:,6]>=0;high=d[:,7]>=0;leak=d[:,8]<=0;load=d[:,11]<=0
    out['counts']={'SS_all_three_decrease':int(imall.sum()),'SS_supplied_decrease':int(im[:,0].sum()),'direct_low_decrease':int(im[:,1].sum()),'direct_high_decrease':int(im[:,2].sum()),
                   'supplied_low_curve_sign_agree':int((np.sign(d[:,0])==np.sign(d[:,1])).sum()),'supplied_high_curve_sign_agree':int((np.sign(d[:,0])==np.sign(d[:,2])).sum()),
                   'SS_and_DIBL_decrease':int((imall&(d[:,3]<0)).sum()),'SS_and_low_current_nonloss':int((imall&low).sum()),'SS_and_high_current_nonloss':int((imall&high).sum()),
                   'SS_and_leak_nonincrease':int((imall&leak).sum()),'SS_and_load_nonincrease':int((imall&load).sum()),'SS_all_tradeoff':int((imall&low&leak&load).sum())}
    return out
def main():
    subprocess.run(['sha256sum','-c',str(HERE/'INPUT_LOCK.sha256')],cwd=HERE.parents[1],check=True)
    ref=prev.archive();frozen,sig=prev.prepare(ref);a=json.loads((HERE.parent/'logic_observed_pareto/aggregate.json').read_text());assert sig==a['pair_sha256']
    cells=[];checks={};n=0
    for p,(geo,pairs,held,_) in frozen.items():
        # Read only fields needed for observed diagnostics; no fitting.
        columns=['design_id']+old.GEO+['SS','Vtlin','Vtsat','dibl','n','K','Rc','Rv','Rx']
        # h4a_metrics takes column positions by name; use precisely its nominated bias points.
        curves=[old.OFF,old.I1,old.I2,old.I3,'Cgg_vd0_vg0.65','Cgg_vd0_vg0.00']+[f'logId_vd{vd}_vg{vg}'for vd in ('0.05','0.65')for vg in ('0.00','0.05','0.10')]
        curves=list(dict.fromkeys(curves));columns=list(dict.fromkeys(columns+curves))
        d=pd.read_csv(old.KIT/'data'/f'device_train_{p}.csv',usecols=columns).sort_values('design_id').reset_index(drop=True);assert geo.equals(d[geo.columns]);te=d.iloc[held].copy();ss=te.SS.to_numpy(float)
        dif=(te.Vtlin.to_numpy()-te.Vtsat.to_numpy())/(VDD-.05)
        def ss_curve(vd):
            z=te[[f'logId_vd{vd}_vg{vg}'for vg in ('0.00','0.05','0.10')]].to_numpy(float)
            sl=(z[:,2]-z[:,0])/.1
            assert np.isfinite(z).all() and (np.diff(z,axis=1)>0).all() and (sl>0).all()
            return 1000/sl
        sl=ss_curve('0.05');sh=ss_curve('0.65')
        check={'held_unique':len(te),'SS_supplied_minus_curve_low_mVdec':st(ss-sl),'SS_supplied_minus_curve_high_mVdec':st(ss-sh),
               'DIBL_from_Vt_minus_noisy_dibl_VV':st(dif-te.dibl.to_numpy()),'SS_minus_noisy_n_identity_mVdec':st(ss-te.n.to_numpy()*PHIT*1000*np.log(10))}
        checks[p]=check
        hv=h4a_metrics(te[curves].to_numpy(),curves,te.W.to_numpy())
        val=np.column_stack([ss,sl,sh,dif,te.K.to_numpy(),te[['Rc','Rv','Rx']].sum(axis=1).to_numpy(),hv])
        assert np.isfinite(val).all() and (val[:,:3]>0).all() and (val[:,4:6]>0).all()
        for x,y,i in pairs:
            if not i['qualified']:continue
            aa=np.searchsorted(held,x);bb=np.searchsorted(held,y);assert np.array_equal(held[aa],x) and np.array_equal(held[bb],y)
            rec={'polarity':p,'axis':i['knob'],'view':i['view'],'pairs':len(x),'directions':{}}
            oldc=next(z for z in a['cells']if z['polarity']==p and z['axis']==i['knob'] and z['view']==i['view'])
            for di,(u,v) in [('official',(aa,bb)),('opposite',(bb,aa))]:
                delta=hv[v]-hv[u];assert obs_stats(delta)==oldc['directions'][di]['observed']
                rec['directions'][di]=stats(val,u,v)
            n+=len(x);cells.append(rec)
    assert len(cells)==13 and n==206
    axes=[]
    for s in old.steps:
        rs=[z for z in cells if z['axis']==s['knob'] and z['view']=='all_legal']
        for di in ('official','opposite'):
            p={z['polarity']:{'pairs':z['pairs'],'counts':z['directions'][di]['counts']}for z in rs}
            q=set(p)=={'n','p'} and all(v['counts']['SS_all_three_decrease']>=.8*v['pairs']for v in p.values())
            q2=q and all(v['counts']['SS_all_tradeoff']>=.5*v['pairs']for v in p.values())
            axes.append({'axis':s['knob'],'orientation':di,'cells':p,'SS_axis_gate':q,'majority_joint_tradeoff':q2})
    out={'scope':'Same fixed observed geometry-confounded device secants, supplied synthetic labels and derived curve slopes/CP diagnostics; no physical effect, actual iso-leak FO3 or score','source_sha256':sha(__file__),'lock_sha256':sha(HERE/'LOCK.md'),'pair_sha256':sig,'H4a_observed_sign_and_mean_replay_exact':True,'memberships':206,'qualified_cells':13,'measurement_checks':checks,'cells':cells,'axes':axes,'SS_axis_gate_pass_count':sum(r['SS_axis_gate']for r in axes),'majority_tradeoff_axis_pass_count':sum(r['majority_joint_tradeoff']for r in axes),'sign_order':['positive','zero','negative']}
    (HERE/'aggregate.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'checks':checks,'axes':axes},indent=2))
if __name__=='__main__':main()
