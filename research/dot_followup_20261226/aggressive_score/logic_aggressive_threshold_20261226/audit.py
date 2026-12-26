import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,hashlib,importlib.util,itertools,argparse
from pathlib import Path
import numpy as np
B=Path.cwd()/'track1_private';D0=B/'logic_reviewer_mixed_portfolio_20261226'/'receipt';HJ=B/'logic_p99_headroom_ladder_20261226';PILOT=2026122610550;DEV=(2026122610551,2026122610552);HELD=(2026122610553,2026122610554);N=2000;BASE=[0,1,2,3,4];MAND=[2,3,4];HIGH=[0,1,5,6,7,8];LABEL=['priority_2.55','priority_2.30','priority_anchor','conservative_2.20','H4k_fast_2.40','priority_2.65','priority_2.90','H4k_fast_2.65','H4k_fast_2.80'];SCEN={'raw':1.,'F1_hypothetical':1.13*1.08,'F2_hypothetical':1/(.87*.92)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def R(p):return json.loads(p.read_text())
def imp(name,p):
 sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
def emit(k,x):print(k,json.dumps(x,allow_nan=False),flush=True)
def collect(obj,s):
 if isinstance(obj,dict):
  for k,v in obj.items():
   if k in ('tape','tape_sha256') and isinstance(v,str) and len(v)==64:s.add(v)
   else:collect(v,s)
 elif isinstance(obj,list):
  for v in obj:collect(v,s)
def metric(records,ref,ids):
 M=len(ids);L=np.array([[[q['leak']for q in a]for a in v]for v in records]).transpose(1,2,0);D=np.array([[[q['delay']for q in a]for a in v]for v in records]).transpose(1,2,0);Rf=np.array([[q['delay']for q in a]for a in ref]);assert L.shape==D.shape==(2,2,M) and Rf.shape==(2,2);assert (L>0).all() and (D>0).all() and (Rf>0).all();G=100*(1-D/Rf[...,None]);return L,D,G,{int(k):j for j,k in enumerate(ids)}
def profile(L,D,G,mp,p,f=1.):
 j=[mp[k] for k in p];g=G[:,:,j];raw=L[:,:,j]*f<=3.;joint=raw.all(0);w=g.min(0)
 def best(g,ok):
  good=ok.any(1);x=np.where(ok,g,-np.inf);i=np.argmax(x,axis=1);v=x[np.arange(2),i];return dict(coverage=int(good.sum()),worst=float(v.min()) if good.all() else None,mean=float(v.mean()) if good.all() else None,best=[float(a) if np.isfinite(a) else None for a in v],winners=[LABEL[p[k]] if good[z] else None for z,k in enumerate(i)],fixed_all=int(ok.all(0).sum()))
 return {'joint':best(w,joint),'offset':best(g[1],raw[1]),'raw_like_member_pass_counts':raw.sum((0,1)).tolist()}
def gate(pro,base):
 a=pro['joint'];b=base['joint'];c=pro['offset'];d=base['offset'];cov=a['coverage']>=b['coverage'] and c['coverage']>=d['coverage'];complete=all(x['coverage']==2 for x in (a,b,c,d))
 if not complete:return dict(pass_gate=False,coverage_nonregress=bool(cov),complete_coverage=False,worst_gain_pp=None,mean_gain_pp=None,offset_worst_gain_pp=None)
 dw=a['worst']-b['worst'];dm=a['mean']-b['mean'];do=c['worst']-d['worst'];return dict(pass_gate=bool(cov and dw>=-1e-12 and do>=-1e-12 and (dw>=.3-1e-12 or dm>=.5-1e-12)),coverage_nonregress=bool(cov),complete_coverage=True,worst_gain_pp=dw,mean_gain_pp=dm,offset_worst_gain_pp=do)
def table(L,D,G,mp,ids):return {k:profile(L,D,G,mp,ids,f)for k,f in SCEN.items()}
def bank(l,models,inputs,caps,refspec,ids,seeds,oldtapes):
 refs=[[l.mc_arm(m,*refspec,s,6.60) for s in seeds] for m in models];t=[q['tape']for q in refs[0]];assert len(set(t))==2 and not set(t)&oldtapes and t==[q['tape']for q in refs[1]];rec=[]
 for i in ids:
  r=[[l.mc_arm(m,*inputs[i],s,float(caps[i]))for s in seeds]for m in models];assert all([q['tape']for q in a]==t for a in r);rec.append(r);emit('PANEL_DONE',dict(role=LABEL[i]))
 return refs,rec,set(t)
def strict_empirical(rec,caps,ids):
 s=np.array([[[q['counts']['stress'] for q in a]for a in v]for v in rec]).transpose(1,2,0)/N;d=np.array([[[q['delay']for q in a]for a in v]for v in rec]).transpose(1,2,0);cap=np.array([caps[i]for i in ids]);return dict(empirical_strict_all_members=int(((s<=.001090908)&(d<=cap)).all((0,1)).sum()),stress_pass_membership_count=(s<=.001090908).sum((0,1)).tolist(),conditional_strict_fresh_unknown=True)
def main():
 start=time.monotonic();ap=argparse.ArgumentParser();ap.add_argument('--private-out',type=Path);a=ap.parse_args();prior=R(D0/'PRIVATE_RECEIPTS.json');ps=R(D0/'public_summary.json');assert all(sha(Path(p))==v for p,v in zip(prior['source_paths'],prior['source_sha256']));assert ps['labels']==['priority_2.55','priority_2.3','priority_anchor','conservative_2.2','H4k_fast_24_all'] and ps['full_distinct']==5 and ps['base_distinct']==3;Xold=np.asarray(prior['x']);Vold=np.asarray(prior['Vth0']);assert Xold.shape==(5,8) and Vold.shape==(5,) and np.array_equal(Xold[0],Xold[1]) and np.array_equal(Xold[0],Xold[2]);assert not np.array_equal(Xold[0],Xold[3]) and not np.array_equal(Xold[0],Xold[4]) and not np.array_equal(Xold[3],Xold[4]);l=imp('aggressive_ladder',HJ/'audit.py');assert l.N==N;rx=np.asarray(prior['reference']);rv=float(prior['reference_Vth0']);ref={**l.SPEC['reference_device'],**{k:l.SPEC['reference_logic'][k]for k in ('Wn','Wp','Vth0')}};assert np.array_equal(rx,np.array([ref[k]for k in l.KEYS])) and rv==ref['Vth0']
 with np.load(B/'logic_priority_candidate'/'private_frozen_candidate.npz',allow_pickle=False) as q:
  assert np.array_equal(q['x'][0],Xold[0]) and float(q['Vth0'][0])==Vold[2];pc=float(q['speed_cap_ps']);psc=float(q['support_cap'])
 with np.load(B/'logic_raw_portfolio_20261226'/'PRIVATE_FROZEN_PORTFOLIO.npz',allow_pickle=False) as q:
  i=int(list(q['slots']).index('fast_24_all'));assert np.array_equal(q['x'][i],Xold[4]) and float(q['Vth0'][i])==Vold[4];fc=float(q['speed_caps'][i]);fsc=float(q['support_caps'][i])
 assert pc==fc==6.60 and psc==fsc==.75;l.check_inputs();paths=[D0/'PRIVATE_RECEIPTS.json',D0/'public_summary.json',HJ/'audit.py',HJ/'ROOT_LOCK_PRIVATE.json',B/'logic_raw_portfolio_20261226'/'PRIVATE_FROZEN_PORTFOLIO.npz',B/'logic_priority_candidate'/'private_frozen_candidate.npz'];before=[sha(p) for p in paths];oldtapes=set();collect(prior,oldtapes)
 for folder in (HJ,B/'logic_raw_portfolio_20261226',B/'logic_priority_candidate',B/'logic_fixed_shortlist_mc',B/'logic_fixed_speed_first_mc',B/'logic_implicit_boundary_20261226',B/'logic_risk_engine'):
  for f in folder.glob('*.json'):collect(R(f),oldtapes)
 out=dict(scope='Frozen existing priority and H4k fast shapes + 4 new shared-threshold roots only. Model-based raw official-style portfolio, no fit/actual score/adoption.',target_specs=[['priority',2.65],['priority',2.90],['H4k_fast',2.65],['H4k_fast',2.80]],labels=LABEL,mandatory_reserve_roles=[LABEL[k]for k in MAND],new_base_geometries=0,seed_count_dev=2,seed_count_held_if_gate=2,N=N,no_fit=True,old_strict_changed=False,held=None,adoption=False,original_archive_tapes_count=len(oldtapes));emit('LOCKED',out);l.pd.read_csv=l.no_fit;l.StandardScaler.fit=l.no_fit;l.Ridge.fit=l.no_fit;h,hm,_=l.hck.load(B/'latent_kernel'/'checkpoint_private');o,om,_=l.ock.load(B/'task1_vt_offset'/'checkpoint_private');assert hm['train_sha256']==om['train_sha256'] and h.avt_mode==o.avt_mode=='kit_area';fp=[l.fingerprint(m)for m in (h,o)];models=[l.Checked(h),l.Checked(o)];md=dict(zip(l.MODES,models));nss={m:l.lock_ns(v)for m,v in md.items()};l.PILOT=PILOT;vv=[];xx=[];pri=[]
 for i,tar in ((0,(2.65,2.90)),(4,(2.65,2.80))):
  l.TARGETS=tar;r,pr=l.pilot_roots(md,nss,Xold[i],float(Vold[i]))
  for target in tar:
   k=str(target);d=pr[k];pri.append(dict(role='priority' if i==0 else 'H4k_fast',target=target,status=d['status'],bracket_width_uV=d.get('bracket_width_uV'),pilot_upper=d.get('worst_pilot_probability_at_upper')))
   if d['status']=='OK':vv.append(float(r[k]));xx.append(Xold[i].copy())
  emit('ROOT_GROUP',pri)
 out['pilot']=pri
 if len(vv)!=4:out.update(gate='STOP_ROOT_INVALID',dev_calls=0,total_calls=0);emit('RESULT',out);return
 X=np.vstack((Xold,xx));V=np.r_[Vold,vv];assert X.shape==(9,8) and V.shape==(9,) and len(np.unique(np.c_[X,V],axis=0))==9 and len(np.unique(X,axis=0))==3;inputs=[l.unpack(x,v)for x,v in zip(X,V)];caps=np.array([pc,pc,pc,6.85,fc,pc,pc,fc,fc]);scaps=np.array([psc,psc,psc,.35,fsc,psc,psc,fsc,fsc]);assert all(l.support(*z)<=c+1e-12 for z,c in zip(inputs,scaps));refspec=l.unpack(rx,rv);out.update(all9_full_unique=True,exact_three_bases=True,all9_bounds_contact_support=True,root_pilot_wall_seconds=time.monotonic()-start)
 if a.private_out:
  a.private_out.mkdir(parents=True,exist_ok=False);(a.private_out/'PRIVATE_ROOT_LOCK.json').write_text(json.dumps(dict(x=X.tolist(),Vth0=V.tolist(),labels=LABEL,source_paths=list(map(str,paths)),source_sha256=before),allow_nan=False,indent=2))
 rr,rec,tapes=bank(l,models,inputs,caps,refspec,list(range(9)),DEV,oldtapes);L,D,G,mp=metric(rec,rr,list(range(9)));bp=profile(L,D,G,mp,BASE);comb=[]
 for k in itertools.combinations(HIGH,2):
  ids=MAND+list(k);p=profile(L,D,G,mp,ids);g=gate(p,bp);comb.append((ids,p,g))
 eligible=[v for v in comb if v[2]['pass_gate']];out.update(dev_calls=40,dev_current=table(L,D,G,mp,BASE),dev_selected=None,dev_gate_pass_combinations=len(eligible),total_combinations=len(comb),dev_empirical_strict=strict_empirical(rec,caps,list(range(9))),dev_per_candidate=[dict(role=LABEL[i],raw_pass_of4=int((L[:,:,i]<=3).sum()),max_leak_nA=float(L[:,:,i].max()),min_leak_nA=float(L[:,:,i].min()),worst_paired_gain_pct=float(G[:,:,i].min()),max_paired_gain_pct=float(G[:,:,i].max()))for i in range(9)])
 if eligible:chosen,p,g=max(eligible,key=lambda v:(v[1]['joint']['worst'],v[1]['joint']['mean'],tuple(-x for x in v[0][-2:])))
 else:
  feasible=[v for v in comb if v[1]['joint']['coverage']==2 and v[1]['offset']['coverage']==2]
  if feasible:
   ids,p,g=max(feasible,key=lambda v:(v[1]['joint']['worst'],v[1]['joint']['mean'],tuple(-x for x in v[0][-2:])));out['dev_best_no_gate']=dict(roles=[LABEL[k]for k in ids],raw=p,gate=g)
  out.update(gate='STOP_DEV_NO_MATERIAL',total_calls=40);assert before==[sha(p)for p in paths] and fp==[l.fingerprint(m)for m in (h,o)];out['wall_seconds']=time.monotonic()-start
  if a.private_out:
   (a.private_out/'PRIVATE_DEV.json').write_text(json.dumps(dict(ids=list(range(9)),records=rec,reference_records=rr,selected=None),allow_nan=False));(a.private_out/'public_summary.json').write_text(json.dumps(out,allow_nan=False,indent=2))
  emit('RESULT',out);return
 out['dev_selected']=dict(roles=[LABEL[k]for k in chosen],scenarios=table(L,D,G,mp,chosen),gate=g);emit('DEV_FROZEN',dict(roles=out['dev_selected']['roles'],gate=g,dev_best_raw=out['dev_selected']['scenarios']['raw'],dev_current_raw=out['dev_current']['raw']));assert len(chosen)==5 and set(MAND)<=set(chosen)
 if a.private_out:(a.private_out/'PRIVATE_DEV.json').write_text(json.dumps(dict(ids=list(range(9)),records=rec,reference_records=rr,selected=chosen),allow_nan=False))
 union=sorted(set(chosen+BASE));assert len(union)<=7;refh,rech,tapesh=bank(l,models,inputs,caps,refspec,union,HELD,oldtapes|tapes);LH,DH,GH,mh=metric(rech,refh,union);baseh=profile(LH,DH,GH,mh,BASE);selh=profile(LH,DH,GH,mh,chosen);gh=gate(selh,baseh)
 out['held']=dict(current=table(LH,DH,GH,mh,BASE),selected=table(LH,DH,GH,mh,chosen),gate=gh,empirical_strict=strict_empirical(rech,caps,union),helper_calls=4*(len(union)+1),per_candidate=[dict(role=LABEL[k],raw_pass_of4=int((LH[:,:,j]<=3).sum()),max_leak_nA=float(LH[:,:,j].max()),worst_paired_gain_pct=float(GH[:,:,j].min()),max_paired_gain_pct=float(GH[:,:,j].max()))for j,k in enumerate(union)])
 out.update(gate='PASS_CONDITIONAL_MODEL_ONLY' if gh['pass_gate'] else 'STOP_HELD_NO_MATERIAL',total_calls=40+4*(len(union)+1),source_unchanged=before==[sha(p)for p in paths],checkpoint_unchanged=fp==[l.fingerprint(m)for m in (h,o)],wall_seconds=time.monotonic()-start);assert out['total_calls']<=72 and out['source_unchanged'] and out['checkpoint_unchanged']
 if a.private_out:
  (a.private_out/'PRIVATE_HELD.json').write_text(json.dumps(dict(ids=union,records=rech,reference_records=refh),allow_nan=False));(a.private_out/'public_summary.json').write_text(json.dumps(out,allow_nan=False,indent=2))
 emit('RESULT',out)
if __name__=='__main__':main()
