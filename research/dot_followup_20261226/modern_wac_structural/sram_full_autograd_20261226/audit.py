"""Exact frozen helper forward with implicit continuous-root PyTorch backward.
Only replay existing one anchor/tape and legal paired derivatives. No fit/design.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys,json,hashlib,copy,time
import numpy as np,pandas as pd,torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float64)
B=Path.cwd()/'track1_private'
sys.path[:0]=[str(B/k) for k in ('task1_vt_offset','sram_nonlinear_mc','delivery','latent_kernel')]
import offset_checkpoint_export as oc
import nonlinear_mc as old
from mbcfet_kit import compact as kit
from mbcfet_kit.variation import local_var
def forbid(*a,**k):raise AssertionError('No training/data CSV access or fit')
pd.read_csv=forbid;oc.offset.fit_model=forbid;old.fit_model=forbid
KEYS=('Vt0','dibl','n','K','Rs','Cint','Cside');G=tuple(kit.DEV_KEYS);POL=('n','n','p','n','p');WI=(9,8,7,8,7)
BND=np.array([kit.BOUNDS[k] for k in G+('W',)*3]);SPAN=BND[:,1]-BND[:,0]
LOG=[0,1,2,3,4,7];SHIFT={'Lg':'dLg','Tsh':'dTsh','Tis':'dTis','W':'dW'};SCALES=np.array([1e3,1e3,1e6]);H=(.0016,.0008)
def T(v):return torch.as_tensor(v,dtype=torch.float64)
def N(v):return v.detach().cpu().numpy()
def geos(x,w):return dict(zip(G+('W',),tuple(x[:,:7].T)+(x[:,w],)))
def stackx(x,w,var):
    vals=[x[:,j]+T(var.get(SHIFT.get(k,''),0.)) for j,k in enumerate(G)];vals.append(x[:,w]+T(var.get('dW',0.)));return torch.stack(vals,-1)
def make_cp(model,x,w,p,var):
    ref=model(geos(N(x),w),p,var);raw=stackx(x,w,var);per=2*kit.NSH*(raw[:,7]+raw[:,1]);area=per*raw[:,0]*1e-6
    assert (raw[:,LOG]>0).all()
    sx,poly,sp,sy,rd,shares=model.m[p];sv,r,xref,ell,sol=model.offset_m[p]
    feat=torch.stack([raw[:,j].log() if j in LOG else raw[:,j] for j in range(8)],-1);xh=(feat-T(sx.mean_))/T(sx.scale_)
    zp=(xh[:,None,:]**T(poly.powers_)[None,:,:]).prod(-1);xp=(zp-T(sp.mean_))/T(sp.scale_);rr=(xp@T(rd.coef_).T+T(rd.intercept_))*T(sy.scale_)+T(sy.mean_)
    off=xp@T(r.coef_).reshape(-1)+T(r.intercept_).reshape(());dist=((xh[:,None,:]-T(xref)[None,:,:])**2).sum(-1)
    off=sv.mean_[0]+sv.scale_[0]*(off+(torch.exp(-dist/(2*ell**2))@T(sol)).ravel());vt=raw[:,6]+off
    assert ((vt>1e-9)&(vt<2)).all()
    cp=dict(Vt0=vt.log().exp()+T(var.get('dVt',0.))+T(var.get('zvt',0.))*model.avt[p]/area.sqrt(),dibl=rr[:,1].exp(),n=rr[:,2].exp()+1,K=(rr[:,3]+per.log()).exp(),Rs=rr[:,4].exp(),Cint=(rr[:,5]+(per*raw[:,0]).log()).exp(),Cside=rr[:,6].exp())
    for tot,parts,sh in [('Rs',('Rc','Rv','Rx'),shares[0]),('Cside',('Cgc','Cfr','Cis'),shares[1])]:
        a=cp[tot];cp.update({k:a*float(s) for k,s in zip(parts,sh)});cp[tot]=cp[parts[0]]+cp[parts[1]]+cp[parts[2]]
    cp['Cj']=.15e-18*(raw[:,7]+10.);cp['SS']=cp['n']*1000*kit.PHIT*np.log(10)
    err=max(float(np.max(abs(N(cp[k])-np.asarray(ref[k]))/np.maximum(abs(ref[k]),1e-30))) for k in KEYS)
    cp={k:T(ref[k])+(v-v.detach()) for k,v in cp.items()}
    return cp,ref,err
def idint(cp,g,d):
    nphi=cp['n']*kit.PHIT;vgt=nphi*torch.logaddexp(torch.zeros_like(g),(g-cp['Vt0']+cp['dibl']*d)/nphi)
    rr=torch.clamp(d,min=0.)/(.06+.25*vgt);return cp['K']*vgt*rr/(1+rr**1.8)**(1/1.8)
class Roots:
    def __init__(self):self.min_current=np.inf;self.min_outer=np.inf;self.max_closure=0.
    def current(self,cp,g,d):
        g=T(g);d=T(d);i0=kit.ids({k:N(v) for k,v in cp.items()},N(g),N(d));i=T(i0).requires_grad_()
        f=i-idint(cp,g-i*cp['Rs'],d-2*i*cp['Rs']);den=torch.autograd.grad(f.sum(),i,retain_graph=True)[0].detach()
        assert bool(torch.isfinite(den).all() and (den>0).all());self.min_current=min(self.min_current,float(den.min()));self.max_closure=max(self.max_closure,float(f.detach().abs().max()))
        return i.detach()-(f-f.detach())/den
    def circuit(self,cp,ref):
        roots=kit.sram_metrics(*ref);pg,pd,pu,pd2,pu2=cp
        def implicit(key,f):
            v=T(roots[key]).requires_grad_();r=f(v);den=torch.autograd.grad(r.sum(),v,retain_graph=True)[0].detach()
            assert bool(torch.isfinite(den).all() and (den>0).all());self.min_outer=min(self.min_outer,float(1e6*den.min()));return v.detach()-(r-r.detach())/den
        vm=implicit('vm',lambda v:self.current(pd2,v,v)-self.current(pu2,kit.VDD-v,kit.VDD-v));v0=implicit('v0',lambda v:self.current(pd,kit.VDD,v)-self.current(pg,kit.VDD-v,kit.VDD-v));vw=implicit('vw',lambda v:self.current(pg,kit.VDD,v)-self.current(pu,kit.VDD,kit.VDD-v))
        return torch.stack((1e3*(vm-v0),1e3*(vm-vw),1e6*self.current(pd,kit.VDD,v0)),-1),roots
def evaluate_np(model,x,tape):
    ref=[model(geos(x,w),p,u) for w,p,u in zip(WI,POL,tape)];y=kit.sram_metrics(*ref);return np.stack([y[k] for k in ('rm','wm','iread')],-1)*SCALES,ref,y
def stat(g,f,axes):
    e=abs(g-f);return {'passes':int((e<=np.maximum(1.,.02*abs(f))).sum()),'count':int(e.size),'max_abs':e.max(axis=axes).tolist(),'mean_abs':e.mean(axis=axes).tolist(),'norm_relative':(np.sqrt(np.sum(e**2,axis=axes))/np.maximum(1e-30,np.sqrt(np.sum(f**2,axis=axes)))).tolist()}
def full_metric(y_native):
    return np.array([1e3*old.mean_minus_6sigma(y_native['rm']),1e3*old.mean_minus_6sigma(y_native['wm']),1e6*np.median(y_native['iread'])])
def full_suite():
    t=time.monotonic();model,_,_=oc.load(B/'task1_vt_offset'/'checkpoint_private');data=json.loads((B/'sram_trust_pareto_20261226'/'PRIVATE_DISCOVERY.json').read_text());row=data['rows']['anchors'][0];x=np.asarray(row['x'],dtype=np.float64);assert x.shape==(10,)
    _,A,_=old.locked_inputs();m=copy.copy(model);m.avt=A['full_geometry_residual'].copy();rng=np.random.default_rng(2026122609112);hsh=hashlib.sha256();ns=2000;tape=[local_var(rng,(ns,)) for _ in range(5)]
    for u in tape:
        for k in ('dLg','dTsh','dW','dTis','zvt'):hsh.update(np.ascontiguousarray(u[k],dtype='<f8').tobytes())
    assert row['records'][0]['valid'] and hsh.hexdigest()==row['records'][0]['tape']
    yy,_,yn=evaluate_np(m,np.broadcast_to(x,(ns,10)),tape);mval=full_metric(yn);archived=np.asarray(row['records'][0]['metric'],dtype=float);rec_err=float(np.max(np.abs(mval-archived)));sig=yy[:,:2].std(axis=0);assert np.all(sig>0) and np.isfinite(yy).all() and rec_err<=1e-9
    so=np.argsort(yy[:,2],kind='stable');pair=tuple(sorted(so[ns//2-1:ns//2+1]));med_tie=bool(np.any(np.diff(yy[so[ns//2-2:ns//2+2],2])<=0))
    out={'scope':'Exact one archived H5h anchor, original supplied full tape, offset_RBF, sampled risk only; no new candidate, training or optimizer.','torch_version':torch.__version__,'threads':torch.get_num_threads(),'draws':ns,'roles':5,'chunk_size':64,'archived_tape_hash_verified':True,'mode':'full_geometry_residual','archived_metrics_max_abs_err':rec_err,'archived_metrics_bitwise':bool(np.array_equal(mval,archived)),'moment_ddof':0,'median_near_central_tie':med_tie}
    print('BASELINE',json.dumps(out,allow_nan=False),flush=True)
    if med_tie:out['gate']='STOP_MEDIAN_TIE';print('RESULT',json.dumps(out,allow_nan=False),flush=True);return
    w=np.zeros_like(yy);w[:,:2]=(1-6*(yy[:,:2]-yy[:,:2].mean(axis=0))/sig)/ns;w[np.array(pair),2]=.5
    Gsum=np.zeros((3,10));cp_err=0.;forward_err=0.;bitwise=True;min_current=np.inf;min_outer=np.inf;max_resid=0.
    for lo in range(0,ns,64):
        hi=min(lo+64,ns);xg=T(x).requires_grad_();zg=xg[None,:].expand(hi-lo,-1);cs=[];rs=[]
        for wi,p,vt in zip(WI,POL,tape):
            part={k:v[lo:hi] for k,v in vt.items()};c,r,e=make_cp(m,zg,wi,p,part);cs.append(c);rs.append(r);cp_err=max(cp_err,e)
        rt=Roots();y,rtval=rt.circuit(cs,rs);yi=N(y);forward_err=max(forward_err,float(np.max(np.abs(yi-yy[lo:hi]))));bitwise &= np.array_equal(yi,yy[lo:hi]);min_current=min(min_current,rt.min_current);min_outer=min(min_outer,rt.min_outer);max_resid=max(max_resid,rt.max_closure)
        for j in range(3):
            obj=torch.sum(y[:,j]*T(w[lo:hi,j]));d=torch.autograd.grad(obj,xg,retain_graph=(j<2))[0];Gsum[j]+=N(d)*SPAN
        if lo%512==0:print('AD_PROGRESS',hi,'/2000',round(time.monotonic()-t,3),flush=True)
    out['gradient']={'cp_relative_max':cp_err,'chunk_vs_full_forward_max_abs':forward_err,'chunk_vs_full_forward_bitwise':bool(bitwise),'min_current_denominator':min_current,'min_outer_denominator_uA_per_V':min_outer,'max_current_root_residual_A':max_resid,'chunk_count':32,'ad_seconds':time.monotonic()-t};ok=bool(cp_err<=1e-12 and forward_err<=1e-8 and np.isfinite(Gsum).all());print('AD',json.dumps(out,allow_nan=False),flush=True)
    if not ok:out['gate']='STOP_FORWARD_OR_GRADIENT_INVALID';print('RESULT',json.dumps(out,allow_nan=False),flush=True);return
    out['fd']={};cache={x.tobytes():(mval,pair)}
    def value(z):
        key=np.asarray(z,dtype=np.float64).tobytes()
        if key not in cache:
            p,_,r=evaluate_np(m,np.broadcast_to(z,(ns,10)),tape);rpair=tuple(sorted(np.argsort(p[:,2],kind='stable')[ns//2-1:ns//2+1]));cache[key]=(full_metric(r),rpair)
        return cache[key]
    def legal(z):return bool(np.all(z>=BND[:,0]) and np.all(z<=BND[:,1]) and kit.process_ok(dict(zip(G,z[:7]))))
    for h in H:
        cols=[];nc=0;no=0;unique=set();dchanges=[]
        for j,delta in enumerate(h*SPAN):
            u=np.eye(10)[j]*delta
            if legal(x+u) and legal(x-u):
                a,b=x+u,x-u;A,ia=value(a);Bv,ib=value(b);der=(A-Bv)/(2*h);nc+=1
            else:
                sg=1 if legal(x+u) and legal(x+2*u) else -1;a,b=x+sg*u,x+2*sg*u;assert legal(a) and legal(b);A,ia=value(a);Bv,ib=value(b);der=sg*(-3*mval+4*A-Bv)/(2*h);no+=1
            unique.update((a.tobytes(),b.tobytes()));dchanges.append(ia!=pair or ib!=pair);cols.append(der);print('FD_PROGRESS',h,j+1,round(time.monotonic()-t,3),flush=True)
        f=np.stack(cols,axis=-1);s=stat(Gsum,f,(1,));good=np.abs(Gsum-f)<=np.maximum(1.,.02*np.abs(f));s.update(per_metric_passes=good.sum(axis=1).tolist(),central_one_sided=[nc,no],median_rank_changed_dirs=int(np.sum(dchanges)),median_rank_changed_probes=sum(cache[k][1]!=pair for k in unique),legal_probe_count=len(unique));out['fd'][str(h)]=s;ok &= s['passes']==30;print('FD_STEP',json.dumps({str(h):s},allow_nan=False),flush=True)
    out.update(gate='PASS_FULL_EXISTING_TAPE_DERIVATIVE' if ok else 'STOP_FIDELITY',unique_fd_probes=len(cache)-1,wall_seconds=time.monotonic()-t,adoption=False);print('RESULT',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':full_suite()
