import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,numpy as np,torch
from pathlib import Path
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float64)
B=Path.cwd();kitpath=next((B/'track1_in'/'extracted').iterdir());sys.path.insert(0,str(kitpath))
from mbcfet_kit import compact as kit
VG=np.r_[kit.VG_GRID,kit.VG_GRID,np.repeat(kit.VDD/2.,8),np.repeat(kit.VDD,8)];VD=np.r_[np.repeat(.05,14),np.repeat(kit.VDD,14),kit.VD_GRID,kit.VD_GRID];POS=np.r_[np.arange(29,36),np.arange(37,44),np.arange(44,58)];ZERO=[28,36]
def tn(x):return torch.as_tensor(x,dtype=torch.float64)
def decode_torch(z):
 a=z.exp();return a[:,0,None],a[:,1,None],1.+a[:,2,None],a[:,3,None],a[:,4,None],a[:,5,None],a[:,6,None]
def id_int_torch(cp,vg,vd):
 vt,di,n,k,rs,ci,cs=cp;nphi=n*kit.PHIT;vgt=nphi*torch.logaddexp(torch.zeros_like(vg),(vg-vt+di*vd)/nphi);r=torch.clamp(vd,min=0.)/(.06+.25*vgt);return k*vgt*r/(1+r**1.8)**(1/1.8)
class KitIDS(torch.autograd.Function):
 @staticmethod
 def forward(ctx,z,vg,vd):
  assert z.ndim==2 and z.shape[1]==7 and z.dtype==torch.float64 and z.device.type=='cpu';assert vg.ndim==vd.ndim==1 and vg.shape==vd.shape and not vg.requires_grad and not vd.requires_grad;a=np.exp(z.detach().numpy());assert np.isfinite(a).all() and (a>0).all();cp=dict(Vt0=a[:,0,None],dibl=a[:,1,None],n=1+a[:,2,None],K=a[:,3,None],Rs=a[:,4,None]);i=kit.ids(cp,vg.numpy(),vd.numpy(),iters=24);assert np.isfinite(i).all() and (i>=0).all();root=tn(i);ctx.save_for_backward(z,vg,vd,root);return root
 @staticmethod
 def backward(ctx,go):
  z,vg,vd,root=ctx.saved_tensors
  with torch.enable_grad():
   zz=z.detach().requires_grad_();ii=root.detach().requires_grad_();cp=decode_torch(zz);rs=cp[4];f=ii-id_int_torch(cp,vg-ii*rs,vd-2*ii*rs);den=torch.autograd.grad(f,ii,torch.ones_like(f),retain_graph=True)[0].detach();assert torch.isfinite(den).all() and (den>0).all();out=torch.autograd.grad(f,zz,grad_outputs=-go/den)[0]
  assert torch.isfinite(out).all();return out,None,None
def compact_forward(z):
 assert z.dtype==torch.float64 and z.ndim==2 and z.shape[-1]==7;I=KitIDS.apply(z,tn(VG),tn(VD));vt,di,n,k,rs,ci,cs=decode_torch(z);cgg=ci*(.15+.85*torch.sigmoid((tn(kit.VG_GRID)-vt)/(n*kit.PHIT)))+2*cs;return torch.cat((torch.log10(I[:,:28]),I[:,28:],cgg),dim=1)
def exact_root_check(z):
 a=tn(z);vt,di,n,k,rs,ci,cs=decode_torch(a);ii=KitIDS.apply(a,tn(VG),tn(VD)).detach().requires_grad_();f=ii-id_int_torch((vt,di,n,k,rs,ci,cs),tn(VG)-ii*rs,tn(VD)-2*ii*rs);den=torch.autograd.grad(f.sum(),ii)[0];return float(den.min()),float(torch.abs(f.detach()).max())
def main():
 t=time.monotonic();import pandas as pd
 sys.path[:0]=[str(B/'public_recovered'/'pilot'),str(B/'public_recovered'/'recovered')]
 from root_pilot import shares,forward,decode
 from cubic_pilot import recover
 records=[]
 for p in 'np':
  d=pd.read_csv(kitpath/'data'/f'device_train_{p}.csv').iloc[:32].copy();cols=[k for k in d if k.startswith(('logId_','Id_','Cgg_'))];assert len(d)==32 and d.design_id.is_unique and len(cols)==58;z,_=recover(d,cols);w=d.W.to_numpy();sh=shares(d);z0=tn(z).requires_grad_();y=compact_forward(z0);n24=forward(z,w,sh);yn=y.detach().numpy();err_log=float(np.max(np.abs(yn[:,:28]-n24[:,:28])));err_pos=float(np.max(np.abs(yn[:,POS]-n24[:,POS])/n24[:,POS]));assert np.array_equal(yn[:,ZERO],n24[:,ZERO]) and (yn[:,ZERO]==0).all();assert err_log<=1e-10 and err_pos<=1e-10
  def npf(z):
   p=decode(z,w,sh);q={k:np.asarray(v)[:,None] for k,v in p.items()};i=kit.ids(q,VG,VD,iters=48);return np.c_[np.log10(i[:,:28]),i[:,28:],kit.cgg(q,kit.VG_GRID)]
  ng=np.stack([torch.autograd.grad(y[:,j].sum(),z0,retain_graph=(j<57))[0].detach().numpy()for j in range(58)],axis=1);r48=npf(z);scale=np.ones_like(r48);scale[:,POS]=r48[:,POS];ng=ng/scale[:,:,None];assert np.isfinite(ng).all() and (ng[:,ZERO]==0).all();den,res=exact_root_check(z);rec=dict(polarity=p,train_rows=32,cols=58,parameters=7,native24_parity_log_abs=err_log,native24_parity_pos_relative=err_pos,zero_exact=True,min_root_denominator=den,max_root_residual_A=res,FD={})
  for h in (.0001,.00005):
   J=[]
   for k in range(7):
    e=np.eye(7)[k]*h;J.append((npf(z+e)-npf(z-e))/(2*h))
   F=np.stack(J,axis=-1)/scale[:,:,None];assert np.isfinite(F).all() and (F[:,ZERO]==0).all();e=np.abs(ng-F);good=e<=np.maximum(1e-6,.001*np.abs(F));g0=slice(0,28);g1=np.r_[29:36,37:44];g2=slice(44,58);group=lambda j:dict(n=int(e[:,j,:].size),pass_count=int(good[:,j,:].sum()),max_abs=float(e[:,j,:].max()),relative_norm=float(np.linalg.norm(e[:,j,:])/max(1e-30,np.linalg.norm(F[:,j,:]))));rec['FD'][str(h)]=dict(count=int(e.size),pass_count=int(good.sum()),max_abs=float(e.max()),relative_norm=float(np.linalg.norm(e)/np.linalg.norm(F)),logIV=group(g0),linearIV=group(g1),CV=group(g2))
  records.append(rec);print('POLARITY',json.dumps(rec,allow_nan=False),flush=True)
 gates={str(h):sum(r['FD'][str(h)]['pass_count']for r in records)>=.995*sum(r['FD'][str(h)]['count']for r in records) for h in (.0001,.00005)}
 out=dict(scope='Supplied TRAIN-only recovered compact coordinates; exact kit-24 forward, continuous implicit torch backward; no fit or generated labels.',torch=torch.__version__,threads=torch.get_num_threads(),records=records,gates=gates,gate=all(gates.values()),wall_seconds=time.monotonic()-t);print('RESULT',json.dumps(out,allow_nan=False),flush=True)
if __name__=='__main__':main()
