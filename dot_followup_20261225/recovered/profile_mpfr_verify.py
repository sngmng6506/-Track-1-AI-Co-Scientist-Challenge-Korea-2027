"""Outward enclosure of supplied 2400 nominal profiles. Conditional real-arithmetic statement."""
from mpmath import iv
iv.dps=40
import ctypes
from ctypes import c_void_p,c_long,c_int,c_char_p,c_size_t,c_ulong,POINTER,byref
from mpmath.libmp import from_man_exp,to_int,mpf_shift,round_floor,round_ceiling
class _mpfr(ctypes.Structure):
    _fields_=[('prec',c_long),('sign',c_int),('exp',c_long),('limbs',POINTER(c_ulong))]
mp=ctypes.CDLL('libmpfr.so.6');mp.mpfr_get_version.restype=c_char_p
P=POINTER(_mpfr)
mp.mpfr_init2.argtypes=[P,c_long];mp.mpfr_init2.restype=None
mp.mpfr_clear.argtypes=[P];mp.mpfr_clear.restype=None
mp.mpfr_set_str.argtypes=[P,c_char_p,c_int,c_int];mp.mpfr_set_str.restype=c_int
mp.mpfr_mul_2si.argtypes=[P,P,c_long,c_int];mp.mpfr_mul_2si.restype=c_int
mp.mpfr_get_str.argtypes=[c_void_p,POINTER(c_long),c_int,c_size_t,P,c_int];mp.mpfr_get_str.restype=c_void_p
for f in ('exp','log','sqrt'):
    func=getattr(mp,'mpfr_'+f);func.argtypes=[P,P,c_int];func.restype=c_int
PREC=224;RNDD=3;RNDU=2;RNDN=0;ctx=None
def _regs():
    global ctx
    if ctx is None:
        x=_mpfr();y=_mpfr();mp.mpfr_init2(byref(x),PREC);mp.mpfr_init2(byref(y),PREC);ctx=x,y
    return ctx
def _endpoint(fn,m,rnd):
    x,y=_regs();sign,man,ex,bc=m
    assert bc<=PREC and man>=0 and (man!=0 or ex==0)
    s=('-' if sign else '')+format(man,'b')
    assert mp.mpfr_set_str(byref(x),s.encode(),2,RNDN)==0
    assert mp.mpfr_mul_2si(byref(x),byref(x),ex,RNDN)==0
    getattr(mp,'mpfr_'+fn)(byref(y),byref(x),rnd)
    buff=ctypes.create_string_buffer(PREC+4);e=c_long()
    assert mp.mpfr_get_str(buff,byref(e),2,PREC,byref(y),RNDN)
    txt=buff.value.decode();neg=txt.startswith('-');digits=txt[1:] if neg else txt
    assert set(digits)<= {'0','1'} and len(digits)==PREC
    ma=int(digits,2);return from_man_exp(-ma if neg else ma,e.value-len(digits))
def mono(fn,a):
    A,B=a._mpi_;return iv.make_mpf((_endpoint(fn,A,RNDD),_endpoint(fn,B,RNDU)))
def ilog(a):return mono('log',a)
def iexp(a):return mono('exp',a)
def isqrt(a):return mono('sqrt',a)
def positive_pow(a,b):return iexp(ilog(a)*b)
import os,sys,pathlib,time,csv
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
root=pathlib.Path(__file__).resolve().parent.parent.parent;kit=next((root/'track1_in/extracted').iterdir());sys.path.insert(0,str(kit))
from mbcfet_kit import compact as c
VG=np.r_[c.VG_GRID,c.VG_GRID,np.repeat(c.VDD/2,7),np.repeat(c.VDD,7)][None,:]
VD=np.r_[np.repeat(.05,14),np.repeat(c.VDD,14),c.VD_GRID[1:],c.VD_GRID[1:]][None,:]
def point(a):return iv.mpf(float(a))
q=42;bits=32;S=1<<bits;dec=iv.mpf
PG=[j*dec('.05') for j in range(14)]*2+[dec('.325')]*7+[dec('.65')]*7
PD=[dec('.05')]*14+[dec('.65')]*14+[j*dec('.65')/7 for j in range(1,8)]*2
expo=dec('1.8');c0=dec('.06');c1=dec('.25');p4=expo/4
def maxup(*a):return max(x.b for x in a)
def down_i(x):return to_int(mpf_shift(x._mpi_[0],bits),round_floor)
def up_i(x):return to_int(mpf_shift(x._mpi_[1],bits),round_ceiling)
def downfloat(p):return np.nextafter(float(p.a),-np.inf)
def upfloat(p):return np.nextafter(float(p.b),np.inf)
def run_row(row):
 vl,vs,ss,log_cols,id_cols,t0=row
 L10=ilog(dec(10));d=(dec(vl)-dec(vs))/dec('.6');v=dec(vl)+dec('.05')*d;ph=dec(ss)/(1000*L10);tc=point(t0)
 I=[iexp(dec(t)*L10) for t in log_cols]+[dec(t) for t in id_cols]
 rr=[dec('.999')*PD[j]/(2*I[j]) for j in range(q)];R=iv.mpf([min(t.a for t in rr),min(t.b for t in rr)])
 assert d>0 and ph>0 and R>0 and tc>0 and tc<1
 IR=[i*R for i in I];beta=[2*r for r in IR];alpha=[(1+2*d)*r for r in IR];logI=[ilog(i) for i in I]
 assert all(i>0 for i in I) and all(PD[j]-beta[j]>0 for j in range(q))
 def st(j,t):
    w=PD[j]-beta[j]*t;z=(PG[j]-IR[j]*t-v+d*w)/ph;e=iexp(z);T=ph*ilog(1+e);s=e/(1+e);a=c0+c1*T
    assert w>0 and T>0 and s>0 and a>0
    return w,T,s,a
 def eval_st(j,x):
    w,T,s,a=x;r=w/a;rp=positive_pow(r,expo);b=1/(1+rp)
    ell=logI[j]-ilog(T)-ilog(r)+ilog(1+rp)/expo;ep=IR[j]*((1+2*d)*(s/T)*(1-c1*b*T/a)+2*b/w)
    return ell,ep
 def encl(j,lo,hi,needE=True):
    w1,T1,s1,a1=st(j,lo);w0,T0,s0,a0=st(j,hi)
    b0=1/(1+positive_pow(w1/a0,expo));b1=1/(1+positive_pow(w0/a1,expo));P0=s1/T1;P1=s0/T0
    A0=P0*(1-c1*b1*T1/a1);A1=P1*(1-c1*b0*T0/a0);L=IR[j]*((1+2*d)*A0+2*b0/w1);U=IR[j]*((1+2*d)*A1+2*b1/w0)
    if not needE:return L,U
    BT=maxup(alpha[j]**2*P1*(1-s0)/ph,(alpha[j]*P1)**2);Br1=maxup(beta[j]/w0,c1*alpha[j]*s1/a0);Br2=maxup((beta[j]/w0)**2+c1*alpha[j]**2*s1*(1-s0)/(ph*a0),(c1*alpha[j]*s1/a0)**2)
    E=(BT+b1*Br2+p4*Br1**2).b;El,_=eval_st(j,(w1,T1,s1,a1));Eu,_=eval_st(j,(w0,T0,s0,a0));return L,U,E,El,Eu
 L,_=encl(27,point(0),point(1),False);_,U=encl(14,point(0),point(1),False);m=(L-U).a;assert m>0
 tmp=[eval_st(j,st(j,tc)) for j in range(q)];ell=[a for a,b in tmp];ep=[b for a,b in tmp];k=sum(ell)/q;epm=sum(ep)/q
 f0=sum((e-k)**2 for e in ell)/q;grad=2*sum((e-k)*(s-epm) for e,s in zip(ell,ep))/q
 rho=((isqrt(2*q*f0)+abs(ell[27]-ell[14]))/m).b;lo=(tc-rho).a;hi=(tc+rho).b;assert lo>0 and hi<1
 vv=[encl(j,lo,hi) for j in range(q)];LI=[down_i(t[0]) for t in vv];UI=[up_i(t[1]) for t in vv]
 gap2=sum(max(LI[i]-UI[j],LI[j]-UI[i],0)**2 for i,j in combinations(range(q),2));VL=iv.mpf(gap2)/(q*q*S*S)
 VU=sum(maxup(abs(a-k),abs(b-k))**2 for L,U,E,a,b in vv)/q;WU=sum(E**2 for L,U,E,a,b in vv)/q;B=(2*(VL-isqrt(VU*WU))).a;assert B>0
 maxdist=(abs(grad).b/B).b
 return downfloat(m),upfloat(rho),downfloat(B),upfloat(abs(grad)),upfloat(maxdist),upfloat(f0)
def get_rows(p):
 d=pd.read_csv(kit/f'data/device_train_{p}.csv');obs=d[[k for k in d if k.startswith('logId_')]+[k for k in d if k.startswith('Id_') and not k.endswith('0.000')]].to_numpy();I=np.c_[10**obs[:,:28],obs[:,28:]]
 D=((d.Vtlin-d.Vtsat).to_numpy()/.6)[:,None];vt=d.Vtlin.to_numpy()[:,None]+.05*D;n=d.SS.to_numpy()[:,None]/(1000*c.PHIT*np.log(10));cp={'n':n,'Vt0':vt,'dibl':D,'K':np.ones((len(d),1))};Rlim=.999*np.min(VD/(2*I),axis=1);IR=I*Rlim[:,None];beta=2*IR;logI=np.log(I)
 def obj(t):
    ell=logI-np.log(c.id_int(cp,VG-IR*t[:,None],VD-beta*t[:,None]));m=ell.mean(1);return np.mean((ell-m[:,None])**2,1)
 lo=np.zeros(len(d));hi=np.ones(len(d));phi=(np.sqrt(5)-1)/2;a=hi-phi*(hi-lo);b=lo+phi*(hi-lo);fa=obj(a);fb=obj(b)
 for _ in range(64):
    left=fa<=fb;hi2=np.where(left,b,hi);lo2=np.where(left,lo,a);a2=np.where(left,hi2-phi*(hi2-lo2),b);b2=np.where(left,a,lo2+phi*(hi2-lo2));lo,hi,a,b=lo2,hi2,a2,b2;fa,fb=obj(a),obj(b)
 t0=(lo+hi)/2
 with open(kit/f'data/device_train_{p}.csv',newline='') as f:
    rd=csv.DictReader(f);log_cols=[k for k in rd.fieldnames if k.startswith('logId_')];id_cols=[k for k in rd.fieldnames if k.startswith('Id_') and not k.endswith('0.000')]
    return [(a['Vtlin'],a['Vtsat'],a['SS'],[a[k] for k in log_cols],[a[k] for k in id_cols],t0[j]) for j,a in enumerate(rd)]
if __name__=='__main__':
 start=time.time()
 for p in ('n','p'):
    rows=get_rows(p)
    if os.environ.get('VERIFY_SCOPE','all')=='sample': rows=rows[:2]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('VERIFY_WORKERS','6'))) as pool: arr=np.asarray(list(pool.map(run_row,rows,chunksize=8)))
    print(p,len(arr),'seconds',time.time()-start,'MPFR',mp.mpfr_get_version().decode(),'bits',PREC,'pairGapLower min',arr[:,0].min(),'rhoUpper median/max',np.median(arr[:,1]),arr[:,1].max(),'curvatureLower min/median',arr[:,2].min(),np.median(arr[:,2]),'maxAbsGradU',arr[:,3].max(),'maxDistU',arr[:,4].max(),'f0MaxU',arr[:,5].max(),flush=True)
