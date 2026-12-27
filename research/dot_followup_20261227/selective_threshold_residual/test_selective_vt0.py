import unittest
import numpy as np
from selective_vt0 import selective_vt0

class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros((3,8))
        self.p=["n","p","n"]
        self.raw=np.array([[1.,2.,-0.,3.,4.,5.,6.],
                           [1.,3.,4.,5.,6.,7.,8.],
                           [1.,5.,6.,7.,8.,9.,10.]])
        self.args=dict(lo=-1.,hi=1.,vt0_bounds=(.5,2.))
        self.head=dict(omega=np.zeros((1,8)),weight=np.zeros((2,2)),
                       bias=np.array([1.,-2.]),cap=np.array([.25,.5]))
    def predictor(self,x,p):return self.raw
    def wrap(self,**kwargs):return selective_vt0(self.predictor,self.x,self.p,**(self.args|kwargs))
    def test_identity(self):
        y=self.wrap();np.testing.assert_array_equal(y.view(np.uint64),self.raw.view(np.uint64));self.assertFalse(np.shares_memory(y,self.raw))
    def test_signed(self):
        y=self.wrap(**self.head);np.testing.assert_allclose(y[:,0],1.+np.array([.25*np.tanh(1),.5*np.tanh(-2),.25*np.tanh(1)]));np.testing.assert_array_equal(y[:,1:].view(np.uint64),self.raw[:,1:].view(np.uint64));np.testing.assert_array_equal(self.raw[:,0],1)
    def test_radius(self):
        self.raw[:,0]=[.6,1.9,1.];y=self.wrap(**(self.head|dict(bias=[1000,-1000],cap=10)),fraction=.5);np.testing.assert_allclose(y[:,0],[.65,1.85,1.25]);y=self.wrap(**self.head,fraction=0);np.testing.assert_array_equal(y,self.raw)
    def test_endpoints(self):
        self.raw[:,0]=[.5,2.,.5];np.testing.assert_array_equal(self.wrap(**self.head),self.raw)
    def test_callable(self):
        head=lambda x,p:np.where(p=="n",1000.,-1000.);y=self.wrap(head=head,cap=.125);np.testing.assert_array_equal(y[:,0],[1.125,.875,1.125])
        with self.assertRaises(ValueError): self.wrap(head=lambda x,p:0,cap=.1)
        with self.assertRaises(ValueError): self.wrap(head=lambda x,p:np.full(3,np.nan),cap=.1)
    def test_col(self):
        y=self.wrap(**self.head,vt0_col=1,vt0_bounds=(.5,10.));np.testing.assert_array_equal(y[:,[0,2,3,4,5,6]],self.raw[:,[0,2,3,4,5,6]])
    def test_polarity(self):
        for p in (["n","q","p"],[b"n",b"p",b"n"],["n"],7):
            with self.assertRaises(ValueError): selective_vt0(self.predictor,self.x,p,**self.args)
        y=selective_vt0(self.predictor,self.x,"n",**self.args,**self.head);np.testing.assert_allclose(y[:,0],1+.25*np.tanh(1))
    def test_shape_domain(self):
        for x in (np.zeros((1,7)),np.zeros((0,8)),np.ones((3,8))*1.001,np.full((3,8),np.nan),np.full((3,8),1j)):
            with self.assertRaises(ValueError): selective_vt0(self.predictor,x,self.p,**self.args)
        for change in (dict(lo=2),dict(hi=np.ones(7)),dict(vt0_bounds=(0,2)),dict(vt0_bounds=(2,1)),dict(fraction=1.01),dict(fraction=[.5]),dict(vt0_bounds=(0,.9))):
            with self.assertRaises(ValueError): self.wrap(**change)
    def test_invalid_head(self):
        for change in (dict(cap=-1),dict(omega=np.zeros((0,8))),dict(weight=np.zeros((2,3))),dict(bias=[0,np.inf])):
            with self.assertRaises(ValueError): self.wrap(**(self.head|change))
        with self.assertRaises(ValueError): self.wrap(omega=np.zeros((1,8)))
        with self.assertRaises(ValueError): self.wrap(cap=.1)
        with self.assertRaises(ValueError): self.wrap(head=lambda x,p:np.ones(3))
        with self.assertRaises(ValueError): self.wrap(**self.head,head=lambda x,p:np.ones(3))
    def test_invalid_predictor(self):
        for raw in (np.zeros((3,3),dtype=int),np.zeros((3,0)),np.zeros((2,1)),np.full((3,2),np.nan),np.full((3,2),1j)):
            with self.assertRaises(ValueError): selective_vt0(lambda x,p:raw,self.x,self.p,**self.args)
        with self.assertRaises(ValueError): self.wrap(vt0_col=True)
        with self.assertRaises(ValueError): self.wrap(vt0_bounds=(.1,.9))
    def test_rounding(self):
        self.raw=self.raw.astype(np.float32);y=self.wrap(**(self.head|dict(bias=[1000,-1000],cap=7e-8)));self.assertEqual(y.dtype,np.float32);self.assertTrue(np.all(np.abs(y[:,0].astype(float)-1)<=7e-8));np.testing.assert_array_equal(y[:,1:],self.raw[:,1:])
    def test_overflow(self):
        self.x[:]=1
        with self.assertRaises(ValueError): self.wrap(**(self.head|dict(omega=np.full((1,8),1e308))))
        with self.assertRaises(ValueError): self.wrap(**(self.head|dict(omega=np.zeros((2,8)),weight=np.full((2,4),1e308))))
    def test_defensive_copies(self):
        def mutate(x,p):
            x[:]=5;p[:]='p';return self.raw
        y=selective_vt0(mutate,self.x,self.p,**self.args,**self.head);np.testing.assert_array_equal(self.x,0);self.assertEqual(self.p,["n","p","n"]);np.testing.assert_array_equal(y,self.wrap(**self.head))
    def test_random(self):
        rng=np.random.default_rng(42);x=rng.uniform(-1,1,(2000,8));raw=rng.uniform(.5,2.,(2000,7)).astype(np.float32);p=np.where(np.arange(len(raw))%2,"n","p");cap=np.array([.09,.1]);fraction=.3
        y=selective_vt0(lambda x,p:raw,x,p,**self.args,head=lambda x,p:x[:,0]*1000,cap=cap,fraction=fraction);v=raw[:,0].astype(float);d=y[:,0].astype(float)-v;lim=np.minimum(cap[(p=="p").astype(int)],fraction*np.minimum(v-.5,2.-v));self.assertTrue(np.all(np.abs(d)<=lim));self.assertTrue(np.all((y[:,0]>=.5)&(y[:,0]<=2.)));self.assertTrue(np.any(d>0) and np.any(d<0));np.testing.assert_array_equal(y[:,1:].view(np.uint32),raw[:,1:].view(np.uint32))
if __name__=="__main__":unittest.main(verbosity=2)
