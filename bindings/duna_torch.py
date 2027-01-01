"""PyTorch CPU tensor bridge for Duna. FP32, synchronous, gradients supported."""
import os
import ctypes as c
from functools import lru_cache
from pathlib import Path
import threading, weakref
import torch
ROOT=Path(__file__).resolve().parents[1]
lib=c.CDLL(str(ROOT/'out'/('duna_torch.dll' if os.name=='nt' else 'libduna_torch.so')))
lib.duna_create.argtypes=[c.c_uint]*4+[c.c_float,c.c_char_p]
lib.duna_create.restype=c.c_void_p
lib.duna_compute.argtypes=[c.c_void_p]*4
lib.duna_compute.restype=c.c_int
lib.duna_error.restype=c.c_char_p
lib.duna_destroy.argtypes=[c.c_void_p]
lib.duna_destroy.restype=None
class _Op:
    def __init__(self,kind,m,n,k,alpha):
        if not all(0<d<=0x3ffffffc for d in [m,n,k]): raise ValueError('Invalid dimensions')
        self.handle=lib.duna_create(kind,m,n,k,alpha,str(ROOT/'reports/full.profile').encode())
        if not self.handle: raise RuntimeError(lib.duna_error().decode())
        self.lock=threading.Lock()
        weakref.finalize(self,lib.duna_destroy,self.handle)
    def run(self,x,y,z):
        a,b=x.contiguous(),y.contiguous()
        with self.lock:
            if lib.duna_compute(self.handle,a.data_ptr(),b.data_ptr(),z.data_ptr()):
                raise RuntimeError(lib.duna_error().decode())
        return z
_cached=lru_cache(maxsize=4)(_Op)
def clear_cache(): _cached.cache_clear()
def check(x,y):
    for t in (x,y):
        if t.device.type!='cpu' or t.dtype!=torch.float32 or t.layout!=torch.strided:
            raise TypeError('Duna expects strided FP32 CPU tensors')
@torch.library.custom_op("duna::mm",mutates_args=(),device_types="cpu")
def mm(x:torch.Tensor,y:torch.Tensor)->torch.Tensor:
    check(x,y)
    if x.ndim!=2 or y.ndim!=2 or x.size(1)!=y.size(0): raise ValueError('Expected [M,K] and [K,N]')
    m,k=x.shape
    n=y.size(1)
    return _cached(1,m,n,k,1.).run(x,y,x.new_empty((m,n)))
@mm.register_fake
def _(x,y): return x.new_empty((x.size(0),y.size(1)))
def save_matrices(ctx,inputs,output): ctx.save_for_backward(*inputs)
def grad_mm(ctx,grad):
    x,y=ctx.saved_tensors
    return mm(grad,y.T), mm(x.T,grad)
mm.register_autograd(grad_mm,setup_context=save_matrices)
@torch.library.custom_op("duna::axpy",mutates_args=(),device_types="cpu")
def axpy(x:torch.Tensor,y:torch.Tensor,alpha:float)->torch.Tensor:
    check(x,y)
    if x.shape!=y.shape: raise ValueError('Expected identical shapes')
    return _cached(0,1,x.numel(),1,alpha).run(x,y,x.new_empty(x.shape))
@axpy.register_fake
def _(x,y,alpha): return x.new_empty(x.shape)
def save_alpha(ctx,inputs,output): ctx.alpha=inputs[2]
def grad_axpy(ctx,grad): return grad*ctx.alpha,grad,None
axpy.register_autograd(grad_axpy,setup_context=save_alpha)
def linear(x,weight,bias=None):
    shape=x.shape[:-1]
    y=mm(x.reshape(-1,x.shape[-1]),weight.T)
    if bias is not None: y=axpy(y,bias.expand_as(y),1.)
    return y.reshape(*shape,y.size(-1))
class Linear(torch.nn.Linear):
    def forward(self,x): return linear(x,self.weight,self.bias)
