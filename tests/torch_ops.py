import sys,statistics,time,csv
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bindings'))
import duna_torch as duna
torch.set_num_threads(6)
torch.manual_seed(791)
x=torch.randn(3,9,21,requires_grad=True)
m=duna.Linear(21,17)
a=m(x)
ref=torch.nn.functional.linear(x,m.weight,m.bias)
torch.testing.assert_close(a,ref,atol=2e-5,rtol=2e-5)
g=torch.randn_like(ref)
inputs=(x,m.weight,m.bias)
for a,b in zip(torch.autograd.grad(a,inputs,g),torch.autograd.grad(ref,inputs,g)):
    torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
print('PASS Linear forward + backward',flush=True)
with open('reports/torch.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['op','n','samples','median_wall_ms','check'])
    for n in (512,1024,2048):
        x,y=torch.randn(n,n),torch.randn(n,n)
        for op,fn,ref in [('mm',lambda:duna.mm(x,y),x@y),('axpy',lambda:duna.axpy(x,y,1.125),x*1.125+y)]:
            r=fn()
            torch.testing.assert_close(r,ref,atol=6e-4,rtol=3e-5)
            times=[]
            for i in range(13):
                start=time.perf_counter()
                out=fn()
                if i>1: times.append((time.perf_counter()-start)*1000)
            torch.testing.assert_close(out,ref,atol=6e-4,rtol=3e-5)
            print('PASS',op,n,statistics.median(times),'ms',flush=True)
            w.writerow([op,n,len(times),statistics.median(times),'PASS'])
duna.clear_cache()
