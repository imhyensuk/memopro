import os, sys, time, statistics as st
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.01"
import torch, torch.nn.functional as F
D="mps"; V,H=151936,2048; S=1<<16; torch.manual_seed(0)
W=torch.randn(V,H,device=D,dtype=torch.bfloat16).mul_(.02); h0=torch.randn(1,511,H,device=D,dtype=torch.bfloat16); y=torch.randint(0,V,(1,511),device=D)
def t(f,n=3):
    f(); torch.mps.synchronize(); o=[]
    for _ in range(n): a=time.perf_counter(); r=f(); torch.mps.synchronize(); o.append(time.perf_counter()-a); del r
    return st.median(o)
head=lambda x: torch.cat([F.linear(x,W[i:i+S]) for i in range(0,V,S)],-1)
def step(c, back):
    """one forward; back: 'auto' = autograd as today, 'manual' = softmax gradient, transposed product per slice"""
    out=[]; tot=torch.zeros((),device=D)
    for s in range(0,511,c):
        x=h0[:,s:s+c]; l=y[:,s:s+c]
        if back=="auto":
            x=x.detach().requires_grad_(); p=F.cross_entropy(head(x).float().reshape(-1,V),l.reshape(-1),reduction="sum")
            out.append(torch.autograd.grad(p,x,torch.ones((),device=D)/511)[0]); tot=tot+p.detach()
        else:
            z=head(x)[0].float().requires_grad_(); p=F.cross_entropy(z,l[0],reduction="sum")
            g=torch.autograd.grad(p,z,torch.ones((),device=D)/511)[0].bfloat16()
            parts=[torch.mm(W[i:i+S].t(),g[:,i:i+S].t()).t() for i in range(0,V,S)]
            a=parts[0]
            for b in parts[1:]: a=a+b
            out.append(a[None]); tot=tot+p.detach()
    return tot,torch.cat(out,1)
what=sys.argv[1]
if what=="split":
    c=13; xs=[h0[:,s:s+c] for s in range(0,511,c)]
    print("chunk 13: head only %.2f s"%t(lambda:[head(x) for x in xs][-1]), "| head+loss %.2f s"%t(lambda:sum(F.cross_entropy(head(x).float().reshape(-1,V),y[:,s*c:s*c+c].reshape(-1),reduction="sum") for s,x in enumerate(xs))))
else:
    ref=step(13,"auto")
    for c,b in ((13,"auto"),(13,"manual"),(52,"auto"),(52,"manual"),(104,"manual")):
        r=step(c,b); print(f"chunk {c:3d} {b:6s} {t(lambda:step(c,b),2):.2f} s  same loss bits {torch.equal(r[0],ref[0])} same grad bits {torch.equal(r[1],ref[1])}  driver {torch.mps.driver_allocated_memory()>>20} MiB", flush=True)
