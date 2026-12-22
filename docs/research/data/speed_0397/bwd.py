import os, time, statistics as st
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.01"
import torch
D="mps"; f1=lambda g,W: g@W; f2=lambda g,W: torch.mm(W.t(),g.flatten(0,-2).t()).t().contiguous().view(*g.shape[:-1],W.shape[1])
def once(f,g,W): a=time.perf_counter(); r=f(g,W); torch.mps.synchronize(); return time.perf_counter()-a
for name,o,i in (("7B gate/up",18944,3584),("3B gate/up",11008,2048),("7B down",3584,18944),("7B q/o",3584,3584),("7B k/v",512,3584)):
    for b,T in ((1,129),(1,512),(4,512)):
        same=0; a=[]; c=[]
        for seed in range(4):
            torch.manual_seed(seed); W=(torch.randn(o,i)*.02).bfloat16().to(D); g=(torch.randn(b,T,o)*1e-3).bfloat16().to(D)
            same+=torch.equal(f1(g,W),f2(g,W)); torch.mps.synchronize()
            for _ in range(3): a.append(once(f1,g,W)); c.append(once(f2,g,W))
            del W,g
        print(f"{name:11s} batch {b} x {T:4d}: today {st.median(a)*1e3:6.1f} ms  transposed {st.median(c)*1e3:6.1f} ms  ({st.median(a)/st.median(c):.2f}x)  same bits {same}/4", flush=True)
