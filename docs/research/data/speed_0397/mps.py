import os, sys, time, statistics as st
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.01"
import torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
D = "mps"
def t(f, n=5):
    f(); torch.mps.synchronize(); o = []
    for _ in range(n):
        a = time.perf_counter(); r = f(); torch.mps.synchronize(); o.append(time.perf_counter() - a); del r
    return st.median(o)
torch.manual_seed(0); T = 512
if sys.argv[1] == "mat":
    for name, o, i in (("mlp up/gate 18944x3584", 18944, 3584), ("mlp down 3584x18944", 3584, 18944), ("q/o 3584x3584", 3584, 3584)):
        W = torch.randn(o, i, device=D, dtype=torch.bfloat16); x = torch.randn(1, T, i, device=D, dtype=torch.bfloat16); g = torch.randn(1, T, o, device=D, dtype=torch.bfloat16)
        fl = 2 * T * o * i / 1e9; r = {}
        r["forward F.linear"] = lambda: F.linear(x, W)
        r["backward g@W (today)"] = lambda: g @ W
        r["backward 2-D mm"] = lambda: torch.mm(g[0], W)
        r["backward (W^T g^T)^T"] = lambda: torch.mm(W.t(), g[0].t()).t().contiguous()
        ref = g @ W
        print(name, "|", " | ".join(f"{k} {fl/t(f):.0f} GFLOPS" for k, f in r.items()), "| same bits:", torch.equal(ref[0], torch.mm(g[0], W)), torch.equal(ref[0], r["backward (W^T g^T)^T"]()))
        del W, x, g, ref; torch.mps.empty_cache()
else:
    V, H = 151936, 2048
    W = torch.randn(V, H, device=D, dtype=torch.bfloat16); h0 = torch.randn(1, 511, H, device=D, dtype=torch.bfloat16); y = torch.randint(0, V, (1, 511), device=D)
    S = 1 << 16; c = (8 << 20) // (V * 4)
    head = lambda x: torch.cat([F.linear(x, W[i:i+S]) for i in range(0, V, S)], -1)
    part = lambda h, l: F.cross_entropy(head(h).float().reshape(-1, V), l.reshape(-1), reduction="sum")
    def today():
        h = h0.detach().requires_grad_(); tot = torch.zeros((), device=D)
        for s in range(0, 511, c): tot = tot + checkpoint(part, h[:, s:s+c], y[:, s:s+c], use_reentrant=True)
        (tot / 511).backward(); return h.grad
    def once():
        g = []; k = torch.ones((), device=D) / 511
        for s in range(0, 511, c):
            h = h0[:, s:s+c].detach().requires_grad_(); g.append(torch.autograd.grad(part(h, y[:, s:s+c]), h, k)[0])
        return torch.cat(g, 1)
    print("3B head, 512 tokens: today %.2f s, one forward %.2f s" % (t(today, 3), t(once, 3)), "same bits:", torch.equal(today(), once()))
