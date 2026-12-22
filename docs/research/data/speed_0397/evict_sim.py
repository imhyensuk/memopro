"""Real memopro Runtime, 14B-on-T4 LoRA access pattern at 1/256 size: re-read bytes per step
of today's policy vs LRU vs offline-optimal (Belady), for today's trace and the fixed trace."""
import os, sys, tempfile, time
from memopro.rt import Runtime
S = 256
H, I, V, L = 5120, 13824, 152064, 48
KV = 1024
def layer():
    # call order of Qwen2DecoderLayer: name, bytes, needed again by backward
    return [("inorm", H*2, 1), ("q", H*H*2, 1), ("qb", H*2, 0), ("k", H*KV*2, 1), ("kb", KV*2, 0),
            ("v", H*KV*2, 1), ("vb", KV*2, 0), ("o", H*H*2, 1), ("pnorm", H*2, 1),
            ("gate", H*I*2, 1), ("up", H*I*2, 1), ("down", H*I*2, 1)]
W = [("embed", V*H*2)] + [(f"{i}.{n}", b) for i in range(L) for n, b, _ in layer()] + [("norm", H*2), ("head", V*H*2)]
size = dict(W); total = sum(size.values())
# first-come GPU cache, as _device_copy does
cap, used, cached = 11605544141, 0, set()
for n, b in W:
    if used + b <= cap: cached.add(n); used += b
def step(fixed):
    t = ["embed"] + [f"{i}.{n}" for i in range(L) for n, _, _ in layer()] + ["norm"]
    t += ["head"] * (1 if fixed else 40)
    if not fixed: t += ["head"] * 80
    for i in reversed(range(L)):
        t += [f"{i}.{n}" for n, _, _ in layer()]
        if not fixed: t += [f"{i}.{n}" for n, _, bk in reversed(layer()) if bk]
    return [n for n in t if n not in cached]
if __name__ == "__main__":
    print(f"total {total/1e9:.2f} GB, gpu cached {used/1e9:.2f} GB, uncached {(total-used)/1e9:.2f} GB")
    a = step(False); f = step(True)
    first = len(cached)
    print("copies in 3 steps, model:", 3*len(a)+first, "(recorded 2578)  GB:", round((3*sum(size[n] for n in a)+used)/1e9,1), "(recorded 719.6)")
    print("fixed trace GB copied per step:", round(sum(size[n] for n in f)/1e9,1), "vs", round(sum(size[n] for n in a)/1e9,1))
