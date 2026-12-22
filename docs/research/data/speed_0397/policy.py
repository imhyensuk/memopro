"""Pure simulation of eviction policies on repeating traces: EMA period (today), LRU,
context clock (next use seen after the same (prev, cur) pair last time), optimal."""
import sys, os, collections
sys.path.insert(0, os.path.dirname(__file__))
from evict_sim import size as S14, step as step14
def sim(t1, size, limit, policy, steps=6, warm=3):
    t = t1 * (steps + 1); n1 = len(t1)
    nxt = [0]*len(t); seen = {}
    for i in range(len(t)-1, -1, -1): nxt[i] = seen.get(t[i], 1<<60); seen[t[i]] = i
    res = {}; used = 0; reads = 0
    last, period, uses, clocks, pair = {}, {}, collections.Counter(), {}, {}
    prev = None; ctx = None
    for i in range(n1*steps):
        n = t[i]
        if n not in res:
            if i >= warm*n1: reads += size[n]
            if used + size[n] > limit:
                known = [p for p in period.values() if p > 0]; typ = sum(known)/len(known) if known else 0
                def dist(v):
                    if policy == "opt": return res[v]
                    if policy == "lru": return i - last[v]
                    if policy == "ctx" and ctx is not None:
                        c = next((c for c in clocks[v] if c > ctx), None)
                        if c is not None: return c - ctx
                    p = period.get(v, 0) or typ
                    return (max(0, last[v] + p - i) + 1) if p else i - last[v] + 1
                order = sorted(res, key=dist, reverse=True)
                for v in order:
                    if used + size[n] <= limit: break
                    used -= size[v]; del res[v]
            used += size[n]
        res[n] = nxt[i]
        if uses[n]: g = i - last[n]; period[n] = g if not period.get(n) else .5*period[n] + .5*g
        uses[n] += 1; last[n] = i
        ctx = pair.get((prev, n)); pair[(prev, n)] = i
        clocks.setdefault(n, collections.deque(maxlen=8)).append(i); prev = n
    return reads/(steps-warm)/1e9
def dense(H, I, V, L, KV):
    lay = [("inorm",H*2,1),("q",H*H*2,1),("qb",H*2,0),("k",H*KV*2,1),("kb",KV*2,0),("v",H*KV*2,1),("vb",KV*2,0),("o",H*H*2,1),("pnorm",H*2,1),("gate",H*I*2,1),("up",H*I*2,1),("down",H*I*2,1)]
    size = {"embed":V*H*2,"norm":H*2,"head":V*H*2} | {f"{i}.{n}":b for i in range(L) for n,b,_ in lay}
    gen = ["embed"]+[f"{i}.{n}" for i in range(L) for n,_,_ in lay]+["norm","head"]
    tr = gen[:-1]+["head"]*120
    for i in reversed(range(L)):
        tr += [f"{i}.{n}" for n,_,_ in lay]+[f"{i}.{n}" for n,_,b in reversed(lay) if b]
    return size, gen, tr
if __name__ == "__main__":
    s7, g7, t7 = dense(3584,18944,152064,28,512)
    print("GB re-read per step/token          today(EMA)  LRU   ctx   optimal")
    for name, t, s, lims in (("14B T4 train", step14(False), S14, (4.24e9, 7.45e9)), ("14B T4 train, head+reuse fixed", step14(True), S14, (4.24e9,7.45e9)),
                             ("7B M1 train", t7, s7, (1.6e9, 2.9e9, 3.9e9)), ("7B M1 generate", g7, s7, (1.6e9, 2.9e9, 3.9e9))):
        for lim in lims:
            print(f"{name:31s} {lim/1e9:4.2f}GB " + " ".join(f"{sim(t, s, lim, p):7.1f}" for p in ("ema","lru","ctx","opt")))
