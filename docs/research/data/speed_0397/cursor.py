"""Eviction by following the previous cycle with a cursor (exact next use after one cycle)."""
import sys, os, bisect, collections
sys.path.insert(0, os.path.dirname(__file__))
from policy import *
def sim_cursor(t1, size, limit, steps=6, warm=3):
    t = t1*steps; n1 = len(t1); res = set(); used = 0; reads = 0; cur = None; follow = 0
    where = collections.defaultdict(list)
    for i, n in enumerate(t):
        if cur is not None and cur + 1 < i and t[cur+1] == n: cur += 1; follow += 1
        else:  # longest match among earlier uses of n (a handful of candidates)
            best = (-1, None)
            for j in where[n][-8:]:
                k = 0
                while k < 64 and j-k-1 >= 0 and t[j-k-1] == t[i-k-1]: k += 1
                if k >= best[0]: best = (k, j)
            cur = best[1]
        def dist(v):
            if cur is None: return -where[v][-1]
            w = where[v]; j = bisect.bisect_right(w, cur)
            return w[j] - cur if j < len(w) else (i - cur) + (w[0] if w else 0) + 1
        if n not in res:
            if i >= warm*n1: reads += size[n]
            if used + size[n] > limit:
                for v in sorted(res, key=dist, reverse=True):
                    if used + size[n] <= limit: break
                    used -= size[v]; res.discard(v)
            used += size[n]; res.add(n)
        where[n].append(i)
    return reads/(steps-warm)/1e9
s7, g7, t7 = dense(3584,18944,152064,28,512)
for name, t, s, lims in (("14B T4 train", step14(False), S14, (4.24e9, 7.45e9)), ("14B T4 train fixed", step14(True), S14, (4.24e9,7.45e9)),
                         ("7B M1 generate", g7, s7, (1.6e9, 2.9e9, 3.9e9))):
    for lim in lims:
        print(f"{name:20s} {lim/1e9:4.2f}GB today {sim(t,s,lim,'ema'):5.1f} cursor {sim_cursor(t,s,lim):5.1f} optimal {sim(t,s,lim,'opt'):5.1f}")
