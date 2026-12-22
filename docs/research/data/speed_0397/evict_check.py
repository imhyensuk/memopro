import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
import evict_run as R
from evict_sim import *
# 1) validate: 3 steps incl. first, all weights, gpu-cached ones evicted after first copy, as on the T4
full = ["embed"] + [f"{i}.{n}" for i in range(L) for n,_,_ in layer()] + ["norm"]
def first():
    t = list(full) + ["head"]*120
    for i in reversed(range(L)):
        t += [f"{i}.{n}" for n,_,_ in layer()] + [f"{i}.{n}" for n,_,bk in reversed(layer()) if bk]
    seen=set(); o=[]
    for n in t:
        if n in cached:
            if n in seen: continue
            seen.add(n)
        o.append(n)
    return o
def recorded(limit, delay, prefetch=True):
    res = Runtime(budget=64<<20).stats()["reserve"]
    rt = Runtime(budget=limit//S+res, lookahead=(64<<20)//S, prefetch=prefetch)
    bufs = {n: rt.add_file(R.path, R.off[n], max(16, size[n]//S//16*16), dtype="uint8") for n in size}
    for t in (first(), step(False), step(False)):
        for n in t:
            p = rt._rt.pin(bufs[n].id, False); del p
            if n in cached: rt._rt.evict(bufs[n].id)
            if delay: time.sleep(delay)
    return rt.stats()
for name, lim, rec in (("6GiB", 4244030260, 107.6), ("9GiB", 7451992065, 83.8)):
    for delay in (0, 0.001):
        s = recorded(lim, delay)
        print(name, "delay", delay, "re-read GB in 3 steps: sim %.1f, T4 recorded %.1f" % (s["reread_bytes"]*S/1e9, rec), "wasted", s["prefetch_wasted"], "skipped", s["prefetch_skipped"], "prefetches", s["prefetches"])
