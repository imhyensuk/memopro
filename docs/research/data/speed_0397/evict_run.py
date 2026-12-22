import os, sys, collections
sys.path.insert(0, os.path.dirname(__file__))
from evict_sim import *
PAGE = 16384
def up(b): return max(PAGE, -(-b // PAGE) * PAGE)
path = os.path.join(os.path.dirname(__file__), "w.bin")
off, pos = {}, 0
for n, b in W:
    off[n] = pos; pos += up(b // S)
if not os.path.exists(path):
    with open(path, "wb") as f:
        left = pos
        while left: k = min(left, 1 << 20); f.write(os.urandom(k)); left -= k
def run(trace_step, limit, steps=5, warm=2, **kw):
    """re-read GB (full scale) per steady step with the real runtime"""
    kw.setdefault("prefetch", True)
    probe = Runtime(budget=64 << 20); res = probe.stats()["reserve"]
    rt = Runtime(budget=limit // S + res, lookahead=(64 << 20) // S, **kw)
    bufs = {n: rt.add_file(path, off[n], max(16, size[n] // S // 16 * 16), dtype="uint8") for n in dict.fromkeys(trace_step)}
    out = []
    for s in range(steps):
        r0 = rt.stats()["reread_bytes"] + rt.stats()["load_bytes"]
        for n in trace_step:
            p = rt._rt.pin(bufs[n].id, False); del p
        st = rt.stats(); out.append((st["reread_bytes"] + st["load_bytes"] - r0) * S / 1e9)
    return sum(out[warm:]) / len(out[warm:]), rt.stats()
def belady(trace_step, limit, steps=5, warm=2):
    t = trace_step * (steps + 1); nxt = [0] * len(t); last = {}
    for i in range(len(t) - 1, -1, -1): nxt[i] = last.get(t[i], 1 << 60); last[t[i]] = i
    res, used, reads = {}, 0, 0.0; n1 = len(trace_step)
    for i in range(n1 * steps):
        n = t[i]
        if n not in res:
            b = up(size[n] // S) * S
            if i >= warm * n1: reads += size[n]
            while used + b > limit:
                v = max(res, key=res.get); used -= up(size[v] // S) * S; del res[v]
            used += b
        res[n] = nxt[i]
    return reads / (steps - warm) / 1e9
if __name__ == "__main__":
    a, f = step(False), step(True)
    for name, lim in (("6GiB (limit 4.24GB)", 4244030260), ("9GiB (limit 7.45GB)", 7451992065)):
        for tn, t in (("today's trace", a), ("fixed trace", f)):
            now, s = run(t, lim)
            nopre, _ = run(t, lim, prefetch=False)
            lru, _ = run(t, lim, policy="lru", prefetch=False)
            print(f"{name:20s} {tn:14s} today {now:5.1f}  no-prefetch {nopre:5.1f}  LRU {lru:5.1f}  optimal {belady(t, lim):5.1f} GB/step  (wasted prefetch {s['prefetch_wasted']})")
