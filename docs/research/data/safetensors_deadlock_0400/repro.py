"""safetensors alone, no memopro: threads whose first slice reads on MPS meet deadlock.
argv: file, "cold" or "warm" (one read before the threads start)."""
import sys, threading, torch
from safetensors import safe_open
f = safe_open(sys.argv[1], framework="pt", device="mps")
slices = [f.get_slice(n) for n in f.keys()]
if sys.argv[2] == "warm": slices[0][...]
go = False
sys.setswitchinterval(1e-6)  # hand the GIL over whenever it is let go
def read(s):
    while not go: pass
    s[...]
ts = [threading.Thread(target=read, args=(s,), daemon=True) for s in slices]
[t.start() for t in ts]
go = True
[t.join(3) for t in ts]
sys.stdout.write("hung" if any(t.is_alive() for t in ts) else "ok"); sys.stdout.flush()
import os; os._exit(0)
