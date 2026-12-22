"""Prototype (not product code): forced copy path on the CPU, big-vocabulary small Qwen2.
today = memopro 0.2.0; A = head copied once per loss, each chunk's gradient taken right away;
B = the recomputation's copies kept until that layer's backward used them."""
import sys, os, types, warnings, time, hashlib
warnings.filterwarnings("ignore")
import torch, transformers, peft
import torch.nn.functional as F
import memopro.rt.torch as rtt
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny"); 
if not os.path.exists(d):
    torch.manual_seed(0)
    c = transformers.Qwen2Config(hidden_size=64, intermediate_size=256, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=152064, tie_word_embeddings=False, max_position_embeddings=1024)
    transformers.Qwen2ForCausalLM(c).to(torch.bfloat16).save_pretrained(d)

class Now(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, total, grad): ctx.g = grad; return total.clone()
    @staticmethod
    def backward(ctx, g): return ctx.g * g.to(ctx.g.dtype), None, None

def loss_A(model, ids):
    w = model.memopro_weights
    hidden = getattr(model, model.base_model_prefix)(input_ids=ids).last_hidden_state[:, :-1]
    t = ids[:, 1:]; count = (t != -100).sum(); head = model.get_output_embeddings()
    chunk = max(1, rtt.LOSS_CHUNK_BYTES // (hidden.shape[0] * head.out_features * 4))
    held = {id(p): w._tensor(id(p)) for _, _, p in w._own[head]}; w._holding.update(held)
    total, grads, scale = torch.zeros(()), [], torch.ones(()) / count
    try:
        for s in range(0, hidden.shape[1], chunk):
            h = hidden[:, s:s+chunk].detach().requires_grad_()
            with torch.enable_grad():
                y = head(h).float()
                part = F.cross_entropy(y.reshape(-1, y.shape[-1]), t[:, s:s+chunk].reshape(-1), ignore_index=-100, reduction="sum")
            grads.append(torch.autograd.grad(part, h, scale)[0]); total = total + part.detach()
    finally:
        for k in held: w._holding.pop(k, None)
    return Now.apply(hidden, total / count, torch.cat(grads, 1))

def run(mode, steps=4, seq=256, batch=1):
    torch.manual_seed(0)
    m = rtt.stream_model(d, budget="200MB", device="cpu"); w = m.memopro_weights
    w.copy, w.gpu_budget = True, 19464192 + 250000  # embeddings and two layers are kept, the head never
    a = peft.get_peft_model(m, peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"]))
    for l in m.modules():
        if isinstance(l, peft.tuners.lora.LoraLayer):
            for n in l.active_adapters:
                l.lora_A[n].to_empty(device="cpu"); l.lora_B[n].to_empty(device="cpu"); l.reset_lora_parameters(n, True)
    ps = [p for p in m.parameters() if p.requires_grad]
    for p in ps: p.data = p.data.float()
    m.train(); rtt.enable_checkpointing(m); opt = torch.optim.AdamW(ps, lr=1e-3)
    if "B" in mode: w.pack = types.MethodType(lambda self, t: t, w)  # the graph holds the copy itself
    loss_fn = loss_A if "A" in mode else rtt.causal_lm_loss
    g = torch.Generator().manual_seed(1); losses = []
    for i in range(steps):
        if i == 1: c0 = dict(w.copy_stats)
        ids = torch.randint(0, 152064, (batch, seq), generator=g)
        with rtt.saved_weights(m): L = loss_fn(m, ids); L.backward()
        opt.step(); opt.zero_grad(); losses.append(L.item().hex())
    c = {k: (w.copy_stats[k] - c0[k]) / (steps - 1) for k in ("copies", "copy_bytes")}
    h = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in ps)).hexdigest()[:16]
    return losses, h, c
import json
mode, batch = sys.argv[1], int(sys.argv[2]); t0 = time.time()
torch.set_num_threads(2)
l, h, c = run(mode, steps=3, seq=40, batch=batch)
print(json.dumps(dict(mode=mode, batch=batch, copies=c["copies"], MB=round(c["copy_bytes"]/1e6,1), losses=l, adapter=h, s=round(time.time()-t0,1))))
