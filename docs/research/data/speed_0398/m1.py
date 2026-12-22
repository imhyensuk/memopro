import sys, os, json, hashlib, warnings; warnings.filterwarnings("ignore")
which, d, budget, batch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
if which == "old": sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "old"))
import memopro, memopro.rt as rt
assert ("/old/" in memopro.__file__) == (which == "old"), memopro.__file__
import torch, transformers, tokenizers
core = tokenizers.Tokenizer(tokenizers.models.WordLevel({f"w{i}": i for i in range(151000)}, unk_token="w0")); core.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
tok = transformers.PreTrainedTokenizerFast(tokenizer_object=core, eos_token="w1")
g = torch.Generator().manual_seed(0); n = 4 * 512 * batch
text = " ".join(f"w{i}" for i in torch.randint(2, 151000, (n - 1,), generator=g).tolist())
r = memopro.finetune(d, [text], tokenizer=tok, budget=budget, seq_len=512, batch=batch)
h = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in r.model.parameters() if p.requires_grad)).hexdigest()[:16]
print(json.dumps(dict(which=which, budget=budget, batch=batch, steps=[round(x, 2) for x in r.step_seconds], losses=[x.hex() for x in r.losses], adapter=h, peak_MiB=(rt.process_peak_footprint() or 0) >> 20)))
