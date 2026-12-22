# Changelog

All notable changes are recorded here. The research log (`docs/research/`) holds the reasons.

## Unreleased

### Faster: training steps (0397, 0398)
- The output head runs once per piece of the loss instead of twice, and on CUDA it is copied to
  the GPU once per step. Before, every piece copied it again in its forward, recomputation and
  backward: 120 times per step at 512 tokens, 98% of what Qwen2.5-7B copied on a T4. A
  recomputed layer's copies also serve the backward right after it. Losses and adapters are the
  same bit for bit. Steps on an 8 GB M1 took about 15% less time on a small model with a
  151,936-word vocabulary; CUDA times are not measured yet.
- On CUDA the automatic GPU cache leaves room for a whole layer when that is larger than the
  largest weight.

## 0.2.1

Two fixes. Upgrade if you use transformers 5.24 or later: with it, 0.2.0 can give wrong text or NaN
without an error. If you stay on 0.2.0, keep `transformers<5.24`, and pass `draft=None` for Gemma 4.

### Fixed: wrong results with new transformers versions (0399)
- `generate` with a draft (also one memopro picks itself) gives the text of plain greedy
  generation again with transformers 5.24 and later. These call a layer's cache `cache` instead
  of `past_key_values`; memopro did not find it and checked the proposed tokens together, which
  can turn a near-tie (3 of 120 generations of a tiny random model). The cache is now found by
  what it is.
- A model whose rows cannot be computed one at a time is refused with a draft instead of computed
  differently without a word; with an automatic draft it generates without one. This concerns
  Gemma 4, whose drafts could change the text with every transformers version (1 of 60
  generations of a tiny random model), and Qwen3.5.
- Streamed Qwen3.5 no longer gives NaN and wrong text with transformers 5.25 and later, which read
  `conv1d.weight` in a function outside the module. Any operation on a streamed weight outside
  its own module's forward now gets the real weight, however the code reaches it, instead of
  computing with an empty one without an error.

### Fixed: `load` could stop for good on Apple GPUs (0400)
- `memopro.load` of a model that fits an Apple GPU could hang without an error: safetensors 0.8.0
  deadlocks when two of transformers' loader threads make the process's first read on MPS at the
  same moment. memopro now makes that first read itself, from one thread, before loading.

## 0.2.0

The first 0.2 release: everything in the 0.2.0 betas below, plus 14B on a T4, more model
families and a swap warning (E069-E074; docs/research/0365-0382).

### Added: a warning when the ceiling is above the free memory (0382)
- `finetune` and `generate` warn when the ceiling is above what is free now besides what the
  process holds: memopro stays within it, but the system may swap other programs to the disk
  (E069 V1: 7B LoRA on an 8 GB M1 kept within 4-5 GiB while system swap grew 0.5-1.2 GB).

### Fixed: CUDA generation with an automatic draft (0366)
- The automatic draft's GPU plan counts what a verification holds (one target layer and the
  output head at once); a CUDA out-of-memory while drafting with a draft memopro chose now gives
  the same text without the draft instead of failing (E068 on a T4: 7B with a 1.5B draft).
- On CUDA the automatic draft is used only when it pays for the GPU cache it takes: a pass must
  copy less than twice the bytes it would without it (0367: 7B on a T4 went from 1.55 to 7.3
  s/token with a 1.5B draft, counting the time to load the model, so it now generates without
  one).
- On CUDA `generate` keeps the whole model on the GPU when it fits next to the generation, as it
  does loaded normally, instead of copying what the training-sized cache left out again for every
  token (7B on a T4: about 2 GB per token; now 1.04x the plain run after the first token, 0.066 vs
  0.064 s/token, with the same text and a 2.32 GiB process peak). Running out of that room falls back to the automatic cache with the same text; a `gpu_budget` you set stands.
- Correction to 0.2.0b4: `finetune` on an Unsloth model is not known to match Unsloth bit for bit. Unsloth differs from itself run to run from the first backward pass, even with deterministic torch; memopro starts from the same adapters and first loss, and its later differences are the same size (E072, 0373).
- Models streamed by `finetune`/`generate` keep a little of the process ceiling free for what
  grows between two measurements (7B generation peaked 0.95 MiB over 7 GiB).
- On CUDA `finetune` keeps the largest weight out of the automatic GPU cache: the backward pass
  copies it in beside the activations (14B on a T4 failed with `CUBLAS_STATUS_ALLOC_FAILED`
  when its 1.45 GiB output head came in, E074).

### Fixed: other model families (E073, 0374)
- A module that reads a child's weight without calling it (Qwen3.5's `self.conv1d.weight`) gets
  that weight pinned. Before, streamed Qwen3.5 gave wrong text and NaN losses without an error.
- `generate` without a draft no longer needs a Llama-like layout: Qwen3.5 runs, and Phi's
  `final_layernorm` is found for drafts.
- Gemma 4's per-layer settings no longer stop the memory estimate.
- An automatic draft that a model cannot use (Qwen3.5, DeepSeek V3.2) gives the same text without
  it instead of an error.
- A small weight stored in another dtype than the model's (Qwen3.5-4B's float32 `A_log`) is cast
  once, as `from_pretrained` does, instead of refusing the model.

## 0.2.0b4 (beta)

CSV sorting and joining beyond memory (text keys, quoted CSV), locked buffers, models you loaded
yourself (Unsloth), CUDA generation fixes, and Windows wheels (E068-E070; docs/research/0353-0364).

### Added: Windows wheels (0364)
- Releases include an x86_64 Windows wheel, so `pip install memopro` works on Windows without a
  Rust toolchain.

### Added: models you loaded yourself, Unsloth included (0363)
- `memopro.finetune` / `memopro.generate` take a PyTorch model you loaded (Unsloth's
  `FastLanguageModel`, Transformers; pass its tokenizer) and train or run it as it is, with its
  own layers and loss: the results of training or generating with it directly under the same
  settings, at its own speed. An Unsloth model gets Unsloth's LoRA layers
  (`FastLanguageModel.get_peft_model`) and generates in its inference mode. The whole process is
  checked against the ceiling before and after every step.

### Changed: CUDA generation (0363)
- Weights copied into the GPU cache give up their host copy (read again from the file, checked,
  if the cache is dropped): a model that fits the GPU holds almost no host memory.
- `generate(draft="auto")` drafts on CUDA again, only while the model's weights do not all fit
  the GPU cache; the draft's 16-bit weights and its own generation memory are taken off the
  cache first, and the draft loads straight to the GPU.

### Changed: `memopro.sort` / `memopro.join` read text keys and quoted CSV (0362)
- Keys compare as numbers when every key in the file is an integer (found in the first pass),
  else as bytes, as `LC_ALL=C sort` orders them; a join compares numbers when every right key
  and the left file's first keys are integers.
- RFC 4180 quoting: fields in `"` may hold commas, line breaks and `""`; a row ends at a line
  break outside quotes; a key's enclosing quotes are left out when it is compared.
- A ceiling too small for even one buffer beside the process is refused at once with what the
  process holds, instead of splitting the key range until no split is left. The plan counts
  what the runtime's compression threads keep.

### Added: `memopro.sort` and `memopro.join` (0357)
- Sort a CSV file by an integer column, or join two on one, when the file is larger than
  memory: everything memopro holds stays within the ceiling and nothing of its own is written to
  the disk. The input is read again as often as the ceiling needs (each block checked against
  its first read); the rows of a pass sit in runtime buffers that are compressed losslessly
  when the ceiling is reached. Output goes to a file or to a function. Simple CSV only (a header,
  `\n` or `\r\n` line endings, `,` between fields, no quoted fields), integer keys.
- Rows, keys and gathers are Rust kernels (`memopro::csv`) writing into reused buffers.

### Added: locked runtime buffers (0357)
- `Runtime.alloc(..., locked=True)` / `array(..., locked=True)` keep a buffer in RAM for its
  whole life (mlock): it takes its room in the budget at once and is never compressed, swapped or
  compressed by the operating system, for memory that must never wait (a real-time audio
  buffer). `BudgetExceeded` when the budget cannot hold it, `ModeUnavailable` when the system
  refuses the lock. Rust: `Runtime::alloc_locked`.

### Fixed: `generate(folder)` called again is no longer refused (0353)
- Each call with a folder streams a new model; the one before stayed in a reference cycle until
  the collector ran, so its runtime and GPU copies counted as the process's and the next call
  was refused (`BudgetExceeded` at the second prompt on a Colab T4, E068). A new streamed
  model now collects first and empties the device cache.

## 0.2.0b3 (beta)

Fix from the T4 re-run of 0.2.0b2 (E068, docs/research/0351).

### Changed: no automatic draft on NVIDIA GPUs (0351)
- `generate(draft="auto")` drafts only on Apple GPUs. On a Colab T4 the automatic 16-bit draft
  made 3B generation slower and pushed the process 1.2 GiB over its ceiling, and 7B with a
  1.5B draft ran out of GPU memory (E068). `draft=` given explicitly still drafts on CUDA.

## 0.2.0b2 (beta)

Fixes from the first beta on Colab (E068, docs/research/0348-0349).

### Fixed: a broken model copy on the disk no longer stops `generate` (0348)
- The automatic draft search skips model folders whose safetensors cannot be read (for example
  link text in a synced Hugging Face cache) instead of failing the whole generation (E068 on a
  Colab T4).

### Fixed: `memopro run` and `enable` keep NumPy data within the ceiling on Linux again (0349)
- The pager kept each compressed chunk in a block reserved for the worst case, about a whole
  chunk, and glibc held such blocks after use: the image-stack program peaked at 727 MB under a
  423 MB ceiling (E068). Compressed chunks now live in pages of their own, returned at once:
  432 MB.

## 0.2.0b1 (beta)

The first beta of 0.2.0: everything is lossless and nothing memopro makes is written to the
disk; the ceiling you set holds for the whole process; models loaded with `mlx_lm.load` run and
train as mlx-lm runs them.

### Upgrading from 0.1.x
- Budgets: `"auto"` is 80% of the machine's memory; a size is the ceiling as given (for the
  whole process in `finetune`, `generate` and `enable`); the forms `"-2GB"`, `"2GB..6GB"`,
  `"6GB!"`, `{use, min, max}` and the settings `budget_basis`, `headroom` raise an error showing
  the new form. Ceilings that only fitted the weights before may now be refused: the process
  itself (Python, torch, the tokenizer: about 0.5-1 GB) counts.
- Removed: `check`, `train_session`, `optimize`, `hibernate`, `census`, `elastic`, the technique
  registry, `memopro check`, the notebook magics, every disk-writing feature (spill, file
  residency, disk offload, `fallback="stored"`, `disk_writes` and related settings) and every
  automatic lossy choice (`quality`, `prefer`; int4/int8/half are never picked for you). Each
  removed name raises an error that says what to use instead.
- `load` loads exactly as stored, or what you passed (`dtype=`, `quantization_config=`), and
  streams a model that does not fit.
- New: mlx-lm models in `finetune` and `generate` (`pip install "memopro[mlx]"`).

### Changed: PyTorch models keep the whole process within the ceiling (0344)
- `finetune` and `generate` (PyTorch) now hold back, besides the step's or generation's memory,
  what the process holds outside the runtime (Python, torch, the tokenizer, other models), with
  a first-step allowance until it is measured and 64 MiB for what comes and goes between
  measurements; the streamed model's runtime also shrinks by the process's footprint as it runs
  (`process_budget`). On an 8 GB M1 (MPS) the peak footprint went 2,126 -> 1,452 MiB at a
  1.5 GiB ceiling (Qwen2.5-1.5B), 3,131 -> 2,515 MiB at 2.5 GiB (3B training) and 3,084 ->
  2,523 MiB (3B generation); losses and text unchanged, same speed. Small ceilings that only
  fit the weights before are now refused, naming what the process holds besides.

### Changed: MLX models keep the whole process within the ceiling (0343)
- `generate` and `finetune` with an mlx-lm model now count what the process already holds
  outside MLX (Python, libraries, the tokenizer) and MLX's buffer cache (now one layer) against
  the ceiling; before, only MLX memory was counted and the process went up to ~300 MiB over it
  (E067). Qwen2.5-1.5B at 1.5 GiB: peak footprint 1,461 MiB (was 1,784 MiB above the start),
  50.6 tok/s; Qwen2.5-3B at 2.5 GiB: 2,432 MiB, 20.2 tok/s; results unchanged bit for bit.

### Changed: MLX LoRA reads the next layer while the current one computes (0340)
- A streamed layer's weights are read in the background while the layer before it computes
  (at most two streamed layers in memory, as before); the last layer of forward is used by
  backward without reading it again, and the first streamed layer stays for the next forward.
  Losses unchanged bit for bit. Qwen2.5-3B at 2.5 GiB on an 8 GB M1: 20.3-21.0 -> 25.4-26.8
  tok/s (batch 1, 129 tokens); reads from the SSD now set the pace, so a larger batch gives
  more tokens per read (batch 4: 71.3 tok/s at the same ceiling).

### Added: LoRA training of mlx-lm models within the ceiling (0339)
- `memopro.finetune(model, texts, tokenizer=tok)` with a model from `mlx_lm.load` trains it with
  mlx-lm's LoRA layers and loss (a model that already has LoRA layers keeps them), one decoder
  layer at a time: forward keeps each layer's input, backward recomputes each layer for its
  vector-Jacobian product, and the layers that do not fit are read again from their files both
  ways. Losses and adapters equal mlx-lm's whole-graph training step bit for bit. Qwen2.5-1.5B
  (10 x 129 tokens) at 1.5 GiB on an 8 GB M1: 59.1 tok/s (whole-graph MLX 84.5 at 3.5 GB with
  1.6 GB of swap; PyTorch path 45.4), the same losses; Qwen2.5-3B at 3 GiB: 21.7 tok/s.

### Added: mlx-lm models within the ceiling (0337)
- `memopro.generate(model, prompt, tokenizer=tok)` with a model from `mlx_lm.load` runs it with
  mlx-lm as given (the text is mlx-lm's own) and keeps it within the ceiling: the decoder layers
  that fit stay in memory, the others are read again from their files each token; a layer that
  differs from its file is kept. It also keeps within what the machine can give without
  swapping. Nothing is written. Qwen2.5-1.5B at 1 GiB on an 8 GB M1: 1.09 s/token (PyTorch path
  1.30), peak 1,013 MiB; Qwen2.5-3B at 4.5 GiB with other apps open: 2.05 s/token (2.68), swap
  +43 MiB. `pip install memopro[mlx]`.

### Removed: the internals of the removed features (0335)
- The code behind hibernation, census, γ (elastic), `check`/`optimize`/`train_session`, the
  technique registry and the Rust spill engine, write ledger, pressure signal and file mappings
  is gone, with their tests and the Colab notebooks of past experiments that used them
  (E021-E024, A2). `%load_ext memopro` (the `%hibernate`/`%wake` magics) and the settings
  `hibernate_modes`, `idle_cells`, `idle_seconds` now raise an error that says what to use.

### Changed: a ceiling above what the machine can give no longer makes the system swap (0332)
- The streaming runtime (`load`, `generate`, `finetune`) and the transparent pager (`memopro run`,
  `memopro.enable`) now also keep within what the machine can still give without swapping
  (keeping 5% of the memory, at least 256 MiB, for everyone else). That room rises only by what
  is really freed, not by what macOS frees by swapping other programs out. The ceiling you set
  still holds; nothing is refused because of it. Qwen2.5-3B at a 4.5 GiB ceiling on an 8 GB M1
  with other apps open: before, no result after 33 minutes (8 GB of swap); now 2.09 s/token,
  peak 3.9 GB, swap +187 MiB.

### Added: a self-draft when no smaller model is on the disk (0329)
- On Apple GPUs, `generate(draft="auto")` with no sibling model drafts with an int4 copy of the
  model itself, made in memory (never written to the disk), when the model is larger than its
  budget and the budget holds the copy; the text is the same as without a draft.
  The copy is made only when the machine can also hold it without swapping (0333); a note
  says so when it cannot. Qwen2.5-3B at 4.5-5 GiB on an 8 GB M1: 2.7-2.8 -> 1.25-1.28 s/token.

### Removed (breaking): automatic lossy choices and every disk-writing feature (0328)
- `load` keeps the model exactly as stored (or splits it between the GPU and RAM with
  accelerate, CUDA only) and streams it when it does not fit; it never picks half precision,
  int8 or int4 for you. Pass `dtype=` / `quantization_config=` yourself and that model is your
  original, loaded as given. The settings `quality` and `prefer` (and `run --quality`) are gone.
- memopro writes nothing to the disk besides downloads: spill, the `residency="file"` cache,
  disk offload, `fallback="stored"` and the settings `disk_writes`, `spill_dir`,
  `daily_write_limit`, `min_free_disk_fraction` (and `run --fallback`, `--disk-writes`) are
  removed. Using a removed name raises an error that says what to do instead.

### Changed (breaking): the budget is the ceiling you set, 80% of the memory by default (0327)
- `"auto"` is now 80% of the machine's memory (the container's limit when there is one), not
  the memory free at the moment minus 10%. A size such as `"6GB"` is the ceiling as given, on
  any machine and whatever is free; `"50%"` / `0.5` is a share of the machine's memory; per
  pool `device=8GB,host=24GB`. A ceiling above what is free now is kept, with a note.
- Removed: the budget forms `"-2GB"`, `"2GB..6GB"`, `"6GB!"` and `{use, min, max}`, and the
  settings `budget_basis` and `headroom` (also `--budget-basis`); they raise an error that shows
  the new form. A ceiling you set is never shrunk by memory-pressure watching.

### Removed (breaking): a smaller public API (0327)
- The top level keeps `enable`/`disable`, `finetune`, `generate`, `load`,
  `configure`/`using`/`get_config`, `doctor`, the errors and `memopro.rt`; the CLI keeps
  `memopro doctor` and `memopro run`. `check`, `train_session`, `optimize`, `hibernate`,
  `census`, `elastic` and the technique registry (`Technique`, `register_technique`,
  `registry`, ...) are gone from it, as are `memopro check` and the `run` options
  `--census`, `--elastic`/`--no-elastic`, `--modes` and `--transparent`. Using a removed name
  raises an error that says what to use instead.

### Changed: the transparent pager compresses several chunks at once (0326)
- When a fault needs room, the pager (`memopro run`, `memopro.enable`) now picks the chunks it
  needs plus a few cold ones (up to one per core, at most 8 and an eighth of what fits) and
  compresses them side by side on its own threads, so the next faults find room without
  waiting. Programs at half the memory they need on an M1, results unchanged: an image stack
  4.5 -> 3.6-4.2 s, a pandas table 147-191 -> 125-135 s, a NumPy simulation 157-160 ->
  104-110 s.

### Changed: `memopro.generate` picks a draft on its own (0322)
- `draft` now defaults to `"auto"`: on Apple and NVIDIA GPUs, a causal LM already in the
  Hugging Face cache that shares the tokenizer and is at most a third of the model's size
  (the closest to a fifth) drafts tokens, found once per model and kept for later calls.
  Nothing is downloaded for it; when none is there, a one-time hint says how to name one. A
  budget that cannot hold the draft as well, found before or during generation, means
  generating without it, and a streamer still gets every token once. Drafts are looked for in
  the new `model_dirs` setting (folders where you keep models; `MEMOPRO_MODEL_DIRS` with the
  platform's path separator), in the folders next to a model loaded from a folder, and in the
  Hugging Face cache when there is one. A draft whose size (read
  from its file headers) would leave too little room beside the generation is not loaded at
  all, and the message says which budget would let it draft. The text is the same with or
  without a draft; `draft=None` turns it off. Qwen2.5-1.5B streamed on an M1 with Qwen2.5-0.5B
  found next to it: 1.43 -> 1.07 s per token at a 1.5 GiB budget, unchanged at 1 GiB (no room
  for the draft).

### Changed: saved activations on the Apple GPU no longer pass through the CPU (0321)
- When `memopro.enable` moves activations saved for backward into runtime buffers, an MPS
  tensor is now copied by the GPU straight into the runtime memory (wrapped as an MPS tensor,
  no copy on unified memory) and back out of it, queued like the rest of the step instead of
  waiting for the GPU at every tensor. Wrapped buffers go back to the runtime in batches of
  64 MiB behind one MPS event. Qwen2.5-0.5B LoRA, 512 tokens, about 2.1 GB moved per step on an
  M1: 6.1-6.4 s per step when nothing needs compressing (was 11.9-17.9; 5.9-6.3 without moving
  at all), 8.2-9.7 s with a 1.7 GB runtime (was 14.6-33.5), and about 2 GB less peak memory.
  Gradients are unchanged.

### Added: `over_ceiling`, what happens when data must come back and the ceiling is full (0320)
- A new setting (`memopro.configure(over_ceiling=...)`, `memopro.enable(..., over_ceiling=...)`,
  `MEMOPRO_OVER_CEILING`, `memopro.toml`). `"error"` (default) keeps the ceiling: when backward
  needs a saved activation back and there is no room, `BudgetExceeded` is raised, now with a
  hint to this setting. `"allow"` gives the exact bytes back over the ceiling instead, warns
  once and counts it (`Session.measured()["activations_over_ceiling"]`), so a training run is
  not lost. Results are the same either way.
- `memopro.rt.Buffer.read_into(out)` (Rust `Runtime::read_into`): a buffer's bytes copied or
  decompressed straight into caller memory, without room in the budget.

### Changed: bf16 buffers are compressed with EDR in the runtime (0318)
- When the runtime compresses a buffer of 2-byte elements, it tries EDR next to byte shuffle +
  zstd on the first MiB and keeps EDR when it is at most 1.15x the zstd size, which is the case
  for bf16 (75% instead of 69% of the size); float16 and integers stay on zstd. EDR restores
  about twice as fast and compresses about 1.5x as fast: on an M1, bf16 layer tensors restore at
  3.0-3.2 GB/s instead of 1.3-1.8. If room runs out while EDR pieces are stored, they are
  re-stored as zstd one piece at a time and later compressions use zstd, so whatever fitted
  before still fits. Results are unchanged.

### Changed: the runtime compresses and restores pieces in parallel (0317)
- A compressed buffer's pieces are decompressed on every core at once, and compressed several at
  a time when the budget has room for them (one at a time when it is full, so the ceiling holds
  as before). Restoring bf16 weights: about 1.5x faster on an M1 (1.2-1.9 GB/s instead of
  0.7-1.1); results unchanged.

### Added: EDR v2, a lossless 10.7-bit form of bf16 weights (0315)
- `memopro.rt.edr.encode2` / `decode2`: the exponents as per-tensor Huffman codes in blocks that
  decode in parallel, sign and mantissa as nibbles. Every bit comes back; without the low
  nibbles it is the same draft as EDR v1. Qwen2.5-0.5B: 66.7% of its size (EDR v1 75.1%, zstd
  level 1 77.9%); decoding runs at about 2.2 GB/s on an M1 (EDR v1 about 6.5).

### Changed: every default is lossless (0314)
- `quality` now defaults to `"lossless"` (was `"balanced"`) and `fallback` to `"stream"` (was
  `"none"`): `memopro.load` no longer quantizes on its own; a model that does not fit as stored
  is streamed, results unchanged. `memopro run` and `train_session` follow the same default.
  Half precision, int8 or int4 stay available with `quality="high"`, `"balanced"` or `"low"`
  (`memopro run --quality ...`). A budget too small even for streaming still gets the usual
  explanation with settings that would fit.

### Added: EDR, a lossless 12-bit form of bf16 weights (0308, 0310, 0313)
- `memopro.rt.edr`: a bf16 weight as a 1-byte base (sign | exponent index | top 3 mantissa
  bits) and a 4-bit residual, with a 15-entry exponent table and a short escape list. Base and
  residual give back every bit; the base alone is a draft (the same values with their low 4
  mantissa bits cleared). Encoded and decoded in the Rust core (decode 4.6-9.4 GB/s on an M1),
  or rebuilt on any torch device with integer operations. Qwen2.5-0.5B: 75.1% of its size.
- `stream_model(edr=True)` (CUDA): the device cache keeps copies first and the other bf16
  weights in EDR form, so a model up to 4/3 of the cache stays on the GPU and nothing crosses
  PCIe after the first pass. Results are unchanged.

### Removed: lossy int4 streaming (0309)
- `stream_model(precision="int4")` (experimental since 0.1.9) is gone: results stay lossless.
  `precision` keeps only `"stored"`, and `"int4"` raises `InvalidArgument`. Fast drafts come
  from the lossless EDR format instead.

### Changed: a ceiling that cannot be kept no longer costs a refault storm (0306)
- When memory outside the pager, compressed chunks and incompressible chunks alone already
  pass the process ceiling, the pager stops squeezing what is left (that only refaulted: an
  unchanged Polars aggregation at half its memory took 104 s instead of 1.4 s). Its chunks may
  then use the pager's own budget, as far as the machine still has room without swapping.
  The same program now takes 5 s; results are unchanged, and `memopro.enable` still warns while
  it runs and reports the excess (here +522 MB instead of +325 MB, below the plain run's peak).
  Programs that fit their ceiling are not affected.
- Pager statistics gain `holds`: how often the chunks were given that room.

### Added: models are downloaded once when streamed by name (0307)
- `stream_model`, `finetune` and `generate` given a Hugging Face name that is not on this disk
  now download it once into the Hugging Face cache (weights, configs and tokenizer only) and say
  how many bytes they wrote; later runs read the cache and write nothing. Before, they stopped
  with `ModeUnavailable` and the README quick start needed a separate download step.
- A download that would leave less than 5% of the disk (at least 2 GiB) free is refused. The
  20% floor of `min_free_disk_fraction` stays for writes repeated while a program runs.
- New setting `download` (`"auto"` default, `"never"`; `MEMOPRO_DOWNLOAD`).
- A streamed hub model reads its config and tokenizer from the snapshot holding its weights.
- Only one layout of the weights is downloaded: the Hugging Face format files when a repository
  also holds the same weights in another layout (Mistral-7B-Instruct-v0.3 29.0 → 14.5 GB,
  CLIP-ViT-bigG 20.3 → 10.2 GB; 0311).
- Draft models (`draft="name"`) and `memopro.load("name")` download the same way: once, with
  the notice, the free-disk check and one layout of the weights (0312).

## 0.1.10 (alpha)

### Fixed: two streamed models on one Apple GPU (0298)
- What a generation or fine-tuning step keeps on the GPU is now counted without the wrapped
  weights of other streamed models in the process and what their runtimes already hold back.
  Before, a second model counted the first model's weights as its own memory: it was refused
  with `BudgetExceeded`, or held back that much and re-read its weights (Qwen2.5 0.5B + 1.5B
  int4: refused at 0.75 GB, otherwise the next answers 1.5-4.6x slower). One model alone is
  counted as before.

## 0.1.9 (alpha)

### Added: streaming output from `memopro.generate` (0284)
- `memopro.generate(..., streamer=None, stopping_criteria=None)` passes both to
  `model.generate` as they are, so a Transformers `TextIteratorStreamer` can stream tokens while
  the budget handling stays the same. The text from the streamer equals the returned text.

### Added: experimental int4 streaming on Apple GPUs (0285–0291)
- `memopro.rt.torch.stream_model(..., precision="int4")` streams int4 weights (torch's int4
  kernel, group 32; embeddings, norms and the output head stay as stored) from a file cache
  written once. Writing it needs `disk_writes="allow"` and room in the disk budget; it is rebuilt
  when the model's files change, and it is written one layer at a time (Qwen2.5-7B: 60 s, peak
  footprint 2.2 GB). Other devices raise `ModeUnavailable`.
- Not lossless: output equals the same int4 model in memory, not the original. The default
  `precision="stored"` stays lossless.
- 8 GB M1, same budget, no draft: Qwen2.5-3B at 1 GiB 2.46x faster than 16-bit streaming
  (0.98 vs 2.41 s/token; WikiText-2 perplexity +7.6%), Qwen2.5-7B at 1.5 GiB 2.6x (2.54 vs
  6.63 s/token; perplexity +4.4% on 512-token windows). Peak footprint equals 16-bit streaming.
  The first token of a 512-token prompt is slower (3B 1.15x, 7B 1.5-1.6x).
- `StreamedWeights` also streams buffers left on the meta device (the int4 layers' codes).

### Changed: int4 layers unpack long inputs in slices (0288)
- From 160 input rows on, `Int4PackedLinear` multiplies 512 output rows at a time, each unpacked
  in float32 pieces of at most 8 MiB, instead of unpacking the whole weight. This also applies to
  int4 models loaded with `memopro.load` and to drafts. Outputs are unchanged bit for bit
  (Qwen2.5-3B logits, 159-1,024 tokens) at the same speed; the GPU memory left after a
  512-token pass drops from about 1 GiB to under 30 MiB.

## 0.1.8 (alpha)

### Fixed: messages and README for new users
- Reports, notes, warnings and CLI help no longer cite internal research record numbers
  (such as `E013a/0088`) or the Greek name of memory-pressure watching.
- README (ko/en): the NumPy example peaks at about 2.4 GB on macOS (it said 1.8 GB).

## 0.1.7 (alpha)

### Added: draft models on NVIDIA GPUs (0276)
- `draft_model(device="cuda")` keeps a 16-bit draft in GPU memory (bfloat16, or float16 on GPUs
  without native bfloat16 such as the T4: torch's int4 kernel needs sm80+), and the target's GPU
  cache gives up the draft's size; `memopro.generate(..., draft=...)` uses it on CUDA.
- Verification on the copy path (CUDA) reuses each layer's device copies for all its rows; it
  copied uncached weights again for every row, so a draft made more copies than none (forced
  copy path on the CPU, no cache: 1,262 copies plain, 1,862 with a draft before, 626 after).

### Fixed: README claim on training losses
- Generation and inference outputs equal a plain run; training losses are identical across
  budgets (against plain PEFT training they differ from step 2 in the last digits, 0220).

## 0.1.6 (alpha)

### Fixed: `finetune`/`generate` on Apple GPUs set the MPS watermark too late (0274)
- With `device="auto"` they probed MPS (which starts it) before lowering torch's MPS low
  watermark, so a fresh `memopro.finetune(name)` warned that its own setting came too late and
  activations over 10 MiB could reserve 1 GiB heaps. The watermark is now set before the probe
  (`memopro.rt.torch.set_mps_watermark`).

### Changed: README and package metadata
- README (ko/en) reorganised: overview, features, who it is for, installation, commands and API,
  a quick start verified to run as pasted, advanced usage and benchmarks, contributing.
- PyPI keywords and Python 3.11–3.14 classifiers.

## 0.1.5 (alpha)

### Fixed: defects found by the Colab breadth test E053 (0269, 0270)
- `stream_model(model_class=...)` reads the class's own config, so the vision tower of a whole
  CLIP or SigLIP checkpoint (`CLIPVisionModel`, `SiglipVisionModel`) streams; it failed with
  `'CLIPConfig' object has no attribute 'hidden_size'`.
- `nn.MultiheadAttention` reads `out_proj.weight` without calling `out_proj`: such a module now
  pins its children's weights too (SigLIP's pooling head saw meta tensors).
- Hibernation on torch 2.11: a function compiled before `hibernate.now` ran on the emptied
  weights, because torch 2.11 skips tensor guards while the holding dict keeps its tag. The
  module's parameter and buffer entries are now rebound, so dynamo checks them again.

### Changed: README
- Rewritten around use cases, how to use memopro and measured results, with the Colab T4
  results and what is practical (14B 16-bit LoRA on a T4 completes but runs about 1 token/s,
  0271).

## 0.1.4 (alpha)

### Changed: passing the ceiling is never silent (0265)
- An `enable` session (and so `memopro run`) checks the process every second and warns once,
  while the program runs, when the ceiling cannot be kept: the pager overran it because the
  paged arrays do not fit even compressed, or memory memopro cannot move passed it.
- `Session.measured()` reports `peak_footprint` and `exceeded_bytes`, from the OS's own peak
  (macOS lifetime maximum footprint, Linux `VmHWM`, Windows peak working set) when it rose
  during the session; `memopro run` adds a `ceiling exceeded` line to its report.
- New `memopro.rt.process_peak_footprint()` (Rust `rt::process_peak_footprint`).

## 0.1.3 (alpha)

### Added: `finetune(batch="auto")` (0262)
- Picks the largest batch (up to `memopro.llm.AUTO_BATCH_MAX` = 8 and the number of pieces)
  whose first-step activation estimate fits next to the largest weight in the budget (on CUDA:
  in the GPU room `stream_model` leaves for activations). `FinetuneResult.batch` says which. The
  default stays `batch=1`, since a batch changes the training trajectory.

### Added: a warning when Apple GPU memory is in use before `stream_model`
- torch reads `PYTORCH_MPS_LOW_WATERMARK_RATIO` only when MPS starts; if more than 4 MiB of
  Apple GPU memory is already held, `stream_model` warns that the setting it makes comes too
  late (activations over 10 MiB may then reserve 1 GiB heaps, which refused batch 4 at 2 GiB in
  E051). No warning when the user set the variable.

### Changed: CI
- The whole matrix runs every Monday with the newest torch, transformers and peft; peft is now
  installed, so the LoRA tests run in CI. The batch test now counts weight uses per step
  instead of bytes re-read, which vary with eviction timing in a model this small.

## 0.1.2 (alpha)

### Changed: crates.io publishing without a stored token
- The release workflow publishes the crate through crates.io Trusted Publishing (GitHub OIDC,
  a short-lived token per release). The 0.1.1 crate upload was refused by crates.io (the stored
  token failed authentication), so crates.io goes from 0.1.0 to 0.1.2; the code of 0.1.1 is in
  0.1.2 unchanged. PyPI has 0.1.1.

### Changed: README
- README (ko/en) reorganized for users: what memopro can do, examples, where it works, ways to
  call it, a tour of the code, and how it works. The PyPI page shows it from this release.

## 0.1.1 (alpha)

### Fixed: lossless generation on x86 CPUs (0243)
- `memopro.rt.torch.generate` hands each verified row to the kernels with the shape and strides
  plain generation uses (a copy instead of a strided view). On x86 CPUs, oneDNN's bf16 GEMM
  rounds differently by row count and by stride (AVX-512 without bf16 instructions), so the
  output could differ from plain greedy generation in the last bit of a logit; on Apple
  silicon it never did. The test's reference now uses `logits_to_keep=1` like plain
  generation.

### Changed: README introduction
- The README (ko/en) opens with the problem memopro solves, what it trades (time for memory,
  never results or the ceiling), a comparison with OS swap and quantization, and when other
  tools are better.

### Added: `finetune(batch=k)` trains k sequences per read of the weights (S2, 0252-0255)
- Each streamed weight is read once per step, so k sequences per step train k times the tokens
  per read. Ordinary mini-batch training: losses differ from `batch=1`, identical across
  budgets. The activation estimate scales with the batch.
- Measured on an 8 GB M1, Qwen2.5-7B 16-bit LoRA, 129 tokens, 2.5 GiB: batch 1 8.4, batch 2
  13.0, batch 4 15.5 tokens/s (1.86x), losses identical between runs and budgets (E051b).

### Changed: re-reads from model files run at the SSD's speed (S1, 0247-0251)
- Reads of original files are aligned to 16 KiB pages. macOS reads an `F_NOCACHE` file at an
  unaligned offset through its page cache, slower and leaving the pages cached, and
  safetensors data starts at any byte; each reader now reads the aligned pages around a piece
  into its own scratch buffer and copies the bytes (same bytes and digests, 16 MiB extra).
- Reads run on their own pool of 4 threads (`MEMOPRO_READ_THREADS` to calibrate other
  devices), and two service threads keep the next buffer's reads going while one finishes.
- Measured on an 8 GB M1, alternating with the previous code in the same machine state:
  memopro's read path 1.74 -> 2.08 GiB/s, Qwen2.5-7B lossless generation at a 1.5 GiB budget
  9.39 -> 7.24 s/token with identical tokens (E050c).

## 0.1.0 (first release, alpha)

### Changed: release texts match the code
- The crates.io README (`crates/memopro/README.md`) has a short example, now compiled and run as
  a doctest; `rt::pager` is listed for Linux and macOS, and `spill` files are said to need the
  user's consent instead of "nothing is written to disk".
- The status reads alpha everywhere: the PyPI classifier `3 - Alpha` (was `2 - Pre-Alpha`) and
  the package docstring (was "skeleton").

### Changed: the goal does not depend on the memory size
- The goal is now any work that needs more memory than the machine has, at any scale; 8-16 GB
  machines stay the first verified target. Constants that assumed a size are listed and scale
  with the machine where measured.
- The macOS pager reserves address space for its regions in proportion to the machine (eight
  times its memory, at least the earlier 64 GiB, at most 2^23 chunks) instead of a fixed
  64 GiB, which refused regions past 64 GiB on large Macs. 8-16 GB machines are unchanged.
- `format_size` shows TiB.
- A runtime test runs the same data-to-budget ratio at 1, 2 and 4 times the size and checks the
  same restores per pass (12 of 16), the ceiling and bit-exact data.

### Changed: the `finetune` budget covers the step on the CPU too; streamed MPS models under `memopro run` (0175)
- On the CPU `memopro.finetune` now holds back 1.5x the estimated activations as well (the CPU
  has no allocator count to measure them, so the estimate stays); budgets that cannot hold the
  largest weight next to it are refused as on MPS.
- `memopro run` keeps its `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.1` for loaded models, but
  `stream_model(device="mps")` now lowers it to 0.01 when `memopro run` (not the user) set it.

### Added: drafts for targets with a larger padded vocabulary (0170)
- `draft_model(name, target=model)` accepts a draft whose vocabulary is smaller only by
  padding rows over the same tokenizer (Qwen2.5: 7B 152,064 rows, 1.5B 151,936) and pads its
  logits with -inf. torch 2.14's MPS `F.pad` changed logits this wide, so the padding uses
  `torch.cat`. Measured: Qwen2.5-7B lossless generation on an 8 GB M1, 8.95 -> 2.37 s/token with
  identical output (E038b).

### Changed: on Apple GPUs the `finetune` budget covers the whole training step (0162-0169)
- `Runtime.hold_back(nbytes)` (Rust and Python) keeps part of a runtime's budget for memory it
  does not own; unpinned buffers are given up to fit the smaller limit.
- `memopro.finetune` on MPS holds back room for the step's activations (estimated, then
  measured each step) and refuses budgets that cannot hold the largest weight next to them.
  Measured at 512 tokens on an 8 GB M1: the process stays within the budget + 139-158 MiB for
  3B and 7B (it was + 542-732 MiB), losses unchanged.
- `stream_model(device="mps")` sets `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.01` unless the user set
  it (torch's MPS allocator otherwise gives activations over 10 MiB a 1 GiB heap); it only takes
  effect before MPS starts.

### Fixed: NaN gradients from large output heads on Apple GPUs (0159)
- torch 2.14's MPS matmul can return NaN when its inner dimension exceeds 2**17 (and is not a
  multiple of 16384). The output head's backward has the vocabulary there (Qwen2.5: 151,936 and
  152,064), which broke 7B LoRA training. On MPS `causal_lm_loss` now runs heads over 2**17 rows
  in slices of 65,536 rows. Streamed and plain gradients are bit-identical again.
- `memopro.finetune`/`memopro.generate` load the tokenizer at the model's revision, so
  pinned downloads work offline.
- Measured: Qwen2.5-7B 16-bit LoRA on an 8 GB M1 at a 1.5 GiB budget, 7.3 tokens/s, identical
  losses across budgets (E036b).

### Changed: weights handed to the Apple GPU stay wrapped until room runs short (G4 E2, 0154, 0157)
- A streamed weight used on MPS keeps its no-copy Metal buffer after use; buffers nobody holds
  are given back together (one MPS event per batch) only when the runtime has less than a
  quarter of its limit free. Fencing each buffer separately committed the GPU's work once per
  layer: with the weights resident, a 1.5B LoRA step went from 4.1 to 3.2 s on an M1. Results
  are unchanged.
- `memopro.finetune(checkpointing=False)` skips layer checkpointing (one pass fewer over the
  streamed weights) at the cost of activation memory and, on Apple GPUs, run-to-run differences.

### Added: one-line fine-tuning and generation (G4 E8, 0149)
- `memopro.finetune(model, texts, budget=...)`: 16-bit LoRA (through PEFT) on a model whose
  weights stream from their files; returns the model, the PEFT adapter (`save_pretrained`),
  losses and timing.
- `memopro.generate(model, prompt, draft=...)`: greedy text, the same as plain generation, faster
  with a resident int4 draft on Apple GPUs.
- `memopro.rt.torch.generate`: assisted generation that returns exactly plain greedy output
  (rows after the prompt are computed one at a time, as plain generation does; 0142).

### Added: faster lossless generation with a resident int4 draft (G4 E4, 0139)
- `memopro.rt.torch.draft_model(name, target=model)`: an int4 copy of a model with the same
  vocabulary, kept on the Apple GPU (torch's int4 kernel), to pass as
  `generate(..., assistant_model=draft)` to a streamed model. Greedy output stays the streamed
  model's own; each pass over the streamed weights can now yield several tokens. The draft's
  size (`memopro_draft_bytes`) is device memory outside the streaming budget.

### Added: 16-bit training on the Apple GPU with weights streamed from their files (G4, 0130-0138)
- `memopro.rt.torch.stream_model(..., device="mps")`: runtime memory is handed to the GPU
  without copying (one no-copy Metal buffer per runtime buffer, views for every use); it is
  given back only after the GPU has finished with it (MPS events at safe points).
- `memopro.rt.torch.enable_checkpointing(model)` (reentrant, so checkpointed layers keep only
  references to streamed weights) and `causal_lm_loss(model, input_ids)`, which never holds the
  full float32 logits; by default a chunk's logits stay under 8 MiB, because on MPS any
  allocation of 10-512 MiB makes torch reserve a 1 GiB heap (0136).
- `StreamedWeights.finish()` waits for the GPU, gives back pins and empties the MPS cache.
- Measured on an 8 GB M1: Qwen2.5-3B bf16 LoRA at 1 GiB and 768 MiB budgets with identical
  losses and the whole process within budget + 250 MiB (E028c).

### Added: runtime phase 3 — C ABI, transparent paging on Linux, streamed loading (0124)
- `crates/memopro-c`: the runtime from C/C++ (`include/memopro.h`, `mp_*`), with status codes,
  a per-thread error message and no panic crossing the boundary.
- `memopro.rt.transparent(budget)` (Linux): NumPy arrays made inside the block are paged by
  userfaultfd within the budget, compressed losslessly in memory when the budget is full;
  `memopro run --transparent BUDGET script.py` applies it to an unchanged script, and
  `--report-json PATH` writes the report. Other systems get a clear `ModeUnavailable`.
- `memopro.load(..., fallback="stream")`: when nothing fits losslessly, stream the stored
  weights from their files on the CPU (`memopro.rt.torch`), with a warning and a report entry.

### Fixed: a race between prefetching and pins
- A pin that made room (compressing outside the lock) could find that the prefetcher had
  already brought its buffer back and panic; it now looks again.

### Changed: prefetching no longer wears away what the runtime keeps (0116-0118)
- On repeated passes that compute more than they read, the prefetcher used to evict buffers
  the runtime was keeping for the next pass, so every pass re-read everything. It now takes
  room only from buffers that were not hits while the kept ones fit in the budget minus the
  prefetch window.
- The learned order remembers the previous buffer too, so a backward pass after a forward pass
  (training) is prefetched in the right direction.
- The prefetch window is the next `lookahead` bytes of use, counting buffers already in memory;
  counting only missing ones let it run far ahead and fill the budget with future buffers
  (0119, 0120).

### Fixed: text files are read as UTF-8 on Windows
- `memopro.toml`, file-cache manifests, spill counters and Hugging Face shard indexes were read
  with the system code page; a non-ASCII path or comment broke them on Windows (found by the
  Windows CI job through the Colab notebook builder).

### Added: `memopro.rt` phase 2: prefetching, re-computation, prediction, PyTorch (0115)
- A background thread learns the order buffers are used in and brings the next ones back while
  you compute (`prefetch=True` by default, `lookahead`); it never evicts anything needed sooner.
- `Runtime.derive(fn, *inputs, dtype=, shape=)`: a buffer computed from others and re-computed
  instead of stored when memory is short, checked against its first result (`IntegrityError`
  if the function is not deterministic).
- `Runtime.predict()`: bytes to re-read and seconds per cycle of a repeating workload under this
  budget, from one recorded cycle.
- `memopro.rt.torch.stream_model(name, budget=)`: a Hugging Face model whose weights stay in
  their safetensors files and are streamed through the runtime on the CPU (no copy, no
  quantization); results equal loading the model normally with aligned weights.
  `saved_weights(model)` lets frozen streamed weights train adapters (LoRA) within the budget.
- Throughput estimates weigh transfers by size (the per-transfer average swung with small
  weights).

### Added: `memopro.rt`, a runtime that keeps large buffers under a hard memory budget (0112)
- Register large arrays from files (`add_file`, `load_npy`) or make them in memory (`alloc`,
  `array`) and use them through zero-copy NumPy views (`Buffer.view()`, `Buffer.apply()`). When
  the budget is full the runtime drops buffers it can re-read from their original file (verified
  by digest, read without the page cache) and compresses the ones it cannot, losslessly; it never
  writes to disk. What the budget cannot hold raises `BudgetExceeded` instead of swapping.
- Buffers used again and again in the same order (repeated passes over more data than fits) are
  kept by their measured reuse period, so the runtime keeps a budget's worth instead of
  re-reading everything each pass as LRU does.
- Rust: `memopro::rt::Runtime` with the same behaviour.

### Changed: training plans measure the CUDA cache instead of assuming it (0103)
- `train_session` returns torch's unused CUDA cache to the driver before it measures the budget
  (the report says how much), and available CUDA memory counts only whole unused cache
  segments: free pieces of segments in use were mostly never reused (1.67 of 1.99 GiB after a
  4-bit load).
- Micro-batches are planned with 1.3x the measured activations per sample (was 1.25): reserved
  memory was 1.27-1.29x on a T4.

### Fixed: review of the budget change (0100)
- Memory a model already holds is not added to the budget a second time when it is already in
  the measurement: `budget_basis="total"` (host) and the host bound of unified memory.
- Under memory pressure (γ) only the part of a budget the model does not hold yet shrinks.
- Held memory includes bitsandbytes scales (`quant_state`, int8 `SCB`), counts memory shared by
  two tensors once, and on CUDA only the first GPU (the one budgets are for).
- `train_session` no longer plans with the host budget when the device budget is 0, and counts
  the optimizer state still to come for SGD with momentum, RMSprop, Lion, Muon and unknown
  optimizers (like Adam), not only for Adam.
- `memopro run` names its own option in the int4 hint (`--quality low`).

### Fixed: findings of the Colab re-measurement (0098, 0099)
- Budgets for a model you already have (`train_session`, `check` on a module, `optimize`) count
  that model once: its memory was already missing from the free memory measured, and planning
  subtracted it again, so `train_session` split batches more than needed (7B QLoRA on a T4:
  micro-batch 1 of 4, 0.88x the speed of standard training). A size or fraction in `budget`
  now bounds the total, model included. On CUDA, memory torch's allocator caches unused counts
  as available to this process.
- `train_session` plans with 1.25x the measured activations per sample (allocator margin; a plan
  without it ran out of memory once) and splits batches evenly (8 + 8, not 15 + 1), also when
  it retries after an out-of-memory error.
- The int4 quality note names the measured cost of the back end in use (bitsandbytes nf4 on
  CUDA: +7.6-8.4% WikiText-2 perplexity; torch int4pack on MPS: +5.7-7.6%).
- When the default quality picks bitsandbytes int8 while int4 would fit, `load` and
  `memopro run` report that `quality="low"` loads int4 (about 2.9x faster decoding on a T4,
  perplexity +7.7% instead of +0.8%). The choice itself is unchanged.

### Fixed: findings of the Colab T4 run (0093, 0094)
- `train_session` plans micro-batches for models with frozen parameters (LoRA, peft) too: when
  torch's MemTracker cannot hook them, one sample is measured with the CUDA allocator; gradients
  and optimizer state are counted for trainable parameters only.
- On CUDA GPUs without bf16 hardware (compute capability below 8, e.g. the T4), `load` prefers
  fp16 over stored bf16 weights (prompts were 3.7-5.4x slower in bf16) and says why;
  `quality="lossless"` keeps bf16. `memopro run` still leaves a model that fits as stored alone.
- bitsandbytes int8 ranks as slower than int4 (it decoded 2.4-3.6x slower on a T4), so
  `quality="low"` picks int4; the default quality still prefers int8 to CPU offload.
- `memopro run` no longer starts γ by default on any platform (on Linux the I/O of loading a
  model raised memory PSI to "warning" and halved budgets); `--elastic` turns it on.

### Changed: γ is experimental, off by default in `memopro run` on macOS (0088, 0089)
- E013a found that the macOS memory pressure level marks pressure (on 87% of the time under
  pressure, never when calm) but not the stalls a user feels (5 of 870 seconds), so shrinking
  budgets at "warning" acts far too often. `memopro run` no longer starts γ on macOS unless
  `--elastic` is given; `--no-elastic` still turns it off anywhere; the report says why.
  `memopro.elastic.enable()` works as before when called explicitly.

### Changed: int4 on Apple GPUs, quality and long prompts (0084, 0085)
- Group size 32 instead of 64: WikiText-2 perplexity rises 5.7% (Qwen2.5-1.5B) and 7.6% (3B)
  over bf16 instead of 9.2% and 21.1%, for 7-8% more weight bytes and 2-4% slower decoding.
  Existing int4 file caches are not reused (a new one is built with `disk_writes="allow"`).
- Long inputs: from 160 rows on, an int4 layer dequantizes its weight to bf16 for that call and
  uses a plain matmul (torch's int4 kernel is linear in the number of rows). A 1024-token prompt
  on Qwen2.5-1.5B takes 8.7 s instead of 29.2 s, with the same output.
- `load` reports int4's measured quality cost next to the configuration it applied.

### Added: PyTorch's 1 GiB MPS heaps (0080, 0081)
- On Apple silicon, PyTorch's MPS allocator reserves a whole 1 GiB heap for any 10-512 MiB
  allocation (a long prompt, full logits) while it sees no memory pressure. Setting
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.1` before torch first uses MPS makes it allocate exact sizes
  once MPS memory in use exceeds 10% of the recommended maximum: Qwen2.5-1.5B/3B int4 on an 8 GB
  M1 use about 0.5 GB instead of 1.5 GB, at the same speed and with the same output.
- `memopro run` restarts with that ratio (together with `MallocLargeCache=0`, one restart) unless
  the user set the variable (kept) or passed `--keep-mps-heap`.
- `doctor` and a file-backed `load` (once per process) explain it when the variable is not set.

### Added: file-backed weights on Apple GPUs (0072)
- `residency="file"` (setting or `load(..., residency="file")`) keeps weights as clean
  file-backed pages seen by torch as MPS tensors without copying: nothing added to the process
  footprint, no swap writes, and the OS drops and rereads them under pressure. Models stored in
  their original format map the safetensors files directly; half precision and int4 use a file
  cache written once (`disk_writes="allow"`), reused afterwards.

### Changed: int4 on Apple GPUs (0069)
- On MPS, `load` quantizes to int4 with torch's own `_weight_int4pack_mm` kernel (torchao's
  group-wise quantization, group 64) instead of bitsandbytes: Qwen2.5-1.5B generates at 14.7
  tokens/s instead of 4.9 (bf16: 11.0). The model is loaded on the CPU (memory-mapped) and
  converted layer by layer, so the half-precision model never sits on the device.

### Added: when nothing fits (0064)
- `BudgetExceeded` from `load` lists settings checked to load the model (lower quality, the OS
  estimate as basis, disk offload, the exact forced budget), with the expected swapping, and
  carries them as `.suggestions`; `check`, `optimize` and `memopro run` show them too.
- `fallback="stored"` (setting, per-call option, `--fallback`): warn and load as stored straight
  to the device instead of refusing; `optimize` then leaves the model as it is.
- `load` and `check` take `budget_basis`, `disk_writes` and `fallback` per call.

### Fixed (0061, 0063)
- `source` hibernation no longer allocates a full copy to verify against the file (piecewise).
- macOS: `doctor` and the hibernate report explain the allocator cache; `memopro run` restarts
  with `MallocLargeCache=0` (`--keep-malloc-cache` to skip).

### Added: budget forms (0059)
- Per pool (device, host and now disk): `"-2GB"` leaves memory free, `"2GB..6GB"` caps and stops
  with `BudgetExceeded` below the minimum, `"6GB!"` forces an exact size above what is measured,
  `{"use": ..., "min": ..., "max": ...}` combines them; `"device=80%,host=-2GB,disk=20GB"` and a
  `[budget]` table in `memopro.toml`. The disk cap applies to disk offload and `spill`.
- `budget_basis`: `"conservative"` (default), `"os"` or `"total"`; `headroom` as a size.
- `memopro.using(**settings)`: settings for one `with` block (per thread and task).
- `memopro doctor --budget --budget-basis`; `--budget-basis` for `check` and `run`.

### Added: v0.2 access layer (0052, 0053)
- `memopro.load(model_id)`: sizes the model from metadata (no download), picks the first
  configuration that fits (as stored, half precision, int8/int4 with bitsandbytes or torchao, CPU
  or disk offload with accelerate) within `quality` ("lossless", "high", "balanced", "low") and
  `prefer` ("speed", "quality", "memory"), and falls back to the next one if loading fails.
- `memopro.check(target)` and `memopro check`: inference and training peak memory from one traced
  step with fake tensors (no allocation), what `load` would choose, and a micro-batch plan.
- `memopro.optimize(model, goal)`: run-time steps only as far as needed.
- `memopro.train_session(model, optimizer)`: exact micro-batching with out-of-memory retry, then
  activation checkpointing, activation offload (CUDA) and mixed precision within `quality`
  (float16 with loss scaling); `max_grad_norm`, `reduction`; optimizer swaps are suggested only.
- census `mode="deep"`: bits the training step needs per category, from the effect on the loss,
  the gradient and one optimizer update; everything restored bit for bit.
- Budget as a fraction (`0.5`, `"50%"`) or per pool; `idle_seconds`; `device=`; `BudgetExceeded`.
- Spill writes on Windows; a Windows CI job on main pushes and manual runs.

### Fixed (0054-0056, found on a Colab T4)
- A failed `load` attempt kept its partly loaded model alive (through the exception kept for the
  report) while the next configuration loaded; `train_session` released caches before the failed
  attempt's tensors were gone.
- `check` underestimated small-batch training by up to 22%: it traced the first step (before any
  optimizer state), kept the model output alive through backward, and fake tensors could not pick
  the foreach optimizer. It now traces a steady-state step and matches real tracking.

### Added: v0.3 (0051, 0052, 0053)
- Memory-pressure signal in the Rust core (macOS level, Linux PSI; `Unsupported` elsewhere).
- `memopro.elastic` (γ): watches pressure, acts only at safe points (notebook cells, training
  steps, loading budgets, `elastic.checkpoint()`).
- `memopro run script.py`: runs a script unchanged with a `from_pretrained` loading policy (only
  when the script chose nothing and the model does not fit as stored), γ and optional census.

### Changed (0044)
- Version 0.1.0-alpha.1 (Cargo) / 0.1.0a1 (PyPI, PEP 440); `memopro.__version__` uses the PEP 440
  form, `memopro.core_version()` the Cargo form.
- Release workflow: tag must match the version; wheels are smoke-tested in a clean environment
  without torch; a manual run builds the Linux wheel only (macOS on request) and never publishes.
- Apple MPS counts as usable only if a tiny allocation works (CI macOS VMs report it available
  but cannot allocate) (0042).
- CI: pull requests on Linux only, macOS once per push to main (0043).

### Fixed (0045, found on a Colab T4)
- `Handle.reclaimed` is now a signed change per pool (+ freed, - added). Mode `host` frees GPU
  memory but adds host RAM; before, the added RAM was reported as 0.
- census counts the cuBLAS/cuBLASLt workspace held in PyTorch's CUDA allocator as "framework
  workspace", so it no longer appears as unattributed memory.

### Fixed (0048, exploratory defect sweep: 40 probes, 16 defects)
- Reading, saving or copying a sleeping object returned or wrote empty tensors
  (`state_dict`, `torch.save`, pickle, `copy.deepcopy`); `load_state_dict`, `.to()`/`.double()`
  failed; `optimizer.step()` on a sleeping model was silently skipped. Guards now wake the object
  first on all these paths.
- Ctrl-C during `hibernate.now()` could leave empty tensors without a handle; it now rolls back.
- Handles kept deleted models alive; the registry is weak and a deleted sleeping object is freed.
- Concurrent calls (forward from several threads, `now()` from several threads) raced.
- Invalid setting types leaked `TypeError`/`ValueError` instead of `ConfigError`.
- `source` now also matches weights that transformers renames on load (e.g. ViT).
- census no longer hides the user's exception if it fails while one is propagating.

### Fixed (0049, torch.compile)
- Calling a compiled model (`torch.compile(m)`, `m.compile()`) while it slept crashed in dynamo;
  once that was avoided, the wake became a graph break after which dynamo kept running the model
  eagerly on every later call. The object is now woken before any compiled frame is entered, so
  the compiled graph is kept (also with `fullgraph=True`). Compiled code memopro cannot see
  (compiling after hibernation, a compiled function that calls the model) still gives correct
  results and warns once.

### Added
- `Handle.discard()` to give up on data that cannot be restored.
- `examples/colab_cuda_check.ipynb`: pre-release check on a real NVIDIA GPU (0044); run 3 adds
  guard, GPT-2 and torch.compile checks (0049).

## Development build (0.0.1)

### Added
- `memopro doctor` / `memopro.doctor()`: memory per pool (device, host, disk) with a conservative
  "available" definition, container (cgroup) limits, the Apple MPS limit, and budgets (0035).
- `memopro.census.record(model, optimizer, mode="fast" | "light")`: bytes per category, lossless
  compressibility, needed bits (light), massive values, sparsity, coverage and advice; callbacks
  for the Hugging Face `Trainer` and Lightning (0037).
- `memopro.hibernate`: methods `source`, `host`, `compress`, `bf16` (explicit), `spill` (consent);
  explicit handles, auto-wake of modules and optimizers, `plan()`, `suggest()`, `status()`,
  `enable(auto=...)`; notebook magics `%hibernate`, `%wake`, `%memopro status` with idle
  suggestions (0039).
- Rust core: `hwinfo` (sysinfo + statvfs), `spill` engine (parallel reads/writes, xxh3-128
  digests, 0600 files, low I/O priority), `codec` (`pack`/`unpack_into` with per-thread state),
  `ledger`; bindings take buffers through the buffer protocol (0038).
- Settings: `memopro.configure()`, `memopro.toml`, `MEMOPRO_*` (0034).

### Fixed (0041)
- Hibernating a tensor whose memory another tensor shares (a view, or a tensor saved by autograd)
  broke the aliasing after waking without any error. Such tensors now stay awake with a reason.
- Hibernating a model between forward and backward made backward fail; parameters now wake
  before their gradients are accumulated.
- Meta tensors leaked a raw torch error; they are skipped, and unexpected errors in a method
  keep only that tensor awake (fail-open). Waking restores every other tensor before reporting.

### Removed
- E008 prototype bindings `codec_compress`, `codec_decompress`, `codec_compress_reuse_size`,
  `codec_spill_to_file` (took `bytes`, RS2 violation). E008 reproduces from commit 9fd9bd3 (0038).
