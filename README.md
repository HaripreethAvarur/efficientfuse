# EfficientFuse

**When a compiler glues GPU operations together, does gluing *everything* save the most energy?**

Usually yes. Sometimes, measurably, no. This repository is how we found out, layer by layer, in real models.

- **Results, case by case:** [results/README.md](results/README.md)
- **Every workload and how to run it:** [docs/WORKLOADS.md](docs/WORKLOADS.md)
- **The full history, including our mistakes:** [docs/VERSION_LOG.md](docs/VERSION_LOG.md)

---

## The question

A layer of a neural network is a chain of small steps: multiply by a weight matrix, add a bias, apply an activation, normalize, add the residual. A GPU can run each step as its own *kernel*: read the input from memory, compute, write the result back. Then the next kernel reads it again.

A compiler such as PyTorch's TorchInductor can **fuse** neighbouring steps into one kernel. The intermediate results stay on the chip instead of making a round trip to memory. Fewer trips mean less time and, usually, less energy. So compilers fuse as much as they can. We call that **full fusion**.

But fusion is a choice, not a law. Between "fuse everything" and "fuse nothing" there are many **partial groupings**: fuse these steps, keep that one apart. Our question:

> For real layers of widely used models, is full fusion always the lowest-energy choice? Or does some partial grouping use less GPU energy, and if so, when?

## Why the answer is not obvious

Fusion is not free. In our setup:

1. **Fusing a matrix multiply changes who computes it.** On its own, a matrix multiply runs in NVIDIA's hand-tuned library (cuBLAS; cuDNN for convolutions). Once you fuse an activation or a residual add into it, the compiler must generate its own kernel instead (a Triton template). That kernel saves a memory round trip, but at some shapes it is slower than the library.
2. **Fusing can mean recomputing.** When a row is too long to fit on the chip, a fused kernel walks it several times. It recomputes the fused steps on every pass, where a split would compute them once and store them.
3. **Energy is not just time.** Energy is power × time. A grouping that runs slightly longer but draws less power can still use less energy.

So the best grouping should depend on the operation and on the size of the input. We set out to measure it rather than guess.

## How we measured

For each layer we pick a few **stages**: natural cut points, such as "attention", "first projection", "activation", "second projection", "residual add". A layer with 5 stages has 16 ways to group them, from one big group (full fusion) to one group per stage (fully **separate**). Everything in between is **partial**.

For every grouping, at every input size, we:

1. compile each group separately with TorchInductor;
2. check that the output matches the original PyTorch model;
3. run it two ways: **ordinary launch** (one kernel launch at a time) and **CUDA Graph replay** (the whole sequence recorded once and replayed, which removes launch overhead);
4. measure runtime and GPU energy (NVML board energy, in windows of at least 3 seconds), five rounds, interleaved so that every candidate sees the same conditions;
5. repeat the entire comparison from scratch as a second, independent pass.

Eager PyTorch, with no compilation at all, is measured alongside as a reference.

### Who wins: the verdict rule

Each candidate's energy is compared with full fusion's **round by round**, as a ratio, because candidates in the same round run back to back and share the GPU's temperature and clock state. From those ratios we compute a median and a 95% bootstrap confidence interval.

A split (partial or separate grouping) is declared the winner only if all of these hold:

- it is the lowest-energy candidate;
- it saves at least 1% energy compared with full fusion;
- the whole 95% interval is below "no saving";
- it is lower in both passes, each taken on its own.

Otherwise full fusion is chosen, and a split that was lowest but not convincingly so is reported as a **tie**.

The rule is applied three times, with a **runtime allowance** of 5%, 10% and 15%: a candidate may be up to that much slower than the fastest one and still be chosen if it uses less energy.

## What we found

### The short version

- **There is no single best way to fuse.** Partial fusion wins some layers, full fusion wins others, and in one layer running every step on its own wins.
- **The input size decides.** In every layer where partial fusion wins at small sizes, full fusion catches up or wins at large sizes.
- **Partial fusion saved 2.6% to 10.3% energy** in eight real-model layers at the 5% allowance, all with confidence intervals that exclude "no saving". DINOv2 adds a ninth at the 10% allowance.
- **Full fusion beat every split by up to 14.2%** where it won.
- **CUDA Graph replay matters even more at small sizes.** It saved up to 82% energy compared with ordinary launch in small cases, and next to nothing in large ones.
- **Compiling at all is the biggest win.** The chosen candidate used 11% to 88% less energy than eager PyTorch.

![Energy of the best split compared with full fusion, for every measured case](results/energy_vs_full.png)

*Each dot is one layer at one input size. Left of zero, a split saves energy; right of zero, full fusion is better. Lines are 95% intervals. The three dots near −95% are the depthwise-convolution layers; read the caveat below before quoting them.*

### Who won, case by case

One row per layer and input size. "Best split vs full fusion" is the energy of the best partial or separate grouping compared with the best full fusion. Negative means the split uses less energy. The verdict shown is at the 5% allowance; it is the same at 10% and 15% except for DINOv2 with one image (explained below).

| Model | Layer | Input size | Winner | Best split vs full fusion | 95% CI low | 95% CI high |
|---|---|---|---|---|---|---|
| GPT-2 | MLP | 32 tokens | Partial fusion | −10.3% | −11.7% | −9.2% |
| GPT-2 | MLP | 256 tokens | Partial fusion | −6.7% | −7.1% | −5.7% |
| GPT-2 | MLP | 1,024 tokens | Full fusion | +5.2% | +4.5% | +6.4% |
| GPT-2 | Transformer block | 256 tokens | Partial fusion | −2.6% | −2.8% | −1.4% |
| GPT-2 | Transformer block | 2,048 tokens | Tie, so full fusion | +0.3% | −1.0% | +0.8% |
| Qwen2.5-0.5B | Decoder layer | 256 tokens | Partial fusion | −4.9% | −5.7% | −4.3% |
| Qwen2.5-0.5B | Decoder layer | 2,048 tokens | Tie, so full fusion | −0.9% | −1.4% | +0.5% |
| Qwen2.5-1.5B | MLP half-layer | 32 tokens | Tie, so full fusion | −0.3% | −1.3% | +0.4% |
| Qwen2.5-1.5B | MLP half-layer | 256 tokens | Tie, so full fusion | −0.8% | −1.8% | −0.2% |
| Qwen2.5-1.5B | MLP half-layer | 1,024 tokens | Separate kernels | −6.8% | −8.4% | −6.5% |
| SmolLM2-1.7B | MLP half-layer | 32 tokens | Tie, so full fusion | −0.8% | −1.8% | +1.8% |
| SmolLM2-1.7B | MLP half-layer | 256 tokens | Partial fusion | −3.3% | −3.7% | −2.5% |
| SmolLM2-1.7B | MLP half-layer | 1,024 tokens | Tie, so full fusion | −0.9% | −3.0% | +1.2% |
| FLAN-T5-small | Feed-forward | 256 tokens | Partial fusion | −5.3% | −5.6% | −3.9% |
| FLAN-T5-small | Feed-forward | 4,096 tokens | Tie, so full fusion | −0.3% | −1.1% | 0.0% |
| Gemma-2 2B | Sampling softmax | 1 row | Partial fusion | −7.9% | −9.5% | −7.5% |
| Gemma-2 2B | Sampling softmax | 8 rows | Partial fusion | −8.7% | −9.2% | −7.0% |
| Gemma-2 2B | Sampling softmax | 32 rows | Full fusion | +12.1% | +10.7% | +13.7% |
| Gemma-2 2B | Sampling softmax | 128 rows | Full fusion | +13.7% | +13.6% | +16.2% |
| ViT-B/16 | Encoder layer | 1 image | Partial fusion | −5.3% | −5.9% | −4.4% |
| ViT-B/16 | Encoder layer | 64 images | Tie, so full fusion | −0.1% | −0.5% | +0.3% |
| CLIP ViT-B/32 | Vision layer | 4 images | Partial fusion | −3.9% | −5.0% | −3.0% |
| CLIP ViT-B/32 | Vision layer | 256 images | Full fusion | +0.1% | −1.0% | +0.3% |
| DINOv2-small | Encoder layer | 1 image | Tie, so full fusion | −0.8% | −1.4% | −0.4% |
| DINOv2-small | Encoder layer | 64 images | Tie, so full fusion | −0.1% | −0.2% | +0.3% |
| ResNet-18 | Basic block | 8 images | Separate kernels | −30.5% | −30.8% | −30.0% |
| ResNet-18 | Basic block | 128 images | Separate kernels | −4.9% | −5.7% | −4.6% |
| ResNet-50 | Bottleneck block | 32 images | Full fusion | +14.2% | +14.0% | +14.9% |
| MobileNetV2 | Inverted residual | 32 images | Partial fusion (caveat) | −95.5% | −95.6% | −95.5% |
| EfficientNet-B0 | MBConv block | 32 images | Partial fusion (caveat) | −94.5% | −94.5% | −94.5% |
| ConvNeXt-T | ConvNeXt block | 32 images | Partial fusion (caveat) | −96.9% | −97.0% | −96.9% |

"Tie, so full fusion" means a split was the lowest, but not by enough to pass the rule. "Full fusion" with a margin near zero (CLIP at 256 images) means full fusion was simply the lowest; no split was better.

### The winning groupings

When partial fusion wins a transformer layer, it is almost always the same shape. In the notation, square brackets are kernels, and `+` joins steps fused into one kernel.

| Model | Input size | Winning grouping |
|---|---|---|
| GPT-2 MLP | 32 tokens | `[c_fc+act][c_proj]` |
| GPT-2 MLP | 256 tokens | `[c_fc+act][c_proj]` |
| GPT-2 block | 256 tokens | `[attn+norm][fc1+act][fc2][residual]` |
| Qwen2.5-0.5B layer | 256 tokens | `[attention+norm+gate_up][down][residual]` |
| SmolLM2-1.7B MLP | 256 tokens | `[norm+gate_up][down][residual]` |
| FLAN-T5-small FFN | 256 tokens | `[norm+gate+act+up][down][residual]` |
| ViT-B/16 layer | 1 image | `[attn+norm][fc1+act][fc2][residual]` |
| CLIP ViT-B/32 layer | 4 images | `[attn+norm+fc1+act][fc2][residual]` |
| Gemma-2 sampling | 1 row | `[softcap+temperature][softmax]` |
| Gemma-2 sampling | 8 rows | `[softcap][temperature+softmax]` |

All ten ran best under CUDA Graph replay.

### Why partial fusion wins: the pattern

Look at the transformer rows above. They all do the same two things:

- **They keep the first projection fused with its activation** (`fc1+act`, `c_fc+act`, `gate_up`). The activation runs on the widest tensor in the layer, so fusing it saves a large memory round trip. A small probe on this GPU showed that this fusion alone saves 2% to 35%.
- **They leave the second projection alone** (`[fc2]`, `[c_proj]`, `[down]`). Alone, it runs in NVIDIA's cuBLAS library. Fusing the cheap residual add into it would force a compiler-generated kernel, and at small sizes that kernel is slower than cuBLAS. The add saves too little to pay for it.

Full fusion cannot have both: it must fuse the second projection. Fully separate cannot have both either: it gives up the first fusion. Only a partial grouping gets the best of each.

At large inputs the generated kernel catches up with cuBLAS, the advantage disappears, and full fusion wins or ties. That is why the winner flips with size.

Gemma-2's sampling step is a different mechanism (number 2 in the list above). Its softmax runs over 256,000 vocabulary entries per row, too long to stay on the chip. For one or eight rows, a split that stores the soft-capped logits once beats a fused kernel that recomputes them on every pass. For 32 rows and more, the GPU has enough parallel work that full fusion wins by 12% to 14%.

### When the allowance changes the answer: DINOv2

For DINOv2 with one image, the verdict depends on how much slowdown you accept.

| Runtime allowance | Winner | Best split vs full fusion | 95% CI low | 95% CI high | Slowdown vs fastest |
|---|---|---|---|---|---|
| 5% | Tie, so full fusion | −0.8% | −1.4% | −0.4% | 0.3% |
| 10% | Partial fusion | −1.8% | −2.8% | −1.1% | 5.6% |
| 15% | Partial fusion | −1.8% | −2.8% | −1.1% | 5.6% |

At 10%, the winner is `[attn+norm][fc1+act][fc2][residual]`. It is about 5% *slower* than full fusion, yet it uses less energy, because it draws less power:

| Pass | Candidate | Runtime | Average power | Energy per run |
|---|---|---|---|---|
| First | Full fusion | 59.8 µs | 193.7 W | 11.58 mJ |
| First | Partial grouping | 63.0 µs | 181.9 W | 11.47 mJ |
| Second | Full fusion | 59.9 µs | 192.9 W | 11.55 mJ |
| Second | Partial grouping | 63.2 µs | 178.9 W | 11.30 mJ |

This is the case where "fastest" and "lowest energy" part ways. It only happens below the GPU's power limit: at large sizes the A40 runs at its 300 W cap, energy becomes power × time at a fixed power, and the fastest candidate is also the cheapest.

### CUDA Graph replay

For the chosen grouping, replay compared with ordinary launch:

| Model | Input size | Replay vs ordinary launch |
|---|---|---|
| Gemma-2 sampling | 1 row | −82.2% |
| FLAN-T5-small FFN | 256 tokens | −81.3% |
| GPT-2 MLP | 32 tokens | −74.6% |
| ResNet-18 block | 8 images | −56.0% |
| CLIP ViT-B/32 layer | 4 images | −55.2% |
| ViT-B/16 layer | 1 image | −54.9% |
| Qwen2.5-0.5B layer | 256 tokens | −46.1% |
| ResNet-50 block | 32 images | −0.9% |
| GPT-2 MLP | 1,024 tokens | −0.3% |
| ViT-B/16 layer | 64 images | −0.2% |

At small sizes the GPU spends much of its time waiting for the CPU to launch the next kernel, and replay removes that wait. At large sizes each kernel runs long enough that launch time does not matter.

### The caveat: depthwise convolutions

MobileNetV2, EfficientNet and ConvNeXt show splits about 95% cheaper than full fusion. The direction is real, but the size is not a fair measure of fusion. These blocks contain a *depthwise* convolution. Under full fusion it must run in the compiler's generic Triton convolution kernel, which handles depthwise convolutions very poorly, about 20 times more expensive than cuDNN. The winning groupings simply keep that convolution on its own. Inductor's normal autotuning would never pick that kernel, so these three should not carry any headline.

### What did not work

- **DINOv2 at the 5% allowance.** A quick screen predicted a 6% saving; the full two-pass run measured 0.8%, below our 1% bar.
- **Screens overstate.** Most wins shrank between the screen and the full run (for example, CLIP from 11.4% to 3.9%). Only the full runs count.
- **The default compiler shows nothing.** Under TorchInductor's default settings, nine cases of six layers all tied within about 1%. Matrix multiplies and attention run in fixed library kernels there, whatever the grouping. Those results are archived in [archive/results_default_compiler/](archive/results_default_compiler/).

## What these results do not say

- **They show that these cases exist, not how common they are.** The stages and input sizes of the fused layers were chosen after a quick screen, to find where a split can win.
- **The compiler setting matters.** All results above use `gemm_backend="fuse_epilogue"`: a matrix multiply or convolution fused with other steps uses a generated Triton kernel, and one standing alone uses cuBLAS or cuDNN. Inductor's max-autotune mode, which benchmarks both, is a stronger baseline that we have not compared against yet.
- **One GPU, one software version.** NVIDIA A40, PyTorch 2.15.0 with CUDA 13.2, bfloat16, inference only, one layer at a time (not whole models).
- **Only GPU board energy.** NVML measures the GPU card. CPU and host energy are not included, and neither is the one-time energy of compiling and autotuning.
- **Not every workload has been run.** 15 of the 27 real-model workloads are measured; the rest are listed as "not run yet" in [results/README.md](results/README.md).

## How we got here

The project took twelve versions, each recorded in [docs/VERSION_LOG.md](docs/VERSION_LOG.md). In brief:

1. **Synthetic chains (v0–v9).** The first measurements used small synthetic chains. Full fusion won almost every time, with one telling exception: a fan-out chain where the fused kernel recomputes its input, and a split used 12% to 30% less energy (v3).
2. **Real models (v10).** We moved to real layers from pretrained models, with stages at module boundaries.
3. **Ties and a real planner (v11).** Under the default compiler, those layers all tied. We replaced the "pick the lowest number" planner with the statistical verdict above, and found the first real wins in Gemma-2, SmolLM2 and Qwen when matrix multiplies are fused.
4. **Finer stages and a screen (v12).** We gave the layers finer stages, so the second projection can stand alone. A quick screen of every grouping at several sizes picked the cases worth a full run, and the full runs gave the results above.

## Run it yourself

### Setup

Requires a whole NVIDIA GPU (we use A40s on Great Lakes) and gcc ≥ 9.

```bash
git clone https://github.com/HaripreethAvarur/efficientfuse.git && cd efficientfuse
conda create -n env_scalable python=3.11 -y && conda activate env_scalable
pip install torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[models,measurement,analysis,test]"
python main.py check baselines    # CPU only: every grouping matches the eager workload
```

Use the same PyTorch version as the rest of the team so results stay comparable. The first `check` of a model group downloads its pretrained weights (about 4 GB for all 24 layers).

### Commands

| Command | What it does |
|---|---|
| `python main.py list` | Workloads by group, their cases, and which are already measured |
| `python main.py check bert_layer` | CPU check: export, list stages, compare every grouping with the original model (also accepts a group, e.g. `vision`) |
| `sbatch run.sh bert_layer` | Measure one workload on a GPU node and update `results/` (activate your environment first) |
| `sbatch run.sh bert_layer --cases b8_s128` | Same, for chosen cases only |
| `python main.py summarize` | Rebuild `results/` tables and plots from saved data (no GPU) |
| `python main.py env` | Record the GPU, driver, and software environment |
| `python scripts/status.py --gpu` | Progress bars, finish estimates and live GPU use for queued runs |
| `sbatch scripts/screen.sh` | Quick one-pass screen of every grouping at several sizes (finds cases worth a full run) |
| `sbatch --account=ACCOUNT scripts/worker.sh` | One worker of a shared queue: claims the next workload in `runs/queue/order.txt` and runs it |

Workloads run one at a time, by name; `run` does not accept groups. `run.sh` is a thin Slurm wrapper around `python main.py run <workload>`; on a GPU node you already hold, run that command directly. After `pip install -e .`, `efficientfuse <command>` works the same as `python main.py <command>`.

Commit `results/` with your change. If the generated files in `results/` conflict in a merge, accept either side and run `python main.py summarize`, which rebuilds them from everyone's raw data.

### Output

| Path | Contents |
|---|---|
| `results/README.md` | Every workload and case: the verdict at 5%, 10% and 15%, and the best split compared with full fusion |
| `results/energy_vs_full.png` | The chart above |
| `results/summary.csv` | Every candidate of every case |
| `results/selections.csv` | Every verdict of every case |
| `results/<workload>/<case>/` | `summary.csv` (both passes), `selection.csv`, `runtime_vs_energy.png`, and the raw evidence in `raw/` |
| `runs/` (not committed) | Full planner output: kernel traces, logs (`runs/<workload>/<case>/run.log`), decision cache, screen output |

### Adding a workload

Each workload is one file in [`src/efficientfuse/workloads/catalog/<group>/`](src/efficientfuse/workloads/catalog/); the file name is the workload name. Copy the closest existing file:

- **A layer of a pretrained model** (e.g. [`language/bert_layer.py`](src/efficientfuse/workloads/catalog/language/bert_layer.py)): load it with `models.huggingface(model_id, "path.to.layer")`, `models.torchvision(...)`, or `models.diffusers(...)`; give its `inputs` per case; and choose `stages`. Stages are either a submodule depth (`stages=1`) or explicit boundaries, `[(name, "submodule.path"), ...]`, where each stage starts at that submodule and runs until the next one starts. Use `"@op"` to start a stage at a top-level operation, e.g. `"@add"` for a residual add. If the layer needs extra arguments (rotary embeddings, `attention_mask=None`), pass them with `call`. Set `gemm_backend="fuse_epilogue"` to use the compiler setting of the results above.
- **A synthetic function** (e.g. [`baselines/w4.py`](src/efficientfuse/workloads/catalog/baselines/w4.py)): write the function and use `matrix_cases(...)`; each operation is a stage.

Then run `python main.py check <name>`. It prints the stages and the number of candidates, and fails if any grouping differs from the original model. Keep it to 4–5 stages: each extra stage doubles the measurement time. Finally, run `sbatch run.sh <name>` and commit the file and `results/`.

Any operation PyTorch can export works, including branches (Q/K/V, gate/up) and fan-out. The limits are 32 groupings (6 stages) per workload and no data-dependent Python control flow.

### Repository layout

```
main.py                     entry point (python main.py <command>)
run.sh                      Slurm wrapper: sbatch run.sh <workload>
scripts/                    screen, shared work queue, progress view
src/efficientfuse/
  cli.py                    commands: list, check, run, summarize, env
  pipeline.py               measurement policy; check, run, and summarize steps
  report.py                 tables, verdicts per allowance, plots (no GPU)
  workloads/catalog/        one file per workload, in group folders
  workloads/models.py       loaders for Hugging Face, torchvision, and diffusers layers
  graph/                    torch.export capture, stages, structural checks
  partition/                enumerate every grouping of the stages; build one module per group
  compiler/, execution/     TorchInductor per group; ordinary launch and CUDA Graph replay
  measurement/              runtime and NVML GPU-energy windows; correctness checks
  planner/                  statistical verdict, fresh validation, decision cache
  config.py, records.py     run settings; measurement record schema
tests/                      unit, integration, gpu
results/                    committed results, rebuilt by the pipeline
docs/                       WORKLOADS.md (workload list), VERSION_LOG.md (history)
archive/                    earlier runs, configs, scripts, and docs (v1–v7), default-compiler results
```

### Tests

```bash
python -m unittest discover -s tests                                   # CPU (needs gcc ≥ 9 loaded)
EFFICIENTFUSE_CHECK_ALL=1 python -m unittest discover -s tests         # also every model layer
EFFICIENTFUSE_RUN_GPU_TESTS=1 EFFICIENTFUSE_EXCLUSIVE_GPU=1 \
  python -m unittest discover -s tests/gpu -t .                        # on a reserved GPU
```
