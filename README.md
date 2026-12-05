# EfficientFuse

When PyTorch compiles a chain of GPU operations, is fusing everything into one kernel always the most energy-efficient choice, or can a partial grouping use less GPU energy?

EfficientFuse answers this for 24 layers taken from widely used pretrained models (BERT, Llama-family LLMs, GPT-2, T5, ViT, DINOv2, CLIP, ResNet, MobileNetV2, EfficientNet, ConvNeXt, Whisper, DDPM, Stable Diffusion's VAE); 6 synthetic baselines serve as pipeline tests. For each workload and input size it measures **every grouping** of the layer's stages (full fusion, every partial grouping, fully separate), each in **ordinary launch** and **CUDA Graph replay** mode, plus eager PyTorch. It then picks the **lowest-energy grouping whose runtime is within 5%, 10%, and 15% of the fastest**. Energy is the main metric; runtime, average power, energy-delay product, and kernel count are reported alongside. The 5% winner is confirmed by a second, independent measurement run.

- **Workload list (pick one and run it):** [docs/WORKLOADS.md](docs/WORKLOADS.md)
- **Results:** [results/README.md](results/README.md)
- **Project history and findings:** [docs/VERSION_LOG.md](docs/VERSION_LOG.md)

## Setup

Requires a whole NVIDIA GPU (we use A40s on Great Lakes) and gcc ≥ 9.

```bash
git clone https://github.com/HaripreethAvarur/efficientfuse.git && cd efficientfuse
conda create -n env_scalable python=3.11 -y && conda activate env_scalable
pip install torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[models,measurement,analysis,test]"
python main.py check baselines    # CPU only: every grouping matches the eager workload
```

Use the same PyTorch version as the rest of the team so results stay comparable. The first `check` of a model group downloads its pretrained weights (about 4 GB for all 24 layers).

## Usage

| Command | What it does |
|---|---|
| `python main.py list` | Workloads by group, their cases, and which are already measured |
| `python main.py check bert_layer` | CPU check: export, list stages, compare every grouping with the original model (also accepts a group, e.g. `vision`) |
| `sbatch run.sh bert_layer` | Measure one workload on a GPU node and update `results/` (activate your env first) |
| `sbatch run.sh bert_layer --cases b8_s128` | Same, for chosen cases only |
| `python main.py summarize` | Rebuild `results/` tables and plots from saved data (no GPU) |
| `python main.py env` | Record the GPU, driver, and software environment |

Workloads are run one at a time, by name; `run` does not accept groups. `run.sh` is a thin Slurm wrapper around `python main.py run <workload>`; on a GPU node you already hold, run that command directly. After `pip install -e .`, `efficientfuse <command>` works the same as `python main.py <command>`.

Commit `results/` with your change. If the generated files in `results/` conflict in a merge, accept either side and run `python main.py summarize`, which rebuilds them from everyone's raw data.

## Output

| Path | Contents |
|---|---|
| `results/README.md` | Every workload and case: the winner at 5/10/15% and its energy relative to full fusion |
| `results/energy_vs_full.png` | The same as a chart; left of 1.0 means a split saves energy |
| `results/summary.csv`, `selections.csv` | All candidates and all winners across workloads |
| `results/<workload>/<case>/` | `summary.csv` (both passes), `selection.csv`, `runtime_vs_energy.png`, `raw/` evidence |
| `runs/` (not committed) | Full planner output: kernel traces, logs (`runs/<workload>/<case>/run.log`), decision cache |

## Adding a workload

Each workload is one file in [`src/efficientfuse/workloads/catalog/<group>/`](src/efficientfuse/workloads/catalog/); the file name is the workload name. Copy the closest existing file:

- **A layer of a pretrained model** (e.g. [`language/bert_layer.py`](src/efficientfuse/workloads/catalog/language/bert_layer.py)): load it with `models.huggingface(model_id, "path.to.layer")`, `models.torchvision(...)`, or `models.diffusers(...)`; give its `inputs` per case; and choose `stages`. Stages are either a submodule depth (`stages=1`) or explicit boundaries, `[(name, "submodule.path"), ...]`, where each stage starts at that submodule and runs until the next one starts. Use `"@op"` to start a stage at a top-level operation, e.g. `"@scaled_dot_product_attention"`. If the layer needs extra arguments (rotary embeddings, `attention_mask=None`), pass them with `call`.
- **A synthetic function** (e.g. [`baselines/w4.py`](src/efficientfuse/workloads/catalog/baselines/w4.py)): write the function and use `matrix_cases(...)`; each operation is a stage.

Then run `python main.py check <name>`. It prints the stages and the number of candidates, and fails if any grouping differs from the original model. Keep it to 4–5 stages: each extra stage doubles the measurement time. Finally, `sbatch run.sh <name>` and commit the file and `results/`.

Any operation PyTorch can export works, including branches (Q/K/V, gate/up) and fan-out. The limits are 32 groupings (6 stages) per workload and no data-dependent Python control flow.

## Repository layout

```
main.py                     entry point (python main.py <command>)
run.sh                      Slurm wrapper: sbatch run.sh <workload>
src/efficientfuse/
  cli.py                    commands: list, check, run, summarize, env
  pipeline.py               measurement policy; check, run, and summarize steps
  report.py                 tables, 5/10/15% selection, plots (no GPU)
  workloads/catalog/        one file per workload, in group folders
  workloads/models.py       loaders for Hugging Face, torchvision, and diffusers layers
  graph/                    torch.export capture, stages, structural checks
  partition/                enumerate every grouping of the stages; build one module per group
  compiler/, execution/     TorchInductor per group; ordinary launch and CUDA Graph replay
  measurement/              runtime and NVML GPU-energy windows; correctness checks
  planner/                  selection, fresh validation, decision cache
  config.py, records.py     run settings; measurement record schema
tests/                      unit, integration, gpu
results/                    committed results, rebuilt by the pipeline
docs/                       WORKLOADS.md (workload list), VERSION_LOG.md (history)
archive/                    earlier runs, configs, scripts, and docs (v1–v7)
```

## Tests

```bash
python -m unittest discover -s tests                                   # CPU (needs gcc ≥ 9 loaded)
EFFICIENTFUSE_CHECK_ALL=1 python -m unittest discover -s tests         # also every model layer
EFFICIENTFUSE_RUN_GPU_TESTS=1 EFFICIENTFUSE_EXCLUSIVE_GPU=1 \
  python -m unittest discover -s tests/gpu -t .                        # on a reserved GPU
```

## Quick start from the command line

Install from a checkout with a CUDA-enabled PyTorch environment. The catalog
extra installs the model loaders and NVML bindings. Model checkpoints are
downloaded into the usual Hugging Face or PyTorch caches on first use.

```bash
python -m pip install '.[catalog]'
efficientfuse list
efficientfuse prepare --workload qwen25_layer --case t256 --exclusive-gpu
efficientfuse prepare --workload bert_layer --case b8_s128 --exclusive-gpu
efficientfuse prepare --workload qwen25_layer --case t256 --exclusive-gpu --cache-only
```

The installed command works from any directory. Reserve a physical GPU for the
entire command and expose it as CUDA device 0. The first run compares the
catalog's planner candidates with all four native stock modes, validates the
choice, and runs one inference on the named example inputs. The cache location
is printed and defaults to `$XDG_CACHE_HOME/efficientfuse/decisions` or
`~/.cache/efficientfuse/decisions`. Set `--cache-dir PATH` to use a different
location. Cache-only mode rebuilds the saved route for a matching specialization
and exits with a nonzero status on a miss. Keep the workload, case, software,
compiler configuration, and physical GPU the same to reuse a decision.

## Calibrate once, deploy in a fresh process

Use `efficientfuse.prepare` with a PyTorch inference module and a flat dictionary of
named CUDA tensors. The caller owns the exclusive physical GPU allocation.

```python
from efficientfuse import prepare

with prepare(model.eval(), {"x": example}, cache_dir="decisions", exclusive_gpu=True) as executor:
    output = executor.run({"x": new_batch})
    print(executor.cache_status, executor.selected_groups, executor.execution_mode)
```

Run the same setup in a fresh Python process to reuse a validated decision. On a miss,
the planner measures ordinary launch and whole-plan CUDA Graph replay, uses the 5%
runtime allowance and independently repeats validation. On a hit, it exports the graph
to verify its identity, then reconstructs just the saved candidate. The decision and
its validation evidence are JSON. Compiled callables, device buffers and CUDA Graphs
are rebuilt in the serving process. Keep the returned executor alive to reuse those
objects across calls. `candidates_prepared` counts the deployment reconstruction.
On a miss the separate `calibration` field contains the search and validation evidence.

`search_budget` caps the number of groupings (two execution modes each) and always
includes whole. For an unregistered module the existing exporter forms a stage at each
non-shape operation and attaches shape-only operations to neighboring stages. The
planner samples evenly spaced single cuts between stages within the budget. The
partition builder carries every value used downstream across a cut, including fan-out
and residual edges. Pass `workload="gemma2_sampling"` or another catalog name to
retain its stage definitions and compiler/tolerance defaults. Catalog cases enumerate
all groupings when they fit the budget and use the same bounded rule otherwise.
The existing catalog loader can supply adapters when a registered workload needs one.

The cache identity includes the exported graph, tensor bytes and layouts of its
captured constants and weights, input names, shapes, strides, dtypes and device,
GPU UUID, software versions, compiler options, and planner policy. Input values
can vary within a signature. Prepare again after changing model state or inputs'
signature. Use `calibrate_on_miss=False` for a deployment that should only load a
previously validated decision. `PreparationError` exposes cache misses, invalid
evidence and inconclusive calibration through `status`, `reason`, and `evidence`.
Unsupported capture includes the underlying export error.

The fixed inference contract requires an eval-mode module, a deterministic exportable
graph, named contiguous ordinary tensors on one NVIDIA CUDA device, and one tensor
output for custom modules. Nested inputs, dynamic shapes, training, state mutation,
autocast and concurrent/cross-stream execution are outside this contract. Keep weights
and buffers unchanged while an executor is live. Replay output storage is borrowed
until the next call or close. Clone outputs that need to outlive it.
