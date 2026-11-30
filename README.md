# efficientfuse (GreenFuse)

**Question:** when PyTorch compiles a chain of GPU operations, is fusing everything into one kernel always the most energy-efficient choice, or can a partial grouping use less GPU energy?

For each workload and shape, GreenFuse measures **every grouping** of the operations (full fusion, every partial grouping, fully separate), each in **ordinary launch** and **CUDA Graph replay** mode, plus eager PyTorch. Then it picks the **lowest-energy grouping whose runtime is within 5%, 10%, and 15% of the fastest**. Energy is the main metric; runtime, average power, energy-delay product, and kernel count are reported next to it. The 5% winner is checked by a second, fresh run.

**Results:** [results/README.md](results/README.md). **History and findings:** [PROJECT_VERSION_LOG.md](PROJECT_VERSION_LOG.md).

## Setup (once)

Needs a whole NVIDIA GPU (we use A40s on Great Lakes) and gcc ≥ 9.

```bash
git clone https://github.com/HaripreethAvarur/efficientfuse.git && cd efficientfuse
conda create -n env_scalable python=3.11 -y && conda activate env_scalable
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[measurement,analysis,config,test]"
python main.py check          # CPU only: every workload builds and every grouping matches eager PyTorch
```

Everyone should use the same PyTorch version, so numbers can be compared across workloads.

## Run

```bash
python main.py list                        # workloads, default shapes, which are done
sbatch run.sh w4                           # measure w4 on a GPU node (activate your env first)
sbatch run.sh w4 --shapes 8192x8192        # chosen shapes
sbatch run.sh all                          # every workload (several hours)
python main.py summarize                   # rebuild results/ tables and plots from saved data (no GPU)
```

On a GPU node you already hold, `bash run.sh w4` or `python main.py w4` does the same thing. One shape with 9 candidates takes about 15–20 minutes; W6 has 33 candidates per shape and takes about an hour.

Each run writes `results/<workload>/<shape>/` and refreshes the overview in `results/`. Commit `results/` with your change. If two people's `results/README.md` (or the other generated tables) conflict in a merge, accept either version and run `python main.py summarize`, which rebuilds them from everyone's raw data.

## What you get

| File | Contents |
|---|---|
| `results/README.md` | Every workload and shape: the winner at 5/10/15% and its energy relative to full fusion |
| `results/energy_vs_full.png` | The same as a chart: below 1.0 means a split saves energy |
| `results/summary.csv`, `selections.csv` | All candidates and all winners, every workload, in one table each |
| `results/<workload>/<shape>/` | `summary.csv` (both passes), `selection.csv`, `runtime_vs_energy.png`, `raw/` evidence |
| `runs/` (not in git) | Full planner output: kernel traces, logs (`runs/<workload>/<shape>/run.log`), decision cache |

## Add a workload

1. Copy a file in [src/greenfuse/workloads/catalog/](src/greenfuse/workloads/catalog/), e.g. `w4.py` → `w7.py`. The file name is the workload name.
2. Write the function, its inputs as `(m, n) -> {name: shape}` (names must match the function's arguments), default `shapes`, and `why` you expect splitting might win.
3. `python main.py check w7`. If it reports an unsupported operation, add the op to `targets` in [graph/capture.py](src/greenfuse/graph/capture.py) and `SUPPORTED_TARGETS` in [graph/validate.py](src/greenfuse/graph/validate.py).
4. `sbatch run.sh w7`, then commit the catalog file and `results/`.

Workloads must be a chain where each operation uses the previous one, though it may also reuse earlier results (fan-out). The planner tries every cut point, so a chain of k operations has 2^(k−1) groupings. The current limit is 256 (9 operations).

## Code map

```
main.py                         the only entry point; run.sh wraps it for Slurm
src/greenfuse/
  workloads/catalog/            ONE FILE PER WORKLOAD
  pipeline.py                   check / run / summarize: the fixed measurement policy lives here
  report.py                     tables, 5/10/15% selection, plots (no GPU)
  graph/, partition/            capture the op graph, enumerate every grouping
  compiler/, execution/         TorchInductor per group; ordinary launch and CUDA Graph replay
  measurement/                  runtime and NVML GPU-energy windows
  planner/                      selection within the allowance, fresh validation, decision cache
tests/                          python -m unittest discover -s tests   (GPU tests: GREENFUSE_RUN_GPU_TESTS=1)
results/archive/, configs/archive/, scripts/archive/, docs/archive/   earlier runs and tools (v1–v7)
```
