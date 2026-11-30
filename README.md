# EfficientFuse

When PyTorch compiles a chain of GPU operations, is fusing everything into one kernel always the most energy-efficient choice, or can a partial grouping use less GPU energy?

For each workload and shape, EfficientFuse measures **every grouping** of the operations (full fusion, every partial grouping, fully separate), each in **ordinary launch** and **CUDA Graph replay** mode, plus eager PyTorch. It then picks the **lowest-energy grouping whose runtime is within 5%, 10%, and 15% of the fastest**. Energy is the main metric; runtime, average power, energy-delay product, and kernel count are reported alongside. The 5% winner is confirmed by a second, independent measurement run.

- **Results:** [results/README.md](results/README.md)
- **Project history and findings:** [docs/VERSION_LOG.md](docs/VERSION_LOG.md)

## Setup

Requires a whole NVIDIA GPU (we use A40s on Great Lakes) and gcc ≥ 9.

```bash
git clone https://github.com/HaripreethAvarur/efficientfuse.git && cd efficientfuse
conda create -n env_scalable python=3.11 -y && conda activate env_scalable
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[measurement,analysis,test]"
python main.py check        # CPU only: every workload builds and every grouping matches eager PyTorch
```

Use the same PyTorch version as the rest of the team so results stay comparable.

## Usage

| Command | What it does |
|---|---|
| `python main.py list` | Workloads, default shapes, and which are already measured |
| `python main.py check [w4 ...]` | Fast CPU check of one or all workloads |
| `sbatch run.sh w4` | Measure `w4` on a GPU node and update `results/` (activate your env first) |
| `sbatch run.sh w4 --shapes 8192x8192` | Same, at chosen shapes |
| `sbatch run.sh all` | Every workload (several hours) |
| `python main.py summarize` | Rebuild `results/` tables and plots from saved data (no GPU) |
| `python main.py env` | Record the GPU, driver, and software environment |

`run.sh` is a thin Slurm wrapper around `python main.py run ...`; on a GPU node you already hold, run that command directly. A shape with 9 candidates takes about 15 minutes; W6 has 33 candidates per shape and takes about an hour. After `pip install -e .`, `efficientfuse <command>` works the same as `python main.py <command>`.

Commit `results/` with your change. If the generated files in `results/` conflict in a merge, accept either side and run `python main.py summarize`, which rebuilds them from everyone's raw data.

## Output

| Path | Contents |
|---|---|
| `results/README.md` | Every workload and shape: the winner at 5/10/15% and its energy relative to full fusion |
| `results/energy_vs_full.png` | The same as a chart; below 1.0 means a split saves energy |
| `results/summary.csv`, `selections.csv` | All candidates and all winners across workloads |
| `results/<workload>/<shape>/` | `summary.csv` (both passes), `selection.csv`, `runtime_vs_energy.png`, `raw/` evidence |
| `runs/` (not committed) | Full planner output: kernel traces, logs (`runs/<workload>/<shape>/run.log`), decision cache |

## Adding a workload

1. Copy a file in [`src/efficientfuse/workloads/catalog/`](src/efficientfuse/workloads/catalog/), e.g. `w4.py` → `w7.py`. The file name is the workload name.
2. Define the function, its inputs as `(m, n) -> {name: shape}` (keys must match the function's arguments), the default `shapes`, and `why` splitting might beat full fusion.
3. Run `python main.py check w7`. If it reports an unsupported operation, add it to `targets` in [`graph/capture.py`](src/efficientfuse/graph/capture.py) and `SUPPORTED_TARGETS` in [`graph/validate.py`](src/efficientfuse/graph/validate.py).
4. Run `sbatch run.sh w7`, then commit the catalog file and `results/`.

A workload must be a chain in which each operation uses the previous result; it may also reuse earlier results (fan-out). Every cut point is tried, so a chain of k operations has 2^(k−1) groupings; the limit is 256 (9 operations).

## Repository layout

```
main.py                     entry point (python main.py <command>)
run.sh                      Slurm wrapper: sbatch run.sh <workloads>
src/efficientfuse/
  cli.py                    commands: list, check, run, summarize, env
  pipeline.py               measurement policy; check, run, and summarize steps
  report.py                 tables, 5/10/15% selection, plots (no GPU)
  workloads/catalog/        one file per workload
  graph/, partition/        capture the operation graph; enumerate every grouping
  compiler/, execution/     TorchInductor per group; ordinary launch and CUDA Graph replay
  measurement/              runtime and NVML GPU-energy windows
  planner/                  selection, fresh validation, decision cache
  config.py, records.py     run settings; measurement record schema
tests/                      unit, integration, gpu
results/                    committed results, rebuilt by the pipeline
docs/VERSION_LOG.md         what changed in each version and why
archive/                    earlier runs, configs, scripts, and docs (v1–v7)
```

## Tests

```bash
python -m unittest discover -s tests                                   # CPU (needs gcc ≥ 9 loaded)
EFFICIENTFUSE_RUN_GPU_TESTS=1 EFFICIENTFUSE_EXCLUSIVE_GPU=1 \
  python -m unittest discover -s tests/gpu -t .                        # on a reserved GPU
```
