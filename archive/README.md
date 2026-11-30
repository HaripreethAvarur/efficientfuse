# Archive

Earlier runs and tools from versions v1–v7, before the single `main.py` pipeline existed (see [docs/VERSION_LOG.md](../docs/VERSION_LOG.md)). Kept for reference and not maintained: the scripts and configs here use the old `greenfuse` package name and paths, so they no longer run as-is.

| Folder | Contents |
|---|---|
| `results/haripreeth/` | W1 Experiments 1–2, W1 all groupings at four shapes, the sin/tanh fan-out screen (PyTorch 2.15.0+cu132) |
| `results/bhargav/` | W1–W6, exp3–exp14 (PyTorch 2.10.0+cu128) |
| `configs/` | YAML experiment configs used by the old `greenfuse calibrate` command |
| `scripts/` | One-off analysis, export, profiling, and Slurm scripts |
| `docs/SETUP.md` | The earlier long-form setup guide |

Don't pool absolute numbers across the two results folders: they used different PyTorch versions.
