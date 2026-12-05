# EnergyFuse Architecture: Calibrate Once, Reuse an Inference Plan

EnergyFuse prepares a fixed-shape PyTorch inference workload for one GPU. It does three things:

1. **Searches** how the model's stages should be grouped into compiled kernels: full fusion, partial splits, or fully separate. Each grouping runs either as ordinary kernel launches or as one CUDA Graph replay. Optionally, the search also includes the stock `torch.compile` modes.
2. **Measures** each option's runtime and GPU energy under strict conditions, and selects the lowest-energy option that is within 5% of the fastest.
3. **Caches** that decision with its raw evidence, so later processes rebuild the chosen plan directly, without measuring again.

This document follows one request from entry to steady-state serving. It describes the system by its components and processes.

---

## Contents

1. [Overview](#1-overview)
2. [Components](#2-components)
3. [Phase 1: Entry and preflight](#3-phase-1-entry-and-preflight)
4. [Phase 2: Capture and identify](#4-phase-2-capture-and-identify)
5. [Phase 3: Check the decision cache](#5-phase-3-check-the-decision-cache)
6. [Phase 4: Calibration](#6-phase-4-calibration-on-a-cache-miss)
7. [Phase 5: Selection and validation](#7-phase-5-selection-and-validation)
8. [Phase 6: Deployment](#8-phase-6-deployment)
9. [What persists across processes](#9-what-persists-across-processes)
10. [How a run can stop](#10-how-a-run-can-stop)
11. [Design principles](#11-design-principles)

---

## 1. Overview

```mermaid
flowchart TD
    A1[Catalog workload<br/>command line] --> B[Preflight gate]
    A2[Custom model<br/>programmatic] --> B
    B --> C[Graph capture and staging]
    C --> D[Search-space generation]
    D --> E[Specialization identity]
    E --> F{Decision cache}
    F -- hit --> J[Executor preparation]
    F -- invalid --> X[Stop with evidence]
    F -- "miss, cache-only" --> X
    F -- miss --> G[Calibration engine<br/>build, verify, measure every candidate]
    G --> H[Shortlist<br/>5% runtime allowance, lowest energy]
    H --> I[Fresh validation<br/>re-measure everything]
    I -- qualified --> S[Store decision and evidence]
    I -- not qualified --> X
    S --> J
    J --> K[Serve matching requests]
```

The work splits into six phases:

| Phase | When it runs | Purpose |
|---|---|---|
| 1. Entry and preflight | Every time | Reject anything that cannot be compiled or measured reliably |
| 2. Capture and identify | Every time | Turn the model into a staged graph and compute one key for the whole configuration |
| 3. Decision cache | Every time | Reuse a validated decision if one exists |
| 4. Calibration | Cache miss only | Build, verify and measure every candidate |
| 5. Selection and validation | Cache miss only | Pick finalists, measure again from scratch, decide what deploys |
| 6. Deployment | Every time | Rebuild the chosen plan as a live executor and serve requests |

**Running example.** A GPT-2 MLP layer (up-projection → activation → down-projection) at a decode input size. It has 3 stages, 4 groupings, 2 execution modes and 4 stock modes, so **12 candidates**. The example measurements quoted below come from a published A40 run.

---

## 2. Components

| Component | Responsibility |
|---|---|
| **Entry points** | A command-line path for catalog workloads and a programmatic path for custom models. Both feed one preparation workflow |
| **Preflight gate** | Validates the model, inputs, GPU reservation and energy counter before any work starts |
| **Graph capture and staging** | Exports the model into one flat graph of basic tensor operations, divided into stages |
| **Search-space generation** | Lists stage groupings, execution modes and (optionally) stock compiler modes |
| **Specialization identity** | Builds one key from the model, inputs, GPU, software, policy and EnergyFuse's own code |
| **Decision cache** | Stores validated decisions with their raw evidence. Re-checks a decision from that evidence on every read |
| **Calibration engine** | For every trial, builds a candidate from scratch, verifies it, sizes its window and measures it |
| **Selection and validation** | Checks the evidence, freezes finalists, measures again from scratch and applies the deployment rule |
| **Deployment** | Rebuilds the chosen route, verifies it again and serves requests |

---

## 3. Phase 1: Entry and preflight

### 3.1 Two entry points, one workflow

**Catalog workload (command line).** The user names a workload and a case. The catalog supplies:
- the pretrained layer;
- input shapes and dtypes;
- stage boundaries;
- the compiler policy and correctness tolerances.

Inputs are generated from a fixed seed, so every process sees identical values. This path always:
- compares against the four stock `torch.compile` modes;
- tries every grouping (up to 32);
- screens with 3 rounds.

**Custom model (programmatic).** The user passes an eval-mode model and a dictionary of named example tensors. By default:
- only EnergyFuse routes are compared (stock modes are opt-in);
- the search budget is 4 groupings;
- screening uses 5 rounds.

### 3.2 Preflight gate

| Check | Rule |
|---|---|
| Model | No part of the model is in training mode |
| Inputs | A flat set of named tensors. Each is a plain dense tensor (fp32, bf16, fp16 or int64), contiguous, non-empty, without gradients, and all are on one CUDA GPU |
| GPU reservation | The caller declares an exclusive GPU |
| Energy qualification | The GPU energy counter is readable; it refers to the same physical GPU that PyTorch uses; GPU sharing (MPS) is off; **no other process is on the GPU** |

The inputs' shape, memory layout, dtype and device become the **input contract**. Every later request must match it exactly.

### 3.3 Settings

| Setting | Taken from, in priority order |
|---|---|
| Compiler policy | User setting → catalog setting → PyTorch default |
| Correctness tolerances | User setting → catalog setting → built-in default |
| Graph input refresh | Catalog cases skip re-copying inputs that have not changed; custom models copy on every call |

Eager PyTorch is the **correctness reference** only. It is never a measured competitor in this workflow.

---

## 4. Phase 2: Capture and identify

### 4.1 Graph capture

1. **Wrap.** The model is wrapped so it takes named inputs and returns **exactly one tensor**.
2. **Export.** The model is exported at the exact input shapes and lowered to basic tensor operations (matrix multiply, add, tanh, …). In-place operations are rewritten as pure ones.
3. **Rebuild.** The export is rebuilt as a self-contained graph:
   - inputs keep their names;
   - weights and constants become fixed attributes of the graph;
   - shape assertions are removed;
   - a model that updates its own state, or has more than one output, is rejected.

### 4.2 Staging

Every operation is assigned to a **stage**, the unit that can be fused with its neighbours or split from them.

| Source | How stages are formed |
|---|---|
| Custom model | One stage per operation |
| Catalog model | One stage per sub-module, or explicitly declared stage starts (e.g. up-projection, activation, down-projection) |

Shape-only operations (view, transpose, reshape) never start a stage; they join the stage before them.

A structural check confirms that operations are in dependency order and that the stages cover every operation, in order, with no gaps.

### 4.3 Search space

**Groupings.** Every boundary between neighbouring stages is either *cut* or *not cut*. S stages give 2^(S−1) groupings, from full fusion to fully separate.
- **Catalog workloads within the budget:** every grouping is tried.
- **Otherwise, including all custom models:** the whole graph, plus a few **single cuts at evenly spaced stage boundaries**.

**Execution modes.** Each grouping runs in two ways:
- **Ordinary launch:** the compiled groups are called one after another.
- **Whole-plan CUDA Graph replay:** all groups are recorded once and replayed as a single unit.

**Stock routes** (when enabled): `torch.compile` on the whole model in `default`, `reduce-overhead`, `max-autotune` and `max-autotune-no-cudagraphs`. The exact option set of each mode is recorded.

**Example.** 4 groupings × 2 modes + 4 stock modes = **12 candidates**.

### 4.4 Specialization identity

One key is computed as a hash of everything the decision depends on:

| Part of the key | Contents |
|---|---|
| Model | Graph structure, and a hash of the actual **weight values** |
| Inputs | The input contract |
| Candidates | The full list of groupings, modes and stock routes |
| GPU | Physical GPU ID, PCI slot, driver, power limit, clock settings |
| Software | Python, PyTorch and CUDA versions; full compiler configuration; numeric settings (TF32, determinism); thread count; GPU-related environment variables |
| Policy | 5% runtime allowance, round counts, selection rule |
| EnergyFuse itself | A hash of its own source code, so any code change starts fresh |

A change in any one of these produces a different key, and therefore a new calibration.

---

## 5. Phase 3: Check the decision cache

A stored decision is **re-proven on every read**:

1. The decision record's checksum matches, and its stored identity equals the current one exactly.
2. The raw measurement evidence it points to still exists and **re-hashes to the recorded digest**.
3. **The selection is re-run from the raw measurements** and must reproduce the stored winner.

| Result | Next step |
|---|---|
| **Hit** | Go straight to deployment (Phase 6) |
| **Miss** | Calibrate (Phase 4), or stop if cache-only mode is on |
| **Invalid** (anything altered or inconsistent) | **Always stop.** A broken decision is never silently replaced |

---

## 6. Phase 4: Calibration (on a cache miss)

### 6.1 Measurement schedule

- **All timing windows run first, then all energy windows.**
- Each pass has several rounds. Within each round, candidates run in a **shuffled, reproducible order**, so no candidate is always first or last.
- **Example:** 12 candidates × 3 rounds × 2 passes = **72 screening windows**.

### 6.2 One trial

Every trial **builds the candidate from scratch and tears it down afterwards**, so no trial inherits GPU state from another. Stock routes are the one exception: during calibration each is compiled once and reused.

#### Step 1: Partition building
- The graph is split into one sub-graph per group.
- A group's inputs are every value it reads from the model inputs or from earlier groups, including residuals and biases.
- A group outputs **every value a later group needs**. This can be several tensors when one value is used in several places.

#### Step 2: Compilation
- Each group is compiled **separately** with TorchInductor, as one full graph with fixed shapes.
- Compiler errors are never suppressed.
- PyTorch's own CUDA Graphs are turned off, so CUDA Graph use is controlled explicitly by the execution mode.
- **Epilogue-fusion policy.** A group that contains a matrix multiply or convolution **together with other compute** is autotuned: Inductor benchmarks the vendor library kernel (cuBLAS or cuDNN) against Triton templates that can fuse the neighbouring operations into it. A group with only one operation keeps the default settings.
- Each group is compiled on first use, by running it once on real inputs. Its outputs feed the next group.

#### Step 3: Executor construction

**Launch executor**
- Checks the input contract on every call, then runs the groups in order.
- 3 warmup calls.

**Graph executor**
1. Copies the inputs into GPU buffers it owns, at fixed addresses.
2. Runs 3 warmup calls on a side stream.
3. Records **the whole multi-group plan as one CUDA Graph**.

On every call it copies new inputs into its buffers, replays the graph, and returns the same output buffer each time. If the caller passes the very same unmodified tensors again, the copy is skipped.

#### Step 4: Correctness verification (against eager PyTorch)
- Runs on two input sets: the **original** inputs and **changed** inputs (each value replaced by −x + 0.25, or +1 for integers). The changed set catches plans that replay stale inputs.
- The reference runs on separate copies of the inputs.
- Output shape, dtype and finiteness must match.
- **fp32** is compared element by element. **bf16 and fp16** are compared by relative L2 error, because fused kernels round once while eager rounds after every operation.
- The inputs must be **unchanged** after the call.

#### Step 5: Execution-mode verification
- One call is profiled.
- Graph mode must actually launch a CUDA Graph. Launch mode must launch kernels individually, and never a graph.
- Kernels must run on the intended GPU and inside the profiled call.
- Kernel counts are recorded. **Example:** full fusion 2 kernels, a partial split 3, fully separate 4, eager 11.

Only a candidate that passes **both** verifications is cleared for measurement.

#### Step 6: Warmup
3 more calls.

#### Step 7: Window sizing (pilot)
- Start with 16 calls and grow until one batch takes **at least 3.75 s** (1.25 × the 3 s minimum).
- At most 12 attempts.
- The resulting call count is then fixed for that candidate for the rest of the run. **Example:** about 139,000 calls per window.

#### Step 8: Measurement window

**Timing**
1. Synchronize the GPU and start the clock.
2. Run the fixed number of calls.
3. Synchronize and stop the clock.

GPU state is recorded before and after. If another process appeared, the window is invalid.

**Energy**
1. Confirm the GPU is still exclusively reserved.
2. Synchronize and read the GPU's cumulative energy counter.
3. Run the fixed number of calls.
4. Synchronize and read the counter again.
5. Confirm exclusivity again.

Energy per call = counter difference ÷ number of calls. No idle power is subtracted. **Example:** 3.9 s, 838 J, about 214 W, about 6 mJ per call.

**Windows shorter than 3 s are invalid.** When stock modes are included, a short window is retried up to 3 times, doubling the call count each time.

#### Step 9: Teardown and checkpoint
The CUDA Graph and buffers are released, the trial's full evidence is recorded, and progress is saved after **every** trial.

### 6.3 Eligibility

A candidate counts only if all of these hold:
- **every round** has a valid timing window and a valid energy window;
- there was **no failure at any step**;
- every build passed both verifications.

Candidates are summarized by median, range and spread, with no outliers removed.

**If any candidate is ineligible, the whole calibration is marked incomplete.** No decision is made from partial data.

---

## 7. Phase 5: Selection and validation

### 7.1 Evidence integrity

Before any numbers are compared, the measurements must prove that:
- they come from one physical GPU, identified the same way by PyTorch, the energy counter and the environment report;
- that GPU was exclusively reserved;
- they used the declared configuration and the exact candidate list;
- every candidate's records show the declared compiler policy, the correctness tolerances, and a verified execution mode.

### 7.2 Shortlist: freezing the finalists

1. Find the **fastest median runtime**.
2. Keep every candidate within **5%** of it.
3. Among those, freeze **two finalists**:
   - the lowest-median-energy **EnergyFuse route**;
   - the lowest-median-energy **stock route**.

### 7.3 Fresh validation

1. The GPU environment is re-checked. If clocks, power limit, driver or running processes changed, no decision is made.
2. **All** candidates are measured again from scratch, with **10 rounds** and a new shuffle order. **Example:** 240 windows.
3. Validation must be genuinely fresh: a new run, the same configuration and GPU, and every validation window starting after screening finished.

### 7.4 Deployment rule

The 5% allowance is re-applied to the fresh measurements:

| Fresh result | What deploys |
|---|---|
| Both finalists still within 5% | Decided by the **paired energy test** below |
| Only the stock finalist within 5% | Stock route |
| Only the EnergyFuse finalist within 5%, and no stock route qualifies | EnergyFuse route |
| EnergyFuse finalist qualifies, but a *different* stock route also does | No decision |
| Neither finalist within 5% | No decision |

**Paired energy test**
1. For each of the 10 rounds, compute the energy saving of the EnergyFuse finalist against the stock finalist.
2. Drop the highest and the lowest of the 10 savings.
3. Read the range of the remaining eight:
   - entirely above zero → **EnergyFuse deploys**;
   - entirely below zero → **stock deploys**;
   - **overlapping zero → stock deploys.** EnergyFuse has to win clearly.

**Planner-only mode** (stock routes not included) has a single finalist. The fresh pass must select **the same winner**.

### 7.5 Outcomes

- **Qualified.** The evidence is re-validated once more. The cache then stores:
  - both raw measurement sets, under content hashes;
  - a decision record: key, full identity, chosen route, validation result and timestamp.

  Every write is atomic.
- **Not qualified.** The outcome, reason and all evidence are recorded. Nothing is cached, and the caller receives an explicit error.
- **Either way,** the calibration's own time and GPU energy are recorded.

---

## 8. Phase 6: Deployment

### 8.1 Executor preparation

1. The decision is **always read back from the cache**, even immediately after calibrating. New decisions and cache hits follow the same path.
2. The GPU environment is confirmed again.
3. The chosen route is **rebuilt from scratch**:
   - **EnergyFuse route:** partition, compile, warm up, and capture a fresh CUDA Graph if the route uses one.
   - **Stock route:** `torch.compile` in the chosen mode.

   Recompilation is fast when PyTorch's compiler cache already holds the generated code.
4. The rebuilt executor must pass **correctness and execution-mode verification** again before it is handed out.
5. Live executors are tracked per decision, thread and CUDA stream. A repeat request in the same process reuses the executor already built.

The caller receives:
- the selected route;
- its stage grouping;
- its execution mode;
- whether this was a cache hit or a new calibration.

### 8.2 Serving requests

| Rule | Detail |
|---|---|
| Same signature | New values are fine. Names, shapes, layout, dtype and device must match the input contract; anything else requires preparing again |
| Single caller | Calls must come from the same thread and CUDA stream that prepared the executor |
| Steady state | No cache lookups and no disk access, only the executor |
| Borrowed output | In graph mode the output buffer is overwritten by the next call. Copy it to keep it |
| Stock graph modes | Each call is marked as a new step, as PyTorch requires |
| Shutdown | Closing releases the CUDA Graph, buffers and compiled code |

---

## 9. What persists across processes

| Persists on disk | Rebuilt in every process |
|---|---|
| **Decision cache:** chosen route, full identity, validation result | **Live executor:** compiled groups, buffers, CUDA Graph |
| **Evidence store:** raw screening and validation measurements | |
| **Calibration records:** per-trial results, profiler traces, calibration cost | |
| **PyTorch's compiler cache:** generated kernels, managed by PyTorch | |

A new process recomputes the key and gets a **hit**, which is re-proven from the stored evidence. It then rebuilds only the executor, with **no measurement**.

---

## 10. How a run can stop

| Stage | Outcome | Typical cause |
|---|---|---|
| Preflight | Rejected | Training mode, invalid inputs, no exclusive GPU, energy counter unusable, another process on the GPU |
| Capture | Unsupported | Export fails, more than one output, the model updates its own state |
| Cache check | Invalid | Decision or evidence changed, or the re-check disagrees |
| Cache check | Miss in cache-only mode | No decision exists; exit with an error |
| Screening | Incomplete | Any candidate fails to compile, gives wrong output, cannot verify its execution mode, or produces short windows |
| Validation | Incomplete or inconclusive | GPU environment changed, finalists no longer qualify, or validation was not fresh |
| Deployment | Failed | The rebuilt route fails correctness or execution-mode verification |

Every stop returns a status, a reason, the decision key, and any evidence collected so far.

---

## 11. Design principles

- **No silent fallback.** Every step either succeeds with evidence or stops with an explicit status and reason.
- **Decisions are evidence, not trust.** A cached decision is re-derived from its raw measurements every time it is read.
- **Fresh validation before caching.** A choice is cached only if an independent second measurement agrees with it.
- **Exact specialization.** The key covers the weights, inputs, GPU, software, policy and EnergyFuse's own code, so a decision is never reused outside the conditions it was measured under.
- **Clean trials.** Every candidate is rebuilt and torn down for every trial, measured in shuffled order, and verified for correctness and execution mode before it is timed.
- **Stock must be beaten clearly.** When the energy difference is within noise, the stock `torch.compile` route is deployed.
- **Measured energy only.** Energy comes from the GPU's own cumulative counter, with no estimates from power limits or instantaneous readings. It covers the GPU board only; CPU and host energy are excluded.
