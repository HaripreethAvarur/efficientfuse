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

1. **Fusing a matrix multiply changes who computes it.** On its own, a matrix multiply runs in NVIDIA's hand-tuned library (cuBLAS; cuDNN for convolutions). A Triton template can fuse an activation or residual add into the same kernel and save a memory round trip. At some shapes the library kernel is faster. The backend candidates available to Inductor depend on the compiler policy.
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

- **There is no single best way to fuse.** Partial fusion wins some layers, full fusion wins others, and in two layers running every step on its own wins.
- **The input size decides.** In every layer but one where partial fusion wins at a small size, full fusion catches up or wins at the larger size. The exception is the SD-VAE ResNet block, where the same split wins at both sizes, by 1.3%.
- **Partial fusion saved 1.3% to 10.3% energy** in eleven real-model layers at the 5% allowance, all with confidence intervals that exclude "no saving" (not counting the three depthwise-convolution layers; see the caveat below). DINOv2 adds a twelfth at the 10% allowance.
- **Full fusion beat every split by up to 14.2%** where it won.
- **CUDA Graph replay matters even more at small sizes.** It saved up to 82% energy compared with ordinary launch in small cases, and next to nothing in large ones.
- **Compiling at all is the biggest win.** The chosen candidate used 4% to 88% less energy than eager PyTorch.

![Energy of the best split compared with full fusion, for every measured case](results/energy_vs_full.png)

*Each dot is one layer at one input size. Left of zero, a split saves energy; right of zero, full fusion is better. Lines are 95% intervals. The three dots near −95% are the depthwise-convolution layers; read the caveat below before quoting them.*

### Who won, case by case

One row per layer and input size. The **Compiler** column says how matrix multiplies and convolutions were compiled. "Epilogue fusion" identifies the historical `fuse_epilogue` measurements, which restricted eligible groups to Triton. "Default" identifies measurements taken with TorchInductor's default backend settings. The Whisper, DDPM and SD-VAE rows were measured by Bhargav under the default settings.

"Best split vs full fusion" is the energy of the best partial or separate grouping compared with the best full fusion. Negative means the split uses less energy. The verdict shown is at the 5% allowance; it is the same at 10% and 15% except for DINOv2 with one image (see [the winner at each allowance](#the-winner-at-each-allowance)). Runtime, power and energy for every case follow in [the next tables](#runtime-power-and-energy-case-by-case).

| Model | Layer | Input size | Compiler | Winner | Best split vs full fusion | 95% CI low | 95% CI high |
|---|---|---|---|---|---|---|---|
| GPT-2 | MLP | 32 tokens | Epilogue fusion | Partial fusion | −10.3% | −11.7% | −9.2% |
| GPT-2 | MLP | 256 tokens | Epilogue fusion | Partial fusion | −6.7% | −7.1% | −5.7% |
| GPT-2 | MLP | 1,024 tokens | Epilogue fusion | Full fusion | +5.2% | +4.5% | +6.4% |
| GPT-2 | Transformer block | 256 tokens | Epilogue fusion | Partial fusion | −2.6% | −2.8% | −1.4% |
| GPT-2 | Transformer block | 2,048 tokens | Epilogue fusion | Tie, so full fusion | +0.3% | −1.0% | +0.8% |
| Qwen2.5-0.5B | Decoder layer | 256 tokens | Epilogue fusion | Partial fusion | −4.9% | −5.7% | −4.3% |
| Qwen2.5-0.5B | Decoder layer | 2,048 tokens | Epilogue fusion | Tie, so full fusion | −0.9% | −1.4% | +0.5% |
| Qwen2.5-1.5B | MLP half-layer | 32 tokens | Epilogue fusion | Tie, so full fusion | −0.3% | −1.3% | +0.4% |
| Qwen2.5-1.5B | MLP half-layer | 256 tokens | Epilogue fusion | Tie, so full fusion | −0.8% | −1.8% | −0.2% |
| Qwen2.5-1.5B | MLP half-layer | 1,024 tokens | Epilogue fusion | Separate kernels | −6.8% | −8.4% | −6.5% |
| SmolLM2-1.7B | MLP half-layer | 32 tokens | Epilogue fusion | Tie, so full fusion | −0.8% | −1.8% | +1.8% |
| SmolLM2-1.7B | MLP half-layer | 256 tokens | Epilogue fusion | Partial fusion | −3.3% | −3.7% | −2.5% |
| SmolLM2-1.7B | MLP half-layer | 1,024 tokens | Epilogue fusion | Tie, so full fusion | −0.9% | −3.0% | +1.2% |
| FLAN-T5-small | Feed-forward | 256 tokens | Epilogue fusion | Partial fusion | −5.3% | −5.6% | −3.9% |
| FLAN-T5-small | Feed-forward | 4,096 tokens | Epilogue fusion | Tie, so full fusion | −0.3% | −1.1% | 0.0% |
| Gemma-2 2B | Sampling softmax | 1 row | Epilogue fusion | Partial fusion | −7.9% | −9.5% | −7.5% |
| Gemma-2 2B | Sampling softmax | 8 rows | Epilogue fusion | Partial fusion | −8.7% | −9.2% | −7.0% |
| Gemma-2 2B | Sampling softmax | 32 rows | Epilogue fusion | Full fusion | +12.1% | +10.7% | +13.7% |
| Gemma-2 2B | Sampling softmax | 128 rows | Epilogue fusion | Full fusion | +13.7% | +13.6% | +16.2% |
| ViT-B/16 | Encoder layer | 1 image | Epilogue fusion | Partial fusion | −5.3% | −5.9% | −4.4% |
| ViT-B/16 | Encoder layer | 64 images | Epilogue fusion | Tie, so full fusion | −0.1% | −0.5% | +0.3% |
| CLIP ViT-B/32 | Vision layer | 4 images | Epilogue fusion | Partial fusion | −3.9% | −5.0% | −3.0% |
| CLIP ViT-B/32 | Vision layer | 256 images | Epilogue fusion | Full fusion | +0.1% | −1.0% | +0.3% |
| DINOv2-small | Encoder layer | 1 image | Epilogue fusion | Tie, so full fusion | −0.8% | −1.4% | −0.4% |
| DINOv2-small | Encoder layer | 64 images | Epilogue fusion | Tie, so full fusion | −0.1% | −0.2% | +0.3% |
| ResNet-18 | Basic block | 8 images | Epilogue fusion | Separate kernels | −30.5% | −30.8% | −30.0% |
| ResNet-18 | Basic block | 128 images | Epilogue fusion | Separate kernels | −4.9% | −5.7% | −4.6% |
| ResNet-50 | Bottleneck block | 32 images | Epilogue fusion | Full fusion | +14.2% | +14.0% | +14.9% |
| MobileNetV2 | Inverted residual | 32 images | Epilogue fusion | Partial fusion (caveat) | −95.5% | −95.6% | −95.5% |
| EfficientNet-B0 | MBConv block | 32 images | Epilogue fusion | Partial fusion (caveat) | −94.5% | −94.5% | −94.5% |
| ConvNeXt-T | ConvNeXt block | 32 images | Epilogue fusion | Partial fusion (caveat) | −96.9% | −97.0% | −96.9% |
| Whisper-tiny | Encoder layer | 1 clip | Default | Full fusion | −0.2% | −0.8% | +0.5% |
| Whisper-tiny | Encoder layer | 8 clips | Default | Tie, so full fusion | −0.3% | −0.4% | +0.9% |
| DDPM (CIFAR-10) | Attention block | 16 images | Default | Partial fusion | −5.1% | −6.4% | −4.0% |
| DDPM (CIFAR-10) | Attention block | 128 images | Default | Tie, so full fusion | −0.3% | −1.9% | +0.3% |
| DDPM (CIFAR-10) | ResNet block | 16 images | Default | Full fusion | +1.6% | +0.7% | +2.3% |
| DDPM (CIFAR-10) | ResNet block | 128 images | Default | Full fusion | +2.5% | +1.2% | +4.3% |
| DDPM (CIFAR-10) | Whole U-Net | 16 images | Default | Full fusion | +0.5% | −1.3% | +1.5% |
| DDPM (CIFAR-10) | Whole U-Net | 128 images | Default | Tie, so full fusion | −1.0% | −1.9% | −0.2% |
| SD-VAE | Decoder attention block | 1 image | Default | Partial fusion | −2.9% | −3.1% | −1.8% |
| SD-VAE | Decoder attention block | 4 images | Default | Tie, so full fusion | −0.2% | −1.9% | +0.1% |
| SD-VAE | Decoder ResNet block | 1 image | Default | Partial fusion | −1.3% | −1.5% | −1.1% |
| SD-VAE | Decoder ResNet block | 4 images | Default | Partial fusion | −1.3% | −2.2% | −1.0% |

"Tie, so full fusion" means a split was the lowest, but not by enough to pass the rule. "Full fusion" with a margin near zero (CLIP at 256 images, Whisper with one clip) means full fusion had the lowest energy in the final pass, and no split was convincingly better.

### The winner at each allowance

The same cases, with the verdict at all three runtime allowances. Only DINOv2 with one image changes.

| Model | Layer | Input size | Winner at 5% | Winner at 10% | Winner at 15% |
|---|---|---|---|---|---|
| GPT-2 | MLP | 32 tokens | Partial fusion | Partial fusion | Partial fusion |
| GPT-2 | MLP | 256 tokens | Partial fusion | Partial fusion | Partial fusion |
| GPT-2 | MLP | 1,024 tokens | Full fusion | Full fusion | Full fusion |
| GPT-2 | Transformer block | 256 tokens | Partial fusion | Partial fusion | Partial fusion |
| GPT-2 | Transformer block | 2,048 tokens | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| Qwen2.5-0.5B | Decoder layer | 256 tokens | Partial fusion | Partial fusion | Partial fusion |
| Qwen2.5-0.5B | Decoder layer | 2,048 tokens | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| Qwen2.5-1.5B | MLP half-layer | 32 tokens | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| Qwen2.5-1.5B | MLP half-layer | 256 tokens | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| Qwen2.5-1.5B | MLP half-layer | 1,024 tokens | Separate kernels | Separate kernels | Separate kernels |
| SmolLM2-1.7B | MLP half-layer | 32 tokens | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| SmolLM2-1.7B | MLP half-layer | 256 tokens | Partial fusion | Partial fusion | Partial fusion |
| SmolLM2-1.7B | MLP half-layer | 1,024 tokens | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| FLAN-T5-small | Feed-forward | 256 tokens | Partial fusion | Partial fusion | Partial fusion |
| FLAN-T5-small | Feed-forward | 4,096 tokens | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| Gemma-2 2B | Sampling softmax | 1 row | Partial fusion | Partial fusion | Partial fusion |
| Gemma-2 2B | Sampling softmax | 8 rows | Partial fusion | Partial fusion | Partial fusion |
| Gemma-2 2B | Sampling softmax | 32 rows | Full fusion | Full fusion | Full fusion |
| Gemma-2 2B | Sampling softmax | 128 rows | Full fusion | Full fusion | Full fusion |
| ViT-B/16 | Encoder layer | 1 image | Partial fusion | Partial fusion | Partial fusion |
| ViT-B/16 | Encoder layer | 64 images | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| CLIP ViT-B/32 | Vision layer | 4 images | Partial fusion | Partial fusion | Partial fusion |
| CLIP ViT-B/32 | Vision layer | 256 images | Full fusion | Full fusion | Full fusion |
| DINOv2-small | Encoder layer | 1 image | Tie, so full fusion | Partial fusion | Partial fusion |
| DINOv2-small | Encoder layer | 64 images | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| ResNet-18 | Basic block | 8 images | Separate kernels | Separate kernels | Separate kernels |
| ResNet-18 | Basic block | 128 images | Separate kernels | Separate kernels | Separate kernels |
| ResNet-50 | Bottleneck block | 32 images | Full fusion | Full fusion | Full fusion |
| MobileNetV2 | Inverted residual | 32 images | Partial fusion (caveat) | Partial fusion (caveat) | Partial fusion (caveat) |
| EfficientNet-B0 | MBConv block | 32 images | Partial fusion (caveat) | Partial fusion (caveat) | Partial fusion (caveat) |
| ConvNeXt-T | ConvNeXt block | 32 images | Partial fusion (caveat) | Partial fusion (caveat) | Partial fusion (caveat) |
| Whisper-tiny | Encoder layer | 1 clip | Full fusion | Full fusion | Full fusion |
| Whisper-tiny | Encoder layer | 8 clips | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| DDPM (CIFAR-10) | Attention block | 16 images | Partial fusion | Partial fusion | Partial fusion |
| DDPM (CIFAR-10) | Attention block | 128 images | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| DDPM (CIFAR-10) | ResNet block | 16 images | Full fusion | Full fusion | Full fusion |
| DDPM (CIFAR-10) | ResNet block | 128 images | Full fusion | Full fusion | Full fusion |
| DDPM (CIFAR-10) | Whole U-Net | 16 images | Full fusion | Full fusion | Full fusion |
| DDPM (CIFAR-10) | Whole U-Net | 128 images | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| SD-VAE | Decoder attention block | 1 image | Partial fusion | Partial fusion | Partial fusion |
| SD-VAE | Decoder attention block | 4 images | Tie, so full fusion | Tie, so full fusion | Tie, so full fusion |
| SD-VAE | Decoder ResNet block | 1 image | Partial fusion | Partial fusion | Partial fusion |
| SD-VAE | Decoder ResNet block | 4 images | Partial fusion | Partial fusion | Partial fusion |

The allowance almost never matters because, in all but one case, the lowest-energy candidate is also within 3% of the fastest. The next section shows why.

### Runtime, power and energy, case by case

Every value is per run of the layer: runtime in microseconds (µs), GPU energy in millijoules (mJ), average power in watts (W). "Full fusion" is the lowest-energy full-fusion candidate. "Best split" is the lowest-energy split the verdict rule tested against it (for DINOv2 with one image, the one that wins at 10% and 15%). "Eager" is plain PyTorch with no compiler.

These are medians from the second pass. The percentages in the table above come from round-by-round ratios across both passes, which is what the verdict uses, so the two can differ by up to about 2 points. ViT with one image is −3.6% here and −5.3% above. For the SD-VAE ResNet block with one image they even disagree on the sign: +0.8% here, −1.3% above. A median from one pass is the less reliable of the two, because it does not pair candidates that ran back to back. Use the table above to decide who wins and these tables for absolute runtime, energy and power.

**Measured values**

| Model | Layer | Input size | Full fusion runtime (µs) | Full fusion energy (mJ) | Full fusion power (W) | Best split runtime (µs) | Best split energy (mJ) | Best split power (W) | Eager energy (mJ) |
|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | MLP | 32 tokens | 35.5 | 6.78 | 191 | 28.6 | 6.07 | 212 | 27.50 |
| GPT-2 | MLP | 256 tokens | 51.4 | 15.10 | 294 | 47.8 | 14.05 | 294 | 36.71 |
| GPT-2 | MLP | 1,024 tokens | 137.4 | 40.83 | 297 | 143.8 | 42.63 | 296 | 90.56 |
| GPT-2 | Transformer block | 256 tokens | 87.8 | 24.42 | 278 | 85.1 | 23.90 | 281 | 60.07 |
| GPT-2 | Transformer block | 2,048 tokens | 408.3 | 122.89 | 301 | 409.8 | 121.82 | 297 | 240.13 |
| Qwen2.5-0.5B | Decoder layer | 256 tokens | 151.3 | 44.69 | 295 | 143.0 | 42.58 | 298 | 139.56 |
| Qwen2.5-0.5B | Decoder layer | 2,048 tokens | 802.9 | 240.02 | 299 | 799.7 | 237.10 | 296 | 382.99 |
| Qwen2.5-1.5B | MLP half-layer | 32 tokens | 157.7 | 42.76 | 271 | 157.9 | 42.22 | 267 | 67.48 |
| Qwen2.5-1.5B | MLP half-layer | 256 tokens | 270.5 | 80.45 | 297 | 267.3 | 79.52 | 298 | 110.73 |
| Qwen2.5-1.5B | MLP half-layer | 1,024 tokens | 897.3 | 270.63 | 302 | 843.8 | 252.64 | 299 | 329.40 |
| SmolLM2-1.7B | MLP half-layer | 32 tokens | 192.1 | 51.62 | 269 | 188.2 | 51.22 | 272 | 70.50 |
| SmolLM2-1.7B | MLP half-layer | 256 tokens | 317.0 | 94.74 | 299 | 308.5 | 91.11 | 295 | 126.12 |
| SmolLM2-1.7B | MLP half-layer | 1,024 tokens | 1,058.1 | 317.41 | 300 | 1,052.3 | 310.90 | 295 | 408.35 |
| FLAN-T5-small | Feed-forward | 256 tokens | 29.8 | 6.22 | 209 | 30.6 | 5.94 | 194 | 47.66 |
| FLAN-T5-small | Feed-forward | 4,096 tokens | 194.0 | 57.92 | 299 | 193.9 | 57.69 | 298 | 179.43 |
| Gemma-2 2B | Sampling softmax | 1 row | 30.3 | 2.98 | 98 | 28.3 | 2.75 | 97 | 10.23 |
| Gemma-2 2B | Sampling softmax | 8 rows | 47.7 | 11.82 | 248 | 49.2 | 10.77 | 219 | 35.80 |
| Gemma-2 2B | Sampling softmax | 32 rows | 171.3 | 48.41 | 283 | 208.7 | 54.14 | 260 | 138.98 |
| Gemma-2 2B | Sampling softmax | 128 rows | 649.4 | 192.86 | 297 | 826.7 | 219.33 | 265 | 567.73 |
| ViT-B/16 | Encoder layer | 1 image | 100.2 | 27.05 | 270 | 96.1 | 26.09 | 271 | 53.40 |
| ViT-B/16 | Encoder layer | 64 images | 2,389.2 | 719.62 | 301 | 2,407.4 | 719.61 | 299 | 806.48 |
| CLIP ViT-B/32 | Vision layer | 4 images | 94.9 | 27.82 | 293 | 90.5 | 26.87 | 297 | 62.97 |
| CLIP ViT-B/32 | Vision layer | 256 images | 2,225.3 | 658.76 | 296 | 2,231.2 | 659.91 | 296 | 1,016.82 |
| DINOv2-small | Encoder layer | 1 image | 59.9 | 11.55 | 193 | 63.2 | 11.30 | 179 | 41.64 |
| DINOv2-small | Encoder layer | 64 images | 1,127.5 | 336.34 | 298 | 1,128.1 | 338.58 | 300 | 457.91 |
| ResNet-18 | Basic block | 8 images | 161.1 | 41.95 | 260 | 103.7 | 29.15 | 281 | 55.08 |
| ResNet-18 | Basic block | 128 images | 1,951.2 | 586.75 | 301 | 1,888.3 | 560.23 | 297 | 727.47 |
| ResNet-50 | Bottleneck block | 32 images | 786.1 | 234.57 | 298 | 900.8 | 268.35 | 298 | 465.94 |
| MobileNetV2 | Inverted residual | 32 images | 15,214.5 | 4,300.33 | 283 | 706.4 | 192.81 | 273 | 265.56 |
| EfficientNet-B0 | MBConv block | 32 images | 15,502.8 | 4,350.33 | 281 | 856.1 | 239.61 | 280 | 318.14 |
| ConvNeXt-T | ConvNeXt block | 32 images | 26,908.2 | 7,977.60 | 296 | 829.4 | 247.60 | 298 | 559.19 |
| Whisper-tiny | Encoder layer | 1 clip | 172.5 | 47.48 | 275 | 174.6 | 47.95 | 275 | 87.39 |
| Whisper-tiny | Encoder layer | 8 clips | 1,227.6 | 362.08 | 295 | 1,228.0 | 361.73 | 295 | 397.83 |
| DDPM (CIFAR-10) | Attention block | 16 images | 165.7 | 43.65 | 263 | 151.6 | 41.79 | 276 | 97.33 |
| DDPM (CIFAR-10) | Attention block | 128 images | 770.4 | 226.81 | 294 | 755.6 | 222.88 | 295 | 379.03 |
| DDPM (CIFAR-10) | ResNet block | 16 images | 147.5 | 40.38 | 274 | 150.6 | 41.55 | 276 | 92.65 |
| DDPM (CIFAR-10) | ResNet block | 128 images | 832.3 | 250.26 | 301 | 861.2 | 252.92 | 294 | 457.71 |
| DDPM (CIFAR-10) | Whole U-Net | 16 images | 4,720.0 | 1,272.50 | 270 | 4,709.0 | 1,271.12 | 270 | 2,724.22 |
| DDPM (CIFAR-10) | Whole U-Net | 128 images | 25,494.8 | 7,514.58 | 295 | 25,674.1 | 7,521.84 | 293 | 13,045.53 |
| SD-VAE | Decoder attention block | 1 image | 1,440.2 | 424.99 | 295 | 1,417.6 | 413.75 | 292 | 440.19 |
| SD-VAE | Decoder attention block | 4 images | 5,725.5 | 1,726.22 | 302 | 5,726.1 | 1,692.35 | 296 | 1,805.83 |
| SD-VAE | Decoder ResNet block | 1 image | 567.3 | 166.98 | 294 | 560.2 | 168.37 | 301 | 192.58 |
| SD-VAE | Decoder ResNet block | 4 images | 1,767.4 | 532.63 | 301 | 1,745.2 | 526.63 | 302 | 678.39 |

**Best split compared with full fusion**

Negative means the split is lower. EDP is the energy-delay product, energy × runtime, which rewards being both cheap and fast.

| Model | Layer | Input size | Energy | Runtime | Power | EDP |
|---|---|---|---|---|---|---|
| GPT-2 | MLP | 32 tokens | −10.4% | −19.4% | +11.2% | −27.8% |
| GPT-2 | MLP | 256 tokens | −7.0% | −7.0% | +0.1% | −13.5% |
| GPT-2 | MLP | 1,024 tokens | +4.4% | +4.7% | −0.2% | +9.3% |
| GPT-2 | Transformer block | 256 tokens | −2.1% | −3.0% | +0.9% | −5.0% |
| GPT-2 | Transformer block | 2,048 tokens | −0.9% | +0.4% | −1.3% | −0.5% |
| Qwen2.5-0.5B | Decoder layer | 256 tokens | −4.7% | −5.5% | +0.8% | −10.0% |
| Qwen2.5-0.5B | Decoder layer | 2,048 tokens | −1.2% | −0.4% | −0.8% | −1.6% |
| Qwen2.5-1.5B | MLP half-layer | 32 tokens | −1.3% | +0.1% | −1.4% | −1.1% |
| Qwen2.5-1.5B | MLP half-layer | 256 tokens | −1.2% | −1.2% | 0.0% | −2.3% |
| Qwen2.5-1.5B | MLP half-layer | 1,024 tokens | −6.6% | −6.0% | −0.7% | −12.2% |
| SmolLM2-1.7B | MLP half-layer | 32 tokens | −0.8% | −2.1% | +1.3% | −2.8% |
| SmolLM2-1.7B | MLP half-layer | 256 tokens | −3.8% | −2.7% | −1.2% | −6.4% |
| SmolLM2-1.7B | MLP half-layer | 1,024 tokens | −2.1% | −0.5% | −1.5% | −2.6% |
| FLAN-T5-small | Feed-forward | 256 tokens | −4.6% | +2.6% | −7.1% | −2.1% |
| FLAN-T5-small | Feed-forward | 4,096 tokens | −0.4% | 0.0% | −0.4% | −0.4% |
| Gemma-2 2B | Sampling softmax | 1 row | −7.9% | −6.7% | −1.3% | −14.1% |
| Gemma-2 2B | Sampling softmax | 8 rows | −8.9% | +3.1% | −11.6% | −6.1% |
| Gemma-2 2B | Sampling softmax | 32 rows | +11.8% | +21.8% | −8.2% | +36.2% |
| Gemma-2 2B | Sampling softmax | 128 rows | +13.7% | +27.3% | −10.7% | +44.8% |
| ViT-B/16 | Encoder layer | 1 image | −3.6% | −4.0% | +0.5% | −7.5% |
| ViT-B/16 | Encoder layer | 64 images | 0.0% | +0.8% | −0.8% | +0.8% |
| CLIP ViT-B/32 | Vision layer | 4 images | −3.4% | −4.7% | +1.3% | −7.9% |
| CLIP ViT-B/32 | Vision layer | 256 images | +0.2% | +0.3% | −0.1% | +0.4% |
| DINOv2-small | Encoder layer | 1 image | −2.2% | +5.5% | −7.3% | +3.2% |
| DINOv2-small | Encoder layer | 64 images | +0.7% | +0.1% | +0.6% | +0.7% |
| ResNet-18 | Basic block | 8 images | −30.5% | −35.6% | +8.0% | −55.3% |
| ResNet-18 | Basic block | 128 images | −4.5% | −3.2% | −1.3% | −7.6% |
| ResNet-50 | Bottleneck block | 32 images | +14.4% | +14.6% | −0.2% | +31.1% |
| MobileNetV2 | Inverted residual | 32 images | −95.5% | −95.4% | −3.4% | −99.8% |
| EfficientNet-B0 | MBConv block | 32 images | −94.5% | −94.5% | −0.2% | −99.7% |
| ConvNeXt-T | ConvNeXt block | 32 images | −96.9% | −96.9% | +0.7% | −99.9% |
| Whisper-tiny | Encoder layer | 1 clip | +1.0% | +1.2% | −0.2% | +2.2% |
| Whisper-tiny | Encoder layer | 8 clips | −0.1% | 0.0% | −0.1% | −0.1% |
| DDPM (CIFAR-10) | Attention block | 16 images | −4.3% | −8.5% | +4.7% | −12.4% |
| DDPM (CIFAR-10) | Attention block | 128 images | −1.7% | −1.9% | +0.2% | −3.6% |
| DDPM (CIFAR-10) | ResNet block | 16 images | +2.9% | +2.1% | +0.8% | +5.1% |
| DDPM (CIFAR-10) | ResNet block | 128 images | +1.1% | +3.5% | −2.3% | +4.6% |
| DDPM (CIFAR-10) | Whole U-Net | 16 images | −0.1% | −0.2% | +0.1% | −0.3% |
| DDPM (CIFAR-10) | Whole U-Net | 128 images | +0.1% | +0.7% | −0.6% | +0.8% |
| SD-VAE | Decoder attention block | 1 image | −2.6% | −1.6% | −1.1% | −4.2% |
| SD-VAE | Decoder attention block | 4 images | −2.0% | 0.0% | −2.0% | −2.0% |
| SD-VAE | Decoder ResNet block | 1 image | +0.8% | −1.3% | +2.1% | −0.4% |
| SD-VAE | Decoder ResNet block | 4 images | −1.1% | −1.3% | +0.1% | −2.4% |


What the power column explains:

- **Most cases run at the A40's 300 W power limit.** There, energy is roughly runtime × 300 W, so the faster candidate is also the cheaper one. That is why the allowance rarely changes the winner.
- **Slower but cheaper happens only below the power limit.** Three splits saved energy while running longer, each because it drew clearly less power:

  | Model | Input size | Split runtime | Split power | Split energy |
  |---|---|---|---|---|
  | Gemma-2 sampling | 8 rows | +3.1% | −11.6% | −8.9% |
  | FLAN-T5-small FFN | 256 tokens | +2.6% | −7.1% | −4.6% |
  | DINOv2-small layer | 1 image | +5.5% | −7.3% | −2.2% |

  Only DINOv2's slowdown is above 5%, so only DINOv2 needs the larger allowance.
- **Going faster can win even at higher power.** GPT-2 MLP at 32 tokens: the split draws 11.2% more power but finishes 19.4% sooner. ResNet-18 at 8 images: 8.0% more power, 35.6% sooner. DDPM attention at 16 images: 4.7% more power, 8.5% sooner.
- **At large sizes a split can draw less power and still lose.** Gemma-2 sampling at 32 and 128 rows: the splits draw 8% to 11% less power but run 22% to 27% longer, so they use 12% to 14% more energy.

### The winning groupings

When partial fusion wins a transformer layer under epilogue fusion, it is almost always the same shape. In the notation, square brackets are kernels, and `+` joins steps fused into one kernel.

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
| DDPM attention block | 16 images | `[group_norm+qkv_proj][attention][out_proj+residual]` |
| SD-VAE attention block | 1 image | `[group_norm+qkv_proj][attention+out_proj+residual]` |
| SD-VAE ResNet block | 1 image | `[norm1+silu+conv1][norm2+silu+conv2+add]` |
| SD-VAE ResNet block | 4 images | `[norm1+silu+conv1][norm2+silu+conv2+add]` |

All fourteen ran best under CUDA Graph replay. The last four were measured under the default compiler settings.

### Why partial fusion wins: the pattern

Look at the transformer rows above. They all do the same two things:

- **They keep the first projection fused with its activation** (`fc1+act`, `c_fc+act`, `gate_up`). The activation runs on the widest tensor in the layer, so fusing it saves a large memory round trip. A small probe on this GPU showed that this fusion alone saves 2% to 35%.
- **They leave the second projection alone** (`[fc2]`, `[c_proj]`, `[down]`). Alone, it runs in NVIDIA's cuBLAS library. Fusing the cheap residual add into it would force a compiler-generated kernel, and at small sizes that kernel is slower than cuBLAS. The add saves too little to pay for it.

Full fusion cannot have both: it must fuse the second projection. Fully separate cannot have both either: it gives up the first fusion. Only a partial grouping gets the best of each.

At large inputs the generated kernel catches up with cuBLAS, the advantage disappears, and full fusion wins or ties. That is why the winner flips with size.

Gemma-2's sampling step is a different mechanism (number 2 in the list above). Its softmax runs over 256,000 vocabulary entries per row, too long to stay on the chip. For one or eight rows, a split that stores the soft-capped logits once beats a fused kernel that recomputes them on every pass. For 32 rows and more, the GPU has enough parallel work that full fusion wins by 12% to 14%.

The DDPM and SD-VAE wins ran under the default compiler, where a matrix multiply or convolution stays in a library kernel whatever the grouping, so the cuBLAS-versus-generated-kernel explanation above does not apply to them. Their winning splits share one feature: each cuts right after the first projection or convolution (`qkv_proj`, `conv1`), instead of fusing everything that follows into it. Why that saves 1% to 5% has not been analysed yet.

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
- **The default compiler showed nothing for our transformer layers.** Under TorchInductor's default settings, nine cases of six transformer layers all tied within about 1%. Matrix multiplies and attention run in fixed library kernels there, whatever the grouping. Those results are archived in [archive/results_default_compiler/](archive/results_default_compiler/). The diffusion layers are different: under the same default settings, DDPM and SD-VAE blocks do show wins of 1.3% to 5.1%.

## What these results do not say

- **They show that these cases exist, not how common they are.** The stages and input sizes of the fused layers were chosen after a quick screen, to find where a split can win.
- **The compiler setting matters.** In the historical "Epilogue fusion" rows, groups containing a matrix multiply or convolution alongside other compute used Triton-only backend lists. Standalone operations kept Inductor defaults. The "Default" rows (Whisper, DDPM, SD-VAE) used TorchInductor's default settings throughout.
- **One GPU, one software version.** NVIDIA A40, PyTorch 2.15.0 with CUDA 13.2, bfloat16, inference only, one layer at a time (not whole models).
- **Only GPU board energy.** NVML measures the GPU card. CPU and host energy are not included, and neither is the one-time energy of compiling and autotuning.
- **Not every workload has been run.** 21 of the 27 real-model workloads are measured; the rest are listed as "not run yet" in [results/README.md](results/README.md).

## How we got here

The project took twelve versions, each recorded in [docs/VERSION_LOG.md](docs/VERSION_LOG.md). In brief:

1. **Synthetic chains (v0–v9).** The first measurements used small synthetic chains. Full fusion won almost every time, with one telling exception: a fan-out chain where the fused kernel recomputes its input, and a split used 12% to 30% less energy (v3).
2. **Real models (v10).** We moved to real layers from pretrained models, with stages at module boundaries.
3. **Ties and a real planner (v11).** Under the default compiler, those layers all tied. We replaced the "pick the lowest number" planner with the statistical verdict above, and found the first real wins in Gemma-2, SmolLM2 and Qwen when matrix multiplies are fused.
4. **Finer stages and a screen (v12).** We gave the layers finer stages, so the second projection can stand alone. A quick screen of every grouping at several sizes picked the cases worth a full run, and the full runs gave the results above.
5. **Diffusion and audio layers (workloads 25–30).** Bhargav measured Whisper, DDPM and SD-VAE layers under the default compiler settings. That added twelve cases, four of them partial-fusion wins.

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

- **A layer of a pretrained model** (e.g. [`language/bert_layer.py`](src/efficientfuse/workloads/catalog/language/bert_layer.py)): load it with `models.huggingface(model_id, "path.to.layer")`, `models.torchvision(...)`, or `models.diffusers(...)`; give its `inputs` per case; and choose `stages`. Stages are either a submodule depth (`stages=1`) or explicit boundaries, `[(name, "submodule.path"), ...]`, where each stage starts at that submodule and runs until the next one starts. Use `"@op"` to start a stage at a top-level operation, e.g. `"@add"` for a residual add. If the layer needs extra arguments (rotary embeddings, `attention_mask=None`), pass them with `call`. Set `gemm_backend="fuse_epilogue"` to autotune qualifying groups under the current policy.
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

## Current epilogue fusion policy

`gemm_backend="fuse_epilogue"` enables `max_autotune_gemm=True` and sets the
GEMM backend list to `ATEN,TRITON` for any group containing a GEMM or convolution
and another compute operation. Qualifying convolution groups also get
`ATEN,TRITON` for convolution. Inductor chooses among eligible implementations.
Standalone operations keep the base compiler options. The same rule applies to
each group in whole and split plans. The four stock `torch.compile` modes use
their native settings.

The legacy `relax_triton` argument has no effect. The source fingerprint in the
decision-cache key separates current policy decisions from earlier results.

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
