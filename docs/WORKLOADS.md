# Workload list

24 real-world workloads: layers taken from widely used pretrained models (language, vision, speech, image generation), each loaded with its real weights and run in bfloat16, as these models are deployed for inference. They are the workloads of the study. The six synthetic baselines at the end are pipeline tests only.

For every case of a workload, the pipeline measures every grouping of the listed stages, in both ordinary-launch and CUDA Graph replay modes, plus eager PyTorch. It then runs the whole comparison a second time from scratch to validate the winner. GPU times are estimates for all cases of a workload on an A40, at about 1.7 minutes per candidate per case; all 24 together take about 25 GPU-hours.

## How to run one

Pick any workload below, put your name in **Run by** so nobody duplicates it, and run it on its own:

```bash
python main.py check bert_layer      # once, on the login node: downloads the model, checks every grouping
sbatch run.sh bert_layer             # measure all of its cases on a GPU
sbatch run.sh bert_layer --cases b8_s128   # or just one case
```

When the job finishes, `results/bert_layer/<case>/` and `results/README.md` are updated; commit `results/` and the updated **Run by** entry.


## Language models

| Workload | Model and layer | Stages (grouping boundaries) | Cases | Candidates per case | GPU time | Run by |
|---|---|---|---|---|---|---|
| `bert_layer` | google-bert/bert-base-uncased: encoder.layer.0 | attention, attn_out+norm, ffn_up+gelu, ffn_down+norm | b8_s128, b32_s512 | 17 | 58 min | |
| `gemma2_sampling` | google/gemma-2-2b: final_logit_softcapping + sampling softmax (256,000-token vocabulary) | softcap, temperature, softmax | b1, b8, b32, b128 | 9 | 57 min | |
| `gpt2_block` | openai-community/gpt2: h.0 | attn+norm, fc1, act, fc2, residual | t256, prefill_b4_s512 | 33 | 110 min | |
| `gpt2_mlp` | openai-community/gpt2: h.0.mlp | c_fc, act, c_proj | decode_b32, t256, t1024 | 9 | 45 min | |
| `qwen25_15b_mlp` | Qwen/Qwen2.5-1.5B: model.layers.0 (post_attention_layernorm + mlp + residual) | norm, gate_up, down, residual | t32, t256, t1024 | 17 | 83 min | |
| `qwen25_layer` | Qwen/Qwen2.5-0.5B: model.layers.0 | attention, norm, gate_up, down, residual | t256, prefill_b4_s512 | 33 | 110 min | |
| `qwen25_mlp` | Qwen/Qwen2.5-0.5B: model.layers.0.mlp | gate_proj, act_fn, up_proj, mul, down_proj | decode_b32, prefill_b4_s512 | 33 | 112 min | |
| `smollm2_17b_mlp` | HuggingFaceTB/SmolLM2-1.7B: model.layers.0 (post_attention_layernorm + mlp + residual) | norm, gate_up, down, residual | t32, t256, t1024 | 17 | 81 min | |
| `smollm2_attention` | HuggingFaceTB/SmolLM2-135M: model.layers.0.self_attn | qkv_proj, rope, attention, o_proj | prefill_b4_s512, prefill_b1_s2048 | 17 | 58 min | |
| `smollm2_head` | HuggingFaceTB/SmolLM2-135M: model.norm + lm_head | norm, lm_head | decode_b1, decode_b32 | 5 | 17 min | |
| `smollm2_layer` | HuggingFaceTB/SmolLM2-135M: model.layers.0 | attn_norm, attention, mlp_norm, mlp | prefill_b4_s512 | 17 | 29 min | |
| `smollm2_mlp` | HuggingFaceTB/SmolLM2-135M: model.layers.0.mlp | gate_proj, act_fn, up_proj, mul, down_proj | decode_b32, prefill_b4_s512 | 33 | 112 min | |
| `t5_ffn` | google/flan-t5-small: encoder.block.0.layer.1 | norm+gate, act, up, down, residual | t256, b8_s512 | 33 | 110 min | |

`gemma2_sampling`, `qwen25_15b_mlp` and `smollm2_17b_mlp` (added in v11), and since v12 the twelve workloads `qwen25_layer` to `convnext_block`, use `gemm_backend="fuse_epilogue"`: a group that holds a GEMM or convolution and other operations compiles it as a Triton template with those operations fused in; a GEMM or convolution alone stays on cuBLAS or cuDNN. Their stages and cases were chosen with a screen (v12, `scripts/screen.py`). All other workloads use the default Inductor settings.

## Vision models

| Workload | Model and layer | Stages (grouping boundaries) | Cases | Candidates per case | GPU time | Run by |
|---|---|---|---|---|---|---|
| `clip_vision_layer` | openai/clip-vit-base-patch32: vision encoder.layers.0 | attn+norm, fc1, act, fc2, residual | b4, b256 | 33 | 110 min | |
| `convnext_block` | torchvision convnext_tiny (ImageNet): features.1.0 | dwconv, norm+fc1, act, fc2, residual | b32 | 33 | 55 min | |
| `dinov2_layer` | facebook/dinov2-small: encoder.layer.0 | attn+norm, fc1, act, fc2, residual | b1, b64 | 33 | 110 min | |
| `efficientnet_mbconv` | torchvision efficientnet_b0 (ImageNet): features.2.1 | expand, dw_conv, dw_bn+silu, squeeze_excite, project+add | b32 | 33 | 55 min | |
| `mobilenetv2_block` | torchvision mobilenet_v2 (ImageNet): features.3 | expand_conv, expand_bn+relu6, dw_conv, dw_bn+relu6, project+add | b32 | 33 | 55 min | |
| `resnet18_block` | torchvision resnet18 (ImageNet): layer1.0 | conv1, bn1+relu, conv2, bn2+add+relu | b8, b128 | 17 | 54 min | |
| `resnet50_bottleneck` | torchvision resnet50 (ImageNet): layer1.0 | conv1+bn+relu, conv2, bn2+relu, conv3+bn, shortcut+add+relu | b32 | 33 | 55 min | |
| `vit_layer` | google/vit-base-patch16-224: layers.0 | attn+norm, fc1, act, fc2, residual | b1, b64 | 33 | 110 min | |

## Speech

| Workload | Model and layer | Stages (grouping boundaries) | Cases | Candidates per case | GPU time | Run by |
|---|---|---|---|---|---|---|
| `whisper_encoder_layer` | openai/whisper-tiny: encoder.layers.0 | attn_norm, attention, mlp_norm, fc1+gelu, fc2+residual | b1, b8 | 33 | 112 min | Bhargav |

## Diffusion (image generation)

| Workload | Model and layer | Stages (grouping boundaries) | Cases | Candidates per case | GPU time | Run by |
|---|---|---|---|---|---|---|
| `ddpm_attention` | google/ddpm-cifar10-32: down_blocks.1.attentions.0 | group_norm, qkv_proj, attention, out_proj+residual | b16, b128 | 17 | 58 min | Bhargav |
| `ddpm_resblock` | google/ddpm-cifar10-32: down_blocks.1.resnets.0 | norm1+silu, conv1+temb, norm2+silu, conv2, shortcut+add | b16, b128 | 33 | 112 min | Bhargav |
| `ddpm_unet` | google/ddpm-cifar10-32: UNet2DModel | embed+conv_in, down, mid, up_low_res, up_high_res+out | b16, b128 | 33 | 112 min | Bhargav |
| `sd_vae_attention` | stabilityai/sd-vae-ft-mse: decoder.mid_block.attentions.0 | group_norm, qkv_proj, attention, out_proj+residual | b1, b4 | 17 | 58 min | Bhargav |
| `sd_vae_resblock` | stabilityai/sd-vae-ft-mse: decoder.up_blocks.0.resnets.0 | norm1+silu, conv1, norm2+silu, conv2+add | b1, b4 | 17 | 58 min | Bhargav |

## Baselines (pipeline tests, not part of the study)

`w1`, `w2`, `w3`, `w4`, `w5`, `w6` are the synthetic float32 chains from v1–v9 (e.g. `relu(x + bias) + residual`). They check that the pipeline works end to end and are not counted among the study's workloads. Run one only to test a change to the pipeline, e.g. `sbatch run.sh w1 --cases 256x1024` (about 15 minutes).

## Reading a workload

- **Stages** are the units that are always compiled together, usually one submodule (e.g. a LayerNorm, an attention block, or a convolution with its BatchNorm). A workload with S stages has 2^(S−1) groupings, from full fusion to fully separate. Each is measured in both execution modes, giving 2^S + 1 candidates with eager PyTorch.
- **Cases** are input sizes that matter in practice: `decode_b32` is one generated token for 32 sequences, `prefill_b4_s512` is a 512-token prompt for 4 sequences, and `b32` is a batch of 32 images.
- The catalog file for each workload (`src/efficientfuse/workloads/catalog/<group>/<name>.py`) states **why** splitting might beat full fusion there. That is the hypothesis each measurement tests.

