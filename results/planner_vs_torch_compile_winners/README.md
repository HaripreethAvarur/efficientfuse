# EfficientFuse versus stock torch.compile on A40

All 13 cases shown here beat the best eligible stock mode in their headline validation. They came from a preselected set of 20 cases that had already beaten the project's published whole-plan baseline at commit `81ea1ee`. The original stock comparison recorded 13 wins, one inconclusive result, and six losses. This folder covers the 13 wins from that set.

![Paired GPU energy savings versus best eligible stock](overview.png)

## How the comparison was made

Stock modes were screened by median runtime. The **fastest stock** mode had the lowest median runtime. The **best eligible stock** mode had the lowest median energy among stock modes within 5% of that speed. Both references were frozen. A planner win required its validation median runtime to be at most 1.05 times the frozen fastest stock mode's validation median runtime, and the paired energy-saving interval versus the frozen best eligible stock mode to be entirely above zero. If the same stock mode held both roles, the graph shows one point and the measurements share one series.

For nine cases, the headline uses the later paired validation of the published split with its forced backend lists relaxed from `TRITON` to `ATEN,TRITON`. Existing autotuning flags and standalone-group options stayed as recorded. In ResNet-18, only whole had forced backend lists, so the unchanged split shares one series across both policy conditions. For the four cases where the override never activated, the headline uses the original paired validation. All headline comparisons use ten randomized rounds with planner and stock on the same physical A40 within each case.

The left panels show original screening, including the planner's policy at the time. The right panels show the headline planner and only the stock references measured alongside it. Their axes share limits within each case. Points are absolute medians per call. The paired savings are the median of the ten round-wise percentages `100 × (1 − planner energy / stock energy)`, with a conservative 95% sign interval. A stock win measures the full implementation, including its replay behavior. Each case page gives the comparison with replay-matched whole separately.

## Evidence and files

- [Headline readings](winners.csv) include the exact grouping, compiler policy, stock reference, runtime gap, and paired interval.
- [All readings](all_readings.csv) includes original screening, original validation, and both policy views of follow-up validation. The shared follow-up stock series carry the same source and measured candidate ID in both views. Stock modes absent from a validation pass have blank medians and an explicit status.
- [Plotting script](plot_results.py) reads only the compact CSVs. To regenerate all figures with Python and Matplotlib installed, run the command below from this folder. It requires no GPU or raw experiment files.

```bash
python plot_results.py
```

Source identifiers in the CSVs are repository-relative paths into the saved `published-vs-stock-81ea1ee-a40` and `triton-policy-a40` experiments. The figures use the original or relaxed paired runs specified above. Uniform-autotuning and later Qwen measurements are outside this package.

**Published-pick discrepancy.** CLIP vision `b4` has `p0011_graph` in the published 5% table and `p1011_graph` in the raw decision. The stock comparison benchmarked `p0011_graph`, which is the plan shown here.

## Cases

- [ddpm_attention/b16](ddpm_attention/b16/README.md) · restriction never activated
- [gemma2_sampling/b8](gemma2_sampling/b8/README.md) · restriction never activated
- [gemma2_sampling/b1](gemma2_sampling/b1/README.md) · restriction never activated
- [gpt2_block/t256](gpt2_block/t256/README.md) · forced lists relaxed
- [gpt2_mlp/decode_b32](gpt2_mlp/decode_b32/README.md) · forced lists relaxed
- [gpt2_mlp/t256](gpt2_mlp/t256/README.md) · forced lists relaxed
- [qwen25_layer/t256](qwen25_layer/t256/README.md) · forced lists relaxed
- [smollm2_17b_mlp/t256](smollm2_17b_mlp/t256/README.md) · forced lists relaxed
- [t5_ffn/t256](t5_ffn/t256/README.md) · forced lists relaxed
- [clip_vision_layer/b4](clip_vision_layer/b4/README.md) · forced lists relaxed
- [resnet18_block/b8](resnet18_block/b8/README.md) · forced lists relaxed
- [vit_layer/b1](vit_layer/b1/README.md) · forced lists relaxed
- [sd_vae_resblock/b4](sd_vae_resblock/b4/README.md) · restriction never activated
