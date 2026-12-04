# gemma2_sampling/b8

This case tested Gemma 2 logit soft-capping, temperature scaling, and sampling softmax with the BF16 `logits` input shaped `[8, 256000]`. The split replayed the regions `[softcap]`, `[temperature + softmax]` in order. Against stock `default`, the planner took 49.40 µs/call versus 141.64 µs/call and saved 44.92% paired GPU energy (95% interval [43.86%, 46.45%]). In the published replay-matched whole comparison at 81ea1ee, the split saved +8.70% ([+7.00%, +9.20%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
