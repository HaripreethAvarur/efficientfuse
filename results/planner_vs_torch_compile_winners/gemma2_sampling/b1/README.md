# gemma2_sampling/b1

This case tested Gemma 2 logit soft-capping, temperature scaling, and sampling softmax with the BF16 `logits` input shaped `[1, 256000]`. The split replayed the regions `[softcap + temperature]`, `[softmax]` in order. Against stock `default`, the planner took 32.15 µs/call versus 135.85 µs/call and saved 73.13% paired GPU energy (95% interval [71.99%, 74.41%]). In the published replay-matched whole comparison at 81ea1ee, the split saved +7.90% ([+7.50%, +9.50%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
