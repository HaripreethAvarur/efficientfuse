# ddpm_attention/b16

This case tested one attention block from the CIFAR-10 DDPM U-Net with the BF16 `hidden_states` input shaped `[16, 256, 16, 16]`. The split replayed the regions `[group_norm + qkv_proj]`, `[attention]`, `[out_proj+residual]` in order. Against stock `max-autotune`, the planner took 152.71 µs/call versus 235.79 µs/call and saved 24.84% paired GPU energy (95% interval [23.41%, 25.26%]). In the published replay-matched whole comparison at 81ea1ee, the split saved +5.10% ([+4.00%, +6.40%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
