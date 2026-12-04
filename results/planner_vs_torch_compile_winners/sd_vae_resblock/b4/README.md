# sd_vae_resblock/b4

This case tested one Stable Diffusion VAE decoder residual block with the BF16 `input_tensor` input shaped `[4, 512, 64, 64]`. The split replayed the regions `[norm1+silu + conv1]`, `[norm2+silu + conv2+add]` in order. Against stock `max-autotune-no-cudagraphs`, the planner took 1760.65 µs/call versus 1798.40 µs/call and saved 2.23% paired GPU energy (95% interval [1.95%, 4.11%]). In the published replay-matched whole comparison at 81ea1ee, the split saved +1.30% ([+1.00%, +2.20%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
