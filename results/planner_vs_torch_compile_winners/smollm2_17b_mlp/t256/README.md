# smollm2_17b_mlp/t256

This case tested the post-attention normalization, MLP, and residual half of a SmolLM2 1.7B layer with the BF16 `hidden_states` input shaped `[1, 256, 2048]`. The split replayed the regions `[norm + gate_up]`, `[down]`, `[residual]` in order. Against stock `max-autotune-no-cudagraphs`, the planner took 307.18 µs/call versus 325.79 µs/call and saved 5.67% paired GPU energy (95% interval [4.61%, 6.95%]). In the relaxed validation against replay-matched whole, the estimate was inconclusive at +0.21% ([-1.48%, +0.79%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
