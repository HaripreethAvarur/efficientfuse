# gpt2_block/t256

This case tested one GPT-2 decoder block with the BF16 `hidden_states` input shaped `[1, 256, 768]`. The split replayed the regions `[attn+norm]`, `[fc1 + act]`, `[fc2]`, `[residual]` in order. Against stock `reduce-overhead`, the planner took 90.60 µs/call versus 491.33 µs/call and saved 61.24% paired GPU energy (95% interval [60.40%, 62.71%]). In the relaxed validation against replay-matched whole, the estimate was inconclusive at -0.12% ([-2.71%, +2.10%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
