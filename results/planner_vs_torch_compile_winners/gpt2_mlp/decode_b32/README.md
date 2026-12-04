# gpt2_mlp/decode_b32

This case tested the GPT-2 decoder block’s MLP with the BF16 `hidden_states` input shaped `[32, 1, 768]`. The split replayed the regions `[c_fc + act]`, `[c_proj]` in order. Against stock `max-autotune-no-cudagraphs`, the planner took 63.61 µs/call versus 202.82 µs/call and saved 55.99% paired GPU energy (95% interval [54.17%, 57.11%]). In the relaxed validation against replay-matched whole, the split used more energy, with a saving of -6.81% ([-10.29%, -4.80%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
