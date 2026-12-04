# gpt2_mlp/t256

This case tested the GPT-2 decoder block’s MLP with the BF16 `hidden_states` input shaped `[1, 256, 768]`. The split replayed the regions `[c_fc + act]`, `[c_proj]` in order. Against stock `max-autotune-no-cudagraphs`, the planner took 63.77 µs/call versus 204.51 µs/call and saved 43.86% paired GPU energy (95% interval [43.04%, 44.44%]). In the relaxed validation against replay-matched whole, the split used more energy, with a saving of -6.84% ([-8.45%, -5.86%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
