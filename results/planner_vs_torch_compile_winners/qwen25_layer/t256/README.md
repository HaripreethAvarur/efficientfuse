# qwen25_layer/t256

This case tested one Qwen 2.5 0.5B decoder layer with the BF16 `hidden_states` input shaped `[1, 256, 896]`. The split replayed the regions `[attention + norm + gate_up]`, `[down]`, `[residual]` in order. Against stock `max-autotune`, the planner took 168.88 µs/call versus 490.93 µs/call and saved 41.78% paired GPU energy (95% interval [41.17%, 42.92%]). In the relaxed validation against replay-matched whole, the split saved +4.89% ([+4.60%, +5.08%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
