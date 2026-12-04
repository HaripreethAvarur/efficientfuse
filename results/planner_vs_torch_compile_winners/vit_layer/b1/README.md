# vit_layer/b1

This case tested one ViT-B/16 encoder layer with the BF16 `hidden_states` input shaped `[1, 197, 768]`. The split replayed the regions `[attn+norm]`, `[fc1 + act]`, `[fc2]`, `[residual]` in order. Against stock `reduce-overhead`, the planner took 99.24 µs/call versus 231.50 µs/call and saved 31.48% paired GPU energy (95% interval [29.83%, 32.98%]). In the relaxed validation against replay-matched whole, the split saved +6.10% ([+4.93%, +7.09%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
