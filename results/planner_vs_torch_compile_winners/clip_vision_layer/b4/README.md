# clip_vision_layer/b4

This case tested one CLIP ViT-B/32 vision encoder layer with the BF16 `hidden_states` input shaped `[4, 50, 768]`. The split replayed the regions `[attn+norm + fc1 + act]`, `[fc2]`, `[residual]` in order. Against stock `reduce-overhead`, the planner took 90.99 µs/call versus 228.61 µs/call and saved 30.32% paired GPU energy (95% interval [28.95%, 30.96%]). In the relaxed validation against replay-matched whole, the split saved +4.50% ([+3.90%, +6.14%]).

The published 5% table pick is `p0011_graph`. The raw decision records `p1011_graph`. This folder follows the published table pick used in the stock comparison.

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
