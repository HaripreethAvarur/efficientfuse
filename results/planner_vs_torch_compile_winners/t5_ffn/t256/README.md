# t5_ffn/t256

This case tested the feed-forward sublayer of a FLAN-T5-Small encoder block with the BF16 `hidden_states` input shaped `[1, 256, 512]`. The split replayed the regions `[norm+gate + act + up]`, `[down]`, `[residual]` in order. Against stock `max-autotune-no-cudagraphs`, the planner took 37.24 µs/call versus 183.16 µs/call and saved 56.79% paired GPU energy (95% interval [55.55%, 57.32%]). In the relaxed validation against replay-matched whole, the split used more energy, with a saving of -4.80% ([-6.96%, -2.96%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
