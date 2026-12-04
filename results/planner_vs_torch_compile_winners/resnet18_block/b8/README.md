# resnet18_block/b8

This case tested one ImageNet ResNet-18 residual block with the BF16 `x` input shaped `[8, 64, 56, 56]`. The fully separate plan put `[conv1]`, `[bn1+relu]`, `[conv2]`, and `[bn2+add+relu]` in four regions. Against stock `max-autotune-no-cudagraphs`, the planner took 104.03 µs/call versus 167.49 µs/call and saved 33.13% paired GPU energy (95% interval [32.90%, 34.72%]). In the relaxed validation against replay-matched whole, the split saved +32.30% ([+31.76%, +32.42%]).

[Readings](readings.csv) · [All cases](../../README.md)

![Runtime versus GPU energy for this case](runtime_vs_energy.png)
