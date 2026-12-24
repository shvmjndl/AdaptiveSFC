# SFC vocabulary sampler comparison

The 25 benchmark runs used Qwen3-0.6B, a 4-bit generator, a BF16 trainer, an eight-round lag, and a learning rate of `5e-6`. Each configuration ran for 64 rounds across five paired seeds.

## Results

All five configurations started at 58 correct answers out of 96.

| Sampler | Final solves / 96 ↑ | Mean across checks ↑ | Sustained drops ↓ | Bytes/token ↓ | Local training time ↓ |
|---|---:|---:|---:|---:|---:|
| SFC hf blog head + sampled tail | 49.4 | 51.1 | 1/5 | 61.00 | 1,358 s |
| Top-128 + modeled tail | **50.0** | **51.4** | **0/5** | 1,024.00 | 1,471 s |
| MC-128 | 49.6 | 51.1 | 2/5 | 512.00 | 1,319 s |
| Adaptive 2/4/8 (OUR) | 49.4 | 51.0 | **0/5** | 19.12 | **1,263 s** |
| Adaptive 2/4/8 + skip (OUR) | 49.4 | 51.0 | **0/5** | **7.27** | 1,583 s |

A sustained drop means two consecutive post-training checks at 48/96 or below. Bytes per token count only the vocabulary packets, averaged over all generated tokens. Local training time totals all five seeds and excludes evaluation. The configurations ran in sequence, so timing reflects local conditions during each run.

## Conclusion

- Adaptive 2/4/8 (OUR) averaged **49.4/96**, within **0.6 solves** of Top-128. Both had **zero sustained drops across five seeds**. The SFC hf blog sampler had one, and MC-128 had two.
- Adaptive 2/4/8 (OUR) sent **19.12 bytes per token**, about **98% fewer** than Top-128 and **69% fewer** than the SFC hf blog sampler. It took about **14% less local training time** than Top-128 in this sweep.
- Adaptive 2/4/8 + skip (OUR) matched the regular Adaptive scores at every check and sent **7.27 bytes per token**, a further **62% reduction**. It took about **25% longer** than regular Adaptive locally.
- All runs finished below their starting score of **58/96**.

[Per-seed results and logs](benchmark) · [Training setup and reproduction commands](../README.md#reproduce-the-comparison)
