# SFC vocabulary sampler comparison

The 35 benchmark runs used Qwen3-0.6B, a 4-bit generator, a BF16 trainer, an eight-round lag, and a learning rate of `5e-6`. Each configuration ran for 64 rounds across five paired seeds.

## Results

All seven configurations started at 58 correct answers out of 96.

| Sampler | Final solves / 96 ↑ | Mean across checks ↑ | Sustained drops ↓ | Bytes/token ↓ | Local training time ↓ |
|---|---:|---:|---:|---:|---:|
| SFC hf blog head + sampled tail | 49.4 | 51.1 | 1/5 | 61.00 | 1,358 s |
| Top-128 + modeled tail | **50.0** | **51.4** | **0/5** | 1,024.00 | 1,471 s |
| MC-128 | 49.6 | 51.1 | 2/5 | 512.00 | 1,319 s |
| Fixed Top-4 + modeled tail | 49.6 | 50.9 | **0/5** | 29.00 | 1,290 s |
| Fixed Top-8 + modeled tail | 49.0 | 50.8 | 2/5 | 57.00 | 1,307 s |
| Adaptive 2/4/8 (OUR) | 49.4 | 51.0 | **0/5** | 19.12 | **1,263 s** |
| Adaptive 2/4/8 + skip (OUR) | 49.4 | 51.0 | **0/5** | **7.27** | 1,583 s |

A sustained drop means two consecutive post-training checks at 48/96 or below. Bytes per token count only the vocabulary packets, averaged over all generated tokens. Local training time totals all five seeds and excludes evaluation. The configurations ran in sequence, so timing reflects local conditions during each run.

## Conclusion

- **Fastest local training.** Adaptive 2/4/8 (OUR) took **1,263 seconds** across five seeds, about **14% less time** than Top-128. It sent **19.12 bytes per token**, compared with **1,024** for Top-128 and **61** for the SFC hf blog sampler.
- **Tied for best stability.** Adaptive 2/4/8 (OUR), Adaptive 2/4/8 + skip (OUR), and Top-128 all had **zero sustained drops**. The SFC hf blog sampler had one and MC-128 had two.
- **Close held-out scores.** Adaptive 2/4/8 (OUR) averaged **49.4/96** at round 64, tying the SFC hf blog sampler and finishing **0.2 solves** behind MC-128 and **0.6** behind Top-128.
- **Smaller packets than fixed heads.** Adaptive 2/4/8 (OUR) used **34% fewer bytes** than fixed Top-4, with **0/5 sustained drops** for both and a final mean within **0.2 solves**. It used **66% fewer bytes** than fixed Top-8 and had fewer sustained drops (**0/5 vs. 2/5**).
- **Lowest bandwidth with skipping.** Adaptive 2/4/8 + skip (OUR) sent just **7.27 bytes per token** and matched regular Adaptive at every held-out check. It took about **25% longer** locally.

[Per-seed results and logs](benchmark) · [Training setup and reproduction commands](../README.md#reproduce-the-comparison)
