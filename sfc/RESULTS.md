# SFC vocabulary sampler comparison

Qwen3-0.6B on Countdown with a 4-bit generator, BF16 trainer, an eight-round rollout delay, and learning rate 2e-5. All five configurations started from the same adapter and ran for 64 rounds on five paired seeds. Held-out evaluation started at 58/96 and was repeated every eight rounds.

| Sampler | Final solves / 96 | Mean solves across checks | Seeds with sustained drops | Bytes per token | Local training time, five seeds |
|---|---:|---:|---:|---:|---:|
| Blog head + sampled tail | 46.2 | 46.0 | 4/5 | 61 | 1,120 s |
| Top-128 + modeled tail | 48.8 | 47.2 | 4/5 | 1,024 | 1,171 s |
| MC-128 | 48.6 | 46.2 | 4/5 | 512 | 1,081 s |
| Adaptive 2/4/8 | 48.2 | 46.4 | 4/5 | 18.33 | 1,178 s |
| Adaptive 2/4/8 + skip | 48.2 | 46.4 | 4/5 | 4.90 | 1,277 s |

A sustained drop means two successive post-training checks at or below 48/96. Local time excludes evaluation and network transfer. Bytes cover vocabulary packets and are averaged over all generated tokens. Adaptive sends 70% fewer packet bytes than the blog sampler. Skipping groups with identical rewards reduced packet bytes by another 73% and gave identical updates and held-out scores across all five seeds. Only adaptive was tested with skipping. The experiment shows bandwidth savings and similar training outcomes on this setup. It gives no clear training stability or speed improvement. Peak memory was not measured.

[Per-seed results, protocols, and logs](grpo_sfc/long_stability) · [Fixed-prefix estimator results](grpo_sfc/adaptive_stability_replay.json) · [Earlier results and archived logs](archive/completed-runs.zip)

## Run a configuration

Use the downloaded model and Countdown data from the project root.

```sh
.venv/bin/python -u sfc/countdown_grpo.py \
  --method sfc-top-adaptive --steps 64 --eval-every 8 --seed 0 \
  --quantized-rollout --lag 8 --lr 2e-5 \
  --start-adapter sfc/countdown_grpo.safetensors \
  --output sfc/reproduction/seed0-adaptive.json
```

Use `sfc-head` for the blog sampler, `sfc-top128` for Top-128, or `sfc-iid128` for MC-128. Add `--skip-zero-groups` to `sfc-top-adaptive` for adaptive with skipped packets. Use seeds 0 through 4 and a different output path for each run.

Run `.venv/bin/python sfc/status.py` to summarize all 25 long runs. Run `.venv/bin/python sfc/stability_replay.py` to replay the fixed-prefix comparison.
