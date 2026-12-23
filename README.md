# SFC vocabulary sampling

Score Function Centering (SFC) uses the generator’s token probabilities to adjust the trainer’s update. At each position, the generator has a probability for every possible next token. Sending that full list would be expensive, so each sampler sends a small packet that helps the trainer estimate it.

## How the samplers work

The **head** is the set of most likely next tokens. The **tail** is everything else.

| Sampler | What it sends and how it fills in the rest |
|---|---|
| SFC hf blog head + sampled tail | Sends the five most likely tokens and their probabilities, plus five random draws from the tail. Each draw represents an equal share of the remaining probability. |
| Top-128 + modeled tail | Sends the 128 most likely tokens and their probabilities. The trainer divides the remaining probability among the other tokens using its own predictions. |
| MC-128 | Makes 128 independent draws from the full vocabulary and sends only the token IDs. Each draw counts equally, including repeats. |
| Adaptive 2/4/8 (OUR) | Sends the top two tokens if they cover at least 99.9% of the generator’s probability. Otherwise it tries four, then falls back to eight. The trainer fills in the tail using its own predictions. |
| Adaptive 2/4/8 + skip (OUR) | Uses Adaptive 2/4/8 (OUR). If every answer in a group gets the same reward, the group contributes no training update and sends no vocabulary packets. |

For example, if the top two tokens have a combined probability of 99.95%, Adaptive 2/4/8 (OUR) sends just those two. The trainer uses its own probabilities to divide the remaining 0.05% among the other tokens.

## Training task and data

The model solves **Countdown arithmetic puzzles**. It gets three integers and a target, then writes one expression that reaches the target using each given number exactly once. For example, given `4, 7, 9` and a target of `12`, it could answer `7 + 9 - 4`.

Each row in the [Countdown dataset](data/countdown/README.md) provides the numbers and target. We kept puzzles with three integers from 1 to 20 that can be solved by addition and subtraction, and removed duplicates. The split has **1,042 training puzzles** and **48 held-out puzzles**. A set of input numbers in the held-out split never appears in training, even with a different target.

During training, an arithmetic checker gives **1** for a valid solution and **0** otherwise. The model learns from the rewards on its own generated answers.

## Training setup

- **Model.** Every sampler started from the same Qwen3-0.6B checkpoint. We updated only small LoRA adapters in the last four layers.
- **Generator and trainer.** A 4-bit copy generated answers using adapter weights up to eight rounds old. A BF16 trainer used the current weights. This simulates a delayed generator on one Mac.
- **Each round.** The generator wrote eight answers per puzzle for three puzzles, with up to 32 tokens per answer. Rewards were compared within each group of eight answers. Only groups with both correct and incorrect answers contributed to the update. The trainer made two passes over the round’s answers using SFC and Adam at a learning rate of `2e-5`.
- **Evaluation.** Each sampler ran for 64 rounds on the same five seeds. We tested the trainer before training and every eight rounds, with two attempts per held-out puzzle for **96 attempts per check**.

## Results

All five configurations started at 58 correct answers out of 96.

| Sampler | Final solves / 96 | Mean solves across checks | Seeds with sustained drops | Bytes per token | Local training time ↓ |
|---|---:|---:|---:|---: | ---: |
| SFC hf blog head + sampled tail | 46.2 | 46.0 | 4/5 | 61 | 1,120 s |
| Top-128 + modeled tail | 48.8 | 47.2 | 4/5 | 1,024 | 1,171 s |
| MC-128 | 48.6 | 46.2 | 4/5 | 512 | 1,081 s |
| Adaptive 2/4/8 (OUR) | 48.2 | 46.4 | 4/5 | 18.33 | 1,178 s |
| Adaptive 2/4/8 + skip (OUR) | 48.2 | 46.4 | 4/5 | 4.90 | 1,277 s |

A sustained drop means two consecutive post-training checks at 48/96 or below. Bytes per token count only the vocabulary packets, averaged over all generated tokens. Local training time totals all five seeds and excludes evaluation.

## Conclusion

- **Similar training results.** Adaptive 2/4/8 (OUR) averaged **48.2/96** at the final check, within **0.6 solves** of Top-128, the strongest reference we tested.
- **Same stability on our measure.** Adaptive 2/4/8 (OUR) and Top-128 both had sustained drops on **4 of 5 seeds**.
- **Far fewer bytes.** Adaptive 2/4/8 (OUR) sent **18.33 bytes per token**, about **98% fewer** than Top-128 and **70% fewer** than the SFC hf blog sampler. Local training time was within **1%** of Top-128 on this benchmark.
- **Skipping saves more bytes.** Adaptive 2/4/8 + skip (OUR) sent **4.90 bytes per token** with identical updates and scores, and took about **8% longer** than Adaptive 2/4/8 (OUR) locally.

## Reproduce the comparison

See the [run commands and experiment notes](sfc/RESULTS.md) and the [per-seed results and logs](sfc/grpo_sfc/long_stability).
