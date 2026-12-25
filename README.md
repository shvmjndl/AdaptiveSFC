# Adaptive SFC

Score Function Centering (SFC) uses the generator’s token probabilities to adjust the trainer’s update. At each position, the generator has a probability for every possible next token. Sending that full list would be expensive, so each sampler sends a small packet that helps the trainer estimate it.

**Adaptive 2/4/8 (OUR) cut vocabulary bandwidth by 98% versus Top-128, had the fastest local training time of all seven configurations, and tied for the fewest sustained drops.** It finished within 0.6 held-out solves of Top-128 across five paired Countdown seeds.

## How the samplers work

The **head** is the set of most likely next tokens. The **tail** is everything else.

| Sampler | What it sends and how it fills in the rest |
|---|---|
| SFC hf blog head + sampled tail | Sends the five most likely tokens and their probabilities, plus five random draws from the tail. Each draw represents an equal share of the remaining probability. |
| Top-128 + modeled tail | Sends the 128 most likely tokens and their probabilities. The trainer divides the remaining probability among the other tokens using its own predictions. |
| Fixed Top-4 and Top-8 | Always send exactly four or eight probabilities. They use the same packet format and trainer-modeled tail as Adaptive. |
| MC-128 | Makes 128 independent draws from the full vocabulary and sends only the token IDs. Each draw counts equally, including repeats. |
| Adaptive 2/4/8 (OUR) | Sends the top two tokens if they cover at least 99.9% of the generator’s probability. Otherwise it tries four, then falls back to eight. The trainer fills in the tail using its own predictions. |
| Adaptive 2/4/8 + skip (OUR) | Uses Adaptive 2/4/8 (OUR). If every answer in a group gets the same reward, the group contributes no training update and sends no vocabulary packets. |

For example, if the top two tokens have a combined probability of 99.95%, Adaptive 2/4/8 (OUR) sends just those two. The trainer uses its own probabilities to divide the remaining 0.05% among the other tokens.

### Baseline references

- **SFC hf blog head + sampled tail.** Our benchmark uses five exact head tokens and five independent tail draws, following the blog’s head-and-tail approach. [Yihua Zhang’s SFC blog](https://huggingface.co/blog/NormalUhr/sfc)
- **Top-128 + modeled tail.** Our implementation follows Marek and Ryabinin’s method of keeping the top 128 sampler probabilities and filling the tail with the trainer’s probabilities, rescaled to the sampler’s remaining mass. [Paper](https://arxiv.org/abs/2609.20807) · [Reference implementation](https://github.com/martin-marek/score-centering)
- **MC-128.** We implemented the blog’s plain Monte Carlo estimator with 128 independent draws from the full vocabulary. The 128-draw budget is our benchmark setting. [Monte Carlo estimator in the SFC blog](https://huggingface.co/blog/NormalUhr/sfc)

## Training task and data

The model solves **Countdown arithmetic puzzles**. It gets three integers and a target, then writes one expression that reaches the target using each given number exactly once. For example, given `4, 7, 9` and a target of `12`, it could answer `7 + 9 - 4`.

Each row in the [Countdown dataset](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4/tree/408f70d177020686d34a56bba5952feb45aaaee4) provides the numbers and target. We kept puzzles with three integers from 1 to 20 that can be solved by addition and subtraction, and removed duplicates. The split has **1,042 training puzzles** and **48 held-out puzzles**. A set of input numbers in the held-out split never appears in training, even with a different target.

During training, an arithmetic checker gives **1** for a valid solution and **0** otherwise. The model learns from the rewards on its own generated answers.

## Training setup

- **Model.** Every sampler started from the same Qwen3-0.6B checkpoint. We updated only small LoRA adapters in the last four layers.
- **Generator and trainer.** A 4-bit copy generated answers using adapter weights up to eight rounds old. A BF16 trainer used the current weights. This simulates a delayed generator on one Mac.
- **Each round.** The generator wrote eight answers per puzzle for three puzzles, with up to 32 tokens per answer. Rewards were compared within each group of eight answers. Only groups with both correct and incorrect answers contributed to the update. The trainer made two passes over the round’s answers using SFC and Adam at a learning rate of `5e-6`.
- **Evaluation.** Each sampler ran for 64 rounds on the same five seeds. We tested the trainer before training and every eight rounds, with two attempts per held-out puzzle for **96 attempts per check**.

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

## Reproduce the comparison

### 1. Set up Python

- The benchmark ran on an Apple M5 MacBook Air with 16 GB of unified memory and macOS 26.6.2. The runner uses MLX with Metal.
- From the repository root, create a Python 3.12 environment. These are the main package versions used in the runs.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install mlx==0.33.0 mlx-metal==0.33.0 mlx-lm==0.32.2 \
  numpy==2.5.5 pyarrow==27.0.0 huggingface_hub==2.8.0 \
  transformers==5.27.1 tokenizers==0.23.3 safetensors==0.8.0
python -c 'import mlx.core as mx; print(mx.metal.is_available())'
```

### 2. Download the exact model and data

- The commands pin the original Hugging Face revisions. Run them from the repository root so the files land where the runner expects them. [Qwen3-0.6B model revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

```sh
hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --local-dir models/Qwen3-0.6B

hf download Jiayi-Pan/Countdown-Tasks-3to4 data/train-00000-of-00001.parquet \
  --repo-type dataset --revision 408f70d177020686d34a56bba5952feb45aaaee4 \
  --local-dir data/countdown
```

- The source file has **490,364 rows** with `nums` and `target` fields. The runner filters the rows in memory. It removes the two number triples used as prompt examples (`2, 5, 8` and `1, 6, 9`) and deduplicates by sorted numbers and target.
- The runner uses a fixed **data split seed of 391**. It sorts the unique number triples, shuffles them, reserves 64 triples, then takes 48 puzzles from those triples for evaluation. The remaining triples give 1,042 training puzzles. The five training seeds all use this same split.
- Verify the download and split with these commands. The Parquet SHA-256 should be `a1b37bea0f439c858b11b908daa682e521f13f9592f1866b08650f58b730d126`.

```sh
shasum -a 256 data/countdown/data/train-00000-of-00001.parquet
PYTHONPATH=sfc python - <<'PY'
from countdown_grpo import split_data

train, held = split_data(391)
assert (len(train), len(held)) == (1042, 48)
assert {tuple(row["nums"]) for row in train}.isdisjoint(
    tuple(row["nums"]) for row in held
)
print(f"{len(train)} training puzzles, {len(held)} held-out puzzles")
PY
```

### 3. Run all seven configurations

- All runs start from the [included GRPO adapter](sfc/countdown_grpo.safetensors) with a fresh Adam optimizer. LoRA uses rank 8 and scale 8 on the query and value projections of the last four layers. Generator linear layers use 4-bit quantization with groups of 64. Sampling temperature is 0.8. The benchmark uses the command settings below with importance weighting disabled.
- The sweep ran **35 jobs**, taking about **160 minutes of training** plus evaluation. Each job saves a JSON result, a text log, and a checkpoint under `sfc/reproduction/benchmark/`.
- Regular Adaptive ran across all five seeds first. The four original baselines and variants followed, then the fixed Top-4 and Top-8 runs. The commands below follow that order. Local timings depend on hardware and system load.

```sh
(
set -e
mkdir -p sfc/reproduction/benchmark

run_one() {
  seed="$1"
  sampler="$2"
  shift 2
  folder="sfc/reproduction/benchmark/seed${seed}-${sampler}"
  echo "Running seed $seed, $sampler"
  python -u sfc/countdown_grpo.py \
    --start-adapter sfc/countdown_grpo.safetensors \
    --quantized-rollout --lag 8 --lr 5e-6 \
    --steps 64 --seed "$seed" --prompts 3 --group 8 --epochs 2 \
    --limit 32 --temperature 0.8 \
    --eval-every 8 --eval-rows 48 --eval-samples 2 \
    --output "$folder.json" "$@" > "$folder.log" 2>&1
}

for seed in 0 1 2 3 4; do
  run_one "$seed" sfc-top-adaptive --method sfc-top-adaptive
done

for seed in 0 1 2 3 4; do
  run_one "$seed" sfc-head --method sfc-head
  run_one "$seed" sfc-top128 --method sfc-top128
  run_one "$seed" sfc-iid128 --method sfc-iid128
  run_one "$seed" adaptive-skip --method sfc-top-adaptive --skip-zero-groups
done

for seed in 0 1 2 3 4; do
  run_one "$seed" sfc-top4 --method sfc-top4
  run_one "$seed" sfc-top8 --method sfc-top8
done

python sfc/status.py sfc/reproduction/benchmark
)
```

### 4. Rebuild the results table

- The script below works with the [included results and logs](sfc/benchmark) or with a fresh sweep. Pass `sfc/reproduction/benchmark` in place of `sfc/benchmark` to summarize your own runs.
- The final score averages round 64 across seeds. The mean across checks averages rounds 8 through 64. Bytes per token divide the total packet bytes by the total generated tokens across all five seeds. Local time sums the measured round times across the five seeds.

```sh
python - sfc/benchmark <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
methods = {
    "sfc-head": "SFC hf blog head + sampled tail",
    "sfc-top128": "Top-128 + modeled tail",
    "sfc-iid128": "MC-128",
    "sfc-top4": "Fixed Top-4 + modeled tail",
    "sfc-top8": "Fixed Top-8 + modeled tail",
    "sfc-top-adaptive": "Adaptive 2/4/8 (OUR)",
    "adaptive-skip": "Adaptive 2/4/8 + skip (OUR)",
}
print("| Sampler | Final solves / 96 ↑ | Mean across checks ↑ | Sustained drops ↓ | Bytes/token ↓ | Local training time ↓ |")
print("|---|---:|---:|---:|---:|---:|")
rows = []
for suffix, label in methods.items():
    runs = [json.loads(p.read_text()) for p in sorted(root.glob(f"seed*-{suffix}.json"))]
    assert sorted(run["settings"]["seed"] for run in runs) == list(range(5)), label
    assert all([e["round"] for e in run["evaluations"]] == list(range(0, 65, 8)) for run in runs), label
    checks = [[e["solves"] for e in run["evaluations"][1:]] for run in runs]
    rounds = [r for run in runs for r in run["rounds"]]
    drops = sum(any(a <= 48 and b <= 48 for a, b in zip(s, s[1:])) for s in checks)
    packet_bytes = sum(r["shadow_bytes"] for r in rounds)
    tokens = sum(r["tokens"] for r in rounds)
    seconds = sum(r["round_seconds"] for r in rounds)
    rows.append((label, (mean(s[-1] for s in checks), mean(mean(s) for s in checks),
                         drops, packet_bytes / tokens, seconds)))

best = [choose(values) for choose, values in zip(
    (max, max, min, min, min), zip(*(values for _, values in rows))
)]
formats = (".1f", ".1f", "d", ",.2f", ",.0f")
units = ("", "", "/5", "", " s")
for label, values in rows:
    cells = [format(value, spec) + unit for value, spec, unit in zip(values, formats, units)]
    cells = [f"**{cell}**" if value == winner else cell
             for cell, value, winner in zip(cells, values, best)]
    print("| " + " | ".join([label, *cells]) + " |")
PY
```
