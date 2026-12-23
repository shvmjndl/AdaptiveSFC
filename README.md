# Adaptive SFC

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

Each row in the [Countdown dataset](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4/tree/408f70d177020686d34a56bba5952feb45aaaee4) provides the numbers and target. We kept puzzles with three integers from 1 to 20 that can be solved by addition and subtraction, and removed duplicates. The split has **1,042 training puzzles** and **48 held-out puzzles**. A set of input numbers in the held-out split never appears in training, even with a different target.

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

### 3. Run all five configurations

- All runs start from the [included GRPO adapter](sfc/countdown_grpo.safetensors) with a fresh Adam optimizer. LoRA uses rank 8 and scale 8 on the query and value projections of the last four layers. Generator linear layers use 4-bit quantization with groups of 64. Sampling temperature is 0.8.
- The commands run **25 jobs**. The original training rounds took about **97 minutes** in total, plus evaluation time. Each job saves a JSON result, a text log, and a checkpoint under `sfc/reproduction/`. Shell output goes to the log so it can be read while the job runs.
- The original sweep alternated the order of the SFC hf blog and Adaptive 2/4/8 (OUR) runs across seeds. It then ran Top-128, MC-128, and Adaptive 2/4/8 + skip (OUR) in separate sweeps. The commands below follow that order. Local timings depend on hardware and system load.

```sh
(
set -e
mkdir -p sfc/reproduction

run_one() {
  seed="$1"
  sampler="$2"
  shift 2
  folder="sfc/reproduction/seed${seed}-${sampler}"
  echo "Running seed $seed, $sampler"
  python -u sfc/countdown_grpo.py \
    --start-adapter sfc/countdown_grpo.safetensors \
    --quantized-rollout --lag 8 --lr 2e-5 \
    --steps 64 --seed "$seed" --prompts 3 --group 8 --epochs 2 \
    --limit 32 --temperature 0.8 \
    --eval-every 8 --eval-rows 48 --eval-samples 2 \
    --output "$folder.json" "$@" > "$folder.log" 2>&1
}

for seed in 0 1 2 3 4; do
  if [ "$((seed % 2))" -eq 0 ]; then
    run_one "$seed" sfc-head --method sfc-head
    run_one "$seed" sfc-top-adaptive --method sfc-top-adaptive
  else
    run_one "$seed" sfc-top-adaptive --method sfc-top-adaptive
    run_one "$seed" sfc-head --method sfc-head
  fi
done

for sampler in sfc-top128 sfc-iid128; do
  for seed in 0 1 2 3 4; do
    run_one "$seed" "$sampler" --method "$sampler"
  done
done

for seed in 0 1 2 3 4; do
  run_one "$seed" adaptive-skip --method sfc-top-adaptive --skip-zero-groups
done

python sfc/status.py sfc/reproduction
)
```

### 4. Rebuild the results table

- The script below works with the [included results and logs](sfc/grpo_sfc/long_stability) or with a fresh sweep. Pass `sfc/reproduction` in place of `sfc/grpo_sfc/long_stability` to summarize your own runs.
- The final score averages round 64 across seeds. The mean across checks averages rounds 8 through 64. Bytes per token divide the total packet bytes by the total generated tokens across all five seeds. Local time sums the measured round times across the five seeds.

```sh
python - sfc/grpo_sfc/long_stability <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

root = Path(sys.argv[1])
methods = {
    "sfc-head": "SFC hf blog head + sampled tail",
    "sfc-top128": "Top-128 + modeled tail",
    "sfc-iid128": "MC-128",
    "sfc-top-adaptive": "Adaptive 2/4/8 (OUR)",
    "adaptive-skip": "Adaptive 2/4/8 + skip (OUR)",
}
print("| Sampler | Final solves / 96 | Mean across checks | Sustained drops | Bytes/token | Local training time ↓ |")
print("|---|---:|---:|---:|---:|---:|")
for suffix, label in methods.items():
    runs = [json.loads(p.read_text()) for p in sorted(root.rglob(f"seed*-{suffix}.json"))]
    assert sorted(run["settings"]["seed"] for run in runs) == list(range(5)), label
    assert all([e["round"] for e in run["evaluations"]] == list(range(0, 65, 8)) for run in runs), label
    checks = [[e["solves"] for e in run["evaluations"][1:]] for run in runs]
    rounds = [r for run in runs for r in run["rounds"]]
    drops = sum(any(a <= 48 and b <= 48 for a, b in zip(s, s[1:])) for s in checks)
    packet_bytes = sum(r["shadow_bytes"] for r in rounds)
    tokens = sum(r["tokens"] for r in rounds)
    seconds = sum(r["round_seconds"] for r in rounds)
    print(f"| {label} | {mean(s[-1] for s in checks):.1f} | "
          f"{mean(mean(s) for s in checks):.1f} | {drops}/5 | "
          f"{packet_bytes / tokens:,.2f} | {seconds:,.0f} s |")
PY
```

### 5. Reproduce the fixed-prefix test

- This test holds the generator and trainer fixed. It uses the starting adapter for the 4-bit generator and the included round-64, seed-0 SFC hf blog checkpoint for the BF16 trainer.
- It checks **384 token positions**, samples the SFC hf blog tail **64 times per position**, and compares the estimated score center against the full vocabulary. The saved report contains mean error, 95th-percentile error, maximum observed error, draw variance, and packet bytes. [Saved fixed-prefix results](sfc/grpo_sfc/adaptive_stability_replay.json)

```sh
mkdir -p sfc/reproduction
python sfc/stability_replay.py --output sfc/reproduction/fixed-prefix.json
```
