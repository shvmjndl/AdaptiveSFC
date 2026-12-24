"""Train and compare SFC samplers on three-number Countdown puzzles."""

import argparse
import ast
import json
import operator
import re
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pyarrow.parquet as pq
from countdown_rl import microbatch_gradient, restore_checkpoint, save_checkpoint
from mlx import nn
from mlx.utils import tree_unflatten
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.tuner.lora import LoRALinear
from sampler import METHODS, shadow_packet

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/Qwen3-0.6B"
DATA = ROOT / "data/countdown/data/train-00000-of-00001.parquet"


OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def expression_value(node, numbers):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        numbers.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](
            expression_value(node.left, numbers), expression_value(node.right, numbers)
        )
    raise ValueError("Only integers and basic arithmetic are allowed")


def correct(answer, row):
    lines = [line.strip("$\x60 \t") for line in answer.splitlines()]
    expr = next((line for line in reversed(lines) if line), "")
    if "=" in expr:
        expr, result = expr.rsplit("=", 1)
        if result.strip() != str(row["target"]):
            return False
    if len(expr) > 200 or not re.fullmatch(r"[0-9+*/() \t-]+", expr):
        return False
    numbers = []
    try:
        value = expression_value(ast.parse(expr.strip(), mode="eval").body, numbers)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return False
    return value == row["target"] and Counter(numbers) == Counter(row["nums"])


def exact_reward(answer, row):
    tagged = re.findall(r"<answer>\s*(.*?)\s*</answer>", answer, flags=re.DOTALL)
    lines = tagged[-1].splitlines() if tagged else answer.splitlines()
    for line in reversed(lines):
        candidate = line.strip()
        if candidate in ("", "text", "math", "$$", r"\]", r"\)"):
            continue
        if re.fullmatch(r"`{3}(?:text|math)?", candidate):
            continue
        candidate = re.sub(
            r"^(?:final (?:answer|expression)|answer|expression)\s*:\s*",
            "",
            candidate,
            flags=re.IGNORECASE,
        )
        for left, right in (
            ("**", "**"),
            ("`", "`"),
            ("$", "$"),
            (r"\(", r"\)"),
            (r"\[", r"\]"),
        ):
            if candidate.startswith(left) and candidate.endswith(right):
                candidate = candidate[len(left) : -len(right)].strip()
        candidate = re.sub(r"^\\boxed\{([^{}]+)\}$", r"\1", candidate)
        candidate = candidate.translate(str.maketrans("×÷−", "*/-"))
        if candidate.count("=") == 1:
            left, right = (half.strip() for half in candidate.split("="))
            if left == str(row["target"]):
                candidate = right
        return int(correct(candidate, row))
    return 0


def split_data(seed):
    table = pq.read_table(DATA)
    unique = {}
    for row in table.to_pylist():
        nums = sorted(row["nums"])
        target = row["target"]
        if len(nums) != 3 or not 1 <= min(nums) <= max(nums) <= 20:
            continue
        if tuple(nums) in {(2, 5, 8), (1, 6, 9)}:
            continue
        total = sum(nums)
        if target == total or any(target == total - 2 * n for n in nums):
            unique[tuple(nums), target] = {"nums": nums, "target": target}
    # Separate by operand multiset so the holdout never repeats a training triple.
    triples = sorted({nums for nums, _ in unique})
    rng = np.random.default_rng(seed)
    held_triples = {triples[i] for i in rng.permutation(len(triples))[:64]}
    train = [row for (nums, _), row in unique.items() if nums not in held_triples]
    held = [row for (nums, _), row in unique.items() if nums in held_triples]
    held = [held[i] for i in rng.permutation(len(held))[:48]]
    return train, held


def prompt(tokenizer, row):
    text = (
        "Write one arithmetic expression. Use each given number exactly once. "
        "Use only +, -, *, /, and parentheses. Reply with the expression only.\n"
        "Numbers: 2, 5, 8. Target: 11. Expression: 8 + 5 - 2\n"
        "Numbers: 1, 6, 9. Target: 16. Expression: 1 + 6 + 9\n"
        f"Numbers: {', '.join(map(str, row['nums']))}. Target: {row['target']}. Expression:"
    )
    return list(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            enable_thinking=False,
            add_generation_prompt=True,
        )
    )


def sample(
    model,
    tokenizer,
    prefix,
    row,
    limit,
    temperature,
    *,
    method=None,
    shadow_rng=None,
    packets=None,
    deferred=None,
    include_action_logp=False,
):
    def scale(_, logits):
        return logits.astype(mx.float32) / temperature

    def choose(logp):
        return mx.random.categorical(logp, axis=-1)

    tokens = []
    for token, logp in generate_step(
        mx.array(prefix),
        model,
        max_tokens=limit,
        sampler=choose,
        logits_processors=[scale],
    ):
        tokens.append(token)
        if deferred is not None:
            deferred.append((token, logp))
        elif packets is not None:
            packets.append(
                shadow_packet(
                    np.asarray(logp),
                    token,
                    shadow_rng,
                    method,
                    include_action_logp=include_action_logp,
                )
            )
        if token in tokenizer.eos_token_ids:
            break
    answer = tokenizer.decode([t for t in tokens if t not in tokenizer.eos_token_ids])
    reward = exact_reward(answer, row)
    return tokens, reward


def advantages(rewards):
    centered = rewards - rewards.mean()
    return centered / (rewards.std() + 1e-4)


def evaluate(model, tokenizer, held, args):
    wins = 0
    for i, row in enumerate(held):
        prefix = prompt(tokenizer, row)
        for j in range(args.eval_samples):
            mx.random.seed(50_000_000 + 19 * i + j)
            wins += sample(
                model,
                tokenizer,
                prefix,
                row,
                args.limit,
                args.temperature,
            )[1]
    return wins


def load_adapter_model(seed):
    model, tok = load(str(MODEL))
    mx.random.seed(seed)
    model.freeze()
    for layer in model.model.layers[-4:]:
        layer.self_attn.q_proj = LoRALinear.from_base(
            layer.self_attn.q_proj, r=8, scale=8
        )
        layer.self_attn.v_proj = LoRALinear.from_base(
            layer.self_attn.v_proj, r=8, scale=8
        )
    model.eval()
    return model, tok


def run(args):
    train, held = split_data(391)
    if args.eval_rows:
        held = held[: args.eval_rows]
    model, tok = load_adapter_model(args.seed)
    optimizer = optim.Adam(learning_rate=args.lr)
    if args.start_adapter:
        saved, _ = restore_checkpoint(args.start_adapter, optimizer, 0)
        model.update(saved[-1])
        # Each arm starts with the same weights and a fresh optimizer.
        optimizer = optim.Adam(learning_rate=args.lr)
    snapshot = model.trainable_parameters()
    mx.eval(snapshot)
    generator = model
    if args.quantized_rollout:
        generator, _ = load_adapter_model(args.seed)
        generator.update(snapshot)
        nn.quantize(
            generator,
            bits=4,
            group_size=64,
            class_predicate=lambda _, module: isinstance(module, nn.Linear),
        )
        quantized_layers = sum(
            isinstance(module, nn.QuantizedLinear)
            for _, module in generator.named_modules()
        )
        if not quantized_layers:
            raise RuntimeError("Expected a generator with 4-bit linear layers")
        mx.eval(generator.parameters())
        print("4-bit generator linear layers", quantized_layers, flush=True)
    history = deque([(snapshot, 0, 0)], maxlen=args.lag + 1)
    refreshed_sampler = history[0]
    optimizer_steps = 0
    total_eval = len(held) * args.eval_samples
    start = perf_counter()
    result = {
        "settings": vars(args)
        | {
            "output": str(args.output),
            "start_adapter": str(args.start_adapter) if args.start_adapter else None,
        },
        "train_rows": len(train),
        "holdout": held,
        "rounds": [],
        "evaluations": [],
    }
    result["evaluations"].append(
        {"round": 0, "solves": evaluate(model, tok, held, args), "total": total_eval}
    )
    print("initial", result["evaluations"][-1], flush=True)
    for step in range(args.steps):
        round_start = perf_counter()
        rng = np.random.default_rng([args.seed, step])
        shadow_rng = np.random.default_rng([args.seed, step, 514])
        learner, _, _ = history[-1]
        if args.refresh_every:
            if optimizer_steps - refreshed_sampler[1] >= args.refresh_every:
                refreshed_sampler = history[-1]
            sampler, sampler_step, sampler_round = refreshed_sampler
        else:
            sampler, sampler_step, sampler_round = history[0]
        generator.update(sampler)
        groups, packet_groups = [], []
        omitted_tokens = 0
        for p, idx in enumerate(rng.choice(len(train), args.prompts, replace=False)):
            row = train[idx]
            prefix = prompt(tok, row)
            group, packet_group, pending = [], [], []
            for j in range(args.group):
                mx.random.seed(args.seed + 10000 * step + 100 * p + j)
                packets = [] if not args.skip_zero_groups else None
                deferred = [] if args.skip_zero_groups else None
                completion = sample(
                    generator,
                    tok,
                    prefix,
                    row,
                    args.limit,
                    args.temperature,
                    method=args.method,
                    shadow_rng=shadow_rng,
                    packets=packets,
                    deferred=deferred,
                    include_action_logp=args.importance_cap is not None,
                )
                group.append(completion)
                if packets is not None:
                    records, sizes = zip(*packets)
                    packet_group.append((prefix, completion[0], records, sizes))
                if deferred is not None:
                    pending.append(deferred)
            if args.skip_zero_groups:
                count = sum(completion[1] for completion in group)
                if 0 < count < len(group):
                    for completion, scores in zip(group, pending):
                        records, sizes = zip(
                            *(
                                shadow_packet(
                                    np.asarray(logp),
                                    token,
                                    shadow_rng,
                                    args.method,
                                    include_action_logp=args.importance_cap is not None,
                                )
                                for token, logp in scores
                            )
                        )
                        packet_group.append((prefix, completion[0], records, sizes))
                else:
                    omitted_tokens += sum(map(len, pending))
                pending.clear()
                deferred = None
                scores = None
            groups.append(group)
            packet_groups.append(packet_group)
        rollout_seconds = perf_counter() - round_start
        total_tokens = sum(len(seq) for group in groups for seq, _ in group)
        wins = [sum(x[1] for x in group) for group in groups]
        mixed = [
            (group, metadata)
            for group, count, metadata in zip(groups, wins, packet_groups)
            if 0 < count < args.group
        ]
        metrics = []
        optimizer_age = optimizer_steps - sampler_step
        model.update(learner)
        for _ in range(args.epochs if mixed else 0):
            accumulated, objective = {}, 0.0
            for group, metadata in mixed:
                weights = advantages(
                    np.array([reward for _, reward in group], dtype=np.float32)
                )
                value, grad = microbatch_gradient(
                    model,
                    args.method,
                    metadata,
                    weights,
                    temperature=args.temperature,
                    importance_cap=args.importance_cap,
                )
                objective += value
                for key, g in grad.items():
                    accumulated[key] = (
                        accumulated.get(key, 0) + g.astype(mx.float32) / total_tokens
                    )
                mx.eval(accumulated)
            norm = mx.sqrt(sum(mx.sum(g * g) for g in accumulated.values())).item()
            if not np.isfinite(norm) or not np.isfinite(objective):
                raise FloatingPointError(f"Nonfinite gradient at round {step + 1}")
            optimizer.update(
                model,
                tree_unflatten(
                    {
                        k: g * min(1.0, 1.0 / max(norm, 1e-12))
                        for k, g in accumulated.items()
                    }
                ),
            )
            mx.eval(model.trainable_parameters(), optimizer.state)
            optimizer_steps += 1
            metrics.append(
                {
                    "loss": objective / total_tokens,
                    "gradient_norm": norm,
                }
            )
        record = {
            "round": step + 1,
            "solves": sum(wins),
            "responses": args.prompts * args.group,
            "mixed_groups": len(mixed),
            "tokens": total_tokens,
            "rollout_age_rounds": step - sampler_round,
            "rollout_age_optimizer_steps": optimizer_age,
            "sampler_optimizer_step": sampler_step,
            "learner_optimizer_step": optimizer_steps - len(metrics),
            "rollout_seconds": rollout_seconds,
            "round_seconds": perf_counter() - round_start,
            "without_eos": sum(
                seq[-1] not in tok.eos_token_ids for group in groups for seq, _ in group
            ),
            "updates": metrics,
        }
        sizes = [size for group in packet_groups for row in group for size in row[3]]
        assert len(sizes) + omitted_tokens == total_tokens
        record.update(
            shadow_bytes=sum(sizes),
            max_shadow_bytes=max(sizes, default=0),
            omitted_shadow_tokens=omitted_tokens,
        )
        if args.method == "sfc-top-adaptive":
            record["head_counts"] = {
                size: sizes.count(1 + 7 * size) for size in (2, 4, 8)
            }
        result["rounds"].append(record)
        history.append((model.trainable_parameters(), optimizer_steps, step + 1))
        print(json.dumps(record), flush=True)
        update_limit = args.max_updates and optimizer_steps >= args.max_updates
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps or update_limit:
            stats = {
                "round": step + 1,
                "solves": evaluate(model, tok, held, args),
                "total": total_eval,
            }
            result["evaluations"].append(stats)
            print("evaluation", stats, flush=True)
            result["seconds"] = perf_counter() - start
            save_checkpoint(
                args.output.with_suffix(".safetensors"),
                [model.trainable_parameters()],
                optimizer,
                result,
            )
            temp = args.output.with_suffix(".tmp")
            temp.write_text(json.dumps(result, indent=2) + "\n")
            temp.replace(args.output)
        if update_limit:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--prompts", type=int, default=3)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--eval-rows", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=METHODS, default="sfc-top-adaptive")
    parser.add_argument(
        "--lag", type=int, default=0, help="Age of rollout weights in rounds"
    )
    parser.add_argument(
        "--refresh-every",
        type=int,
        default=0,
        help="Keep sampler fixed until this many optimizer steps elapse",
    )
    parser.add_argument(
        "--max-updates",
        type=int,
        default=0,
        help="Stop after this many optimizer steps",
    )
    parser.add_argument(
        "--start-adapter", type=Path, help="Initialize from a saved GRPO adapter"
    )
    parser.add_argument(
        "--quantized-rollout",
        action="store_true",
        help="Use a separate 4-bit SFC generator",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "sfc/run.json")
    parser.add_argument("--skip-zero-groups", action="store_true")
    parser.add_argument(
        "--importance-cap", type=float, help="Cap the detached token importance ratio"
    )
    args = parser.parse_args()
    if args.importance_cap is not None and (
        args.method != "sfc-top-adaptive"
        or not np.isfinite(args.importance_cap)
        or args.importance_cap <= 0
    ):
        parser.error("--importance-cap requires Adaptive and a finite positive cap")

    if (
        args.group < 2
        or (args.skip_zero_groups and args.method != "sfc-top-adaptive")
        or args.lag < 0
        or args.refresh_every < 0
        or args.max_updates < 0
        or (args.lag and args.refresh_every)
        or ((args.refresh_every or args.max_updates) and args.epochs != 1)
        or min(
            args.steps,
            args.prompts,
            args.epochs,
            args.limit,
            args.eval_every,
            args.eval_samples,
            args.eval_rows,
            args.temperature,
            args.lr,
        )
        <= 0
    ):
        parser.error(
            "Expected valid settings. Use one epoch with fixed update budgets and "
            "choose either round lag or periodic refresh."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)
