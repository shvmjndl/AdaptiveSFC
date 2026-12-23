"""Compare fixed-prefix score-centering errors against the full vocabulary."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from countdown_grpo import (
    ROOT,
    load_adapter_model,
    prompt,
    restore_checkpoint,
    split_data,
)
from mlx import nn
from mlx_lm.generate import generate_step
from sampler import shadow_packet, top_ids


def probabilities(model, prefix, tokens, positions):
    hidden = model.model(mx.array([prefix + tokens[:-1]]))
    z = model.model.embed_tokens.as_linear(
        hidden[0, mx.array(len(prefix) - 1 + positions)]
    )
    logits = np.asarray(z.astype(mx.float32)).astype(float) / 0.8
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def stability_errors(q, p, rng, packet_builder, repeats=64):
    """Squared logit-gradient error. For normalized masses it equals ||q_hat-q||²."""
    head = top_ids(q, 5)
    tail = q.copy()
    tail[head] = 0.0
    mass = float(tail.sum())
    tail2 = float(tail @ tail)
    head_q = q[head].astype(np.float32).astype(np.float64)
    draw_weight = max(0.0, 1.0 - head_q.sum()) / 5
    head_error = float(np.square(head_q - q[head]).sum())
    cdf = np.cumsum(tail)
    points = np.minimum(rng.random((repeats, 5)) * cdf[-1], np.nextafter(cdf[-1], 0.0))
    samples = np.searchsorted(cdf, points, side="right")
    blog_error = []
    for ids in samples:
        seen, counts = np.unique(ids, return_counts=True)
        weights = counts * draw_weight
        blog_error.append(
            max(0.0, head_error + tail2 + weights @ (weights - 2 * tail[seen]))
        )
    # Sum of per-vocabulary-coordinate variances at this fixed prefix.
    blog_variance = max(0.0, 5 * draw_weight**2 * (1 - tail2 / mass**2))
    errors = {"blog": blog_error}
    (ids, _, weights), nbytes = packet_builder(np.log(q), 0, rng, "sfc-top-adaptive")
    for name, kept, exact in [
        ("adaptive", ids[1:], weights.astype(float)),
        ("top128", top_ids(q, 128), None),
    ]:
        exact = q[kept].astype(np.float32).astype(float) if exact is None else exact
        fill = p.copy()
        fill[kept] = 0.0
        fill *= max(0.0, 1.0 - exact.sum()) / fill.sum()
        fill[kept] = exact
        errors[name] = [float(np.square(fill - q).sum())] * repeats
    return errors, blog_variance, nbytes


def run(output):
    model, tok = load_adapter_model(0)
    generator, _ = load_adapter_model(0)
    old, _ = restore_checkpoint(
        ROOT / "sfc/countdown_grpo.safetensors", optim.Adam(1e-4), 0
    )
    learner_path = "sfc/grpo_sfc/long_stability/seed0-sfc-head.safetensors"
    new, _ = restore_checkpoint(ROOT / learner_path, optim.Adam(1e-4), 0)
    _, held = split_data(391)
    stability_rows = []
    generator.update(old[-1])
    nn.quantize(
        generator,
        bits=4,
        group_size=64,
        class_predicate=lambda _, module: isinstance(module, nn.Linear),
    )
    model.update(new[-1])
    for i, row in enumerate(held):
        pre = prompt(tok, row)
        mx.random.seed(163 + i)
        tokens, log_probs = [], []
        for token, logp in generate_step(
            mx.array(pre),
            generator,
            max_tokens=32,
            sampler=lambda scores: mx.random.categorical(scores, axis=-1),
            logits_processors=[lambda _, scores: scores.astype(mx.float32) / 0.8],
        ):
            tokens.append(token)
            log_probs.append(np.asarray(logp).astype(np.float64))
            if token in tok.eos_token_ids:
                break
        rng = np.random.default_rng(i + 183)
        positions = np.sort(rng.choice(len(tokens), min(8, len(tokens)), replace=False))
        old_probs = np.exp(np.stack([log_probs[pos] for pos in positions]))
        old_probs /= old_probs.sum(axis=1, keepdims=True)
        new_probs = probabilities(model, pre, tokens, positions)
        for q, p in zip(old_probs, new_probs):
            stability_rows.append(stability_errors(q, p, rng, shadow_packet))

    report = {
        "positions": len(stability_rows),
        "repeats": 64,
        "learner": learner_path,
    }
    for name, nbytes in (("blog", 61), ("adaptive", None), ("top128", 1024)):
        values = np.array([row[0][name] for row in stability_rows])
        report[name] = {
            "mean_bytes": nbytes
            if nbytes is not None
            else float(np.mean([r[2] for r in stability_rows])),
            "mean_draw_variance": float(np.mean([r[1] for r in stability_rows]))
            if name == "blog"
            else 0.0,
            "mean_squared_error": float(values.mean()),
            "p95_squared_error": float(np.percentile(values, 95)),
            "max_observed_squared_error": float(values.max()),
        }
    if output is not None:
        output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args().output)
