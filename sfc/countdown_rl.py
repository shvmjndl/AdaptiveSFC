"""SFC gradient and checkpoint helpers for Countdown training."""

import json
from collections import deque

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from sampler import MODELED_TAIL_METHODS


def microbatch_gradient(
    model, method, group, advantages, *, temperature=1.0, importance_cap=None
):
    # Use a single padded forward pass, then score only generated positions.
    length = max(len(a) + len(b) - 1 for a, b, *_ in group)
    tokens = []
    batch, positions, ids, sizes, adv = [], [], [], [], []
    records = []
    for i, ((prefix, output, rows, _), a) in enumerate(zip(group, advantages)):
        seq = prefix + output[:-1]
        tokens.append(seq + [0] * (length - len(seq)))
        for j, row in enumerate(rows):
            batch.append(i)
            positions.append(len(prefix) - 1 + j)
            ids.append(row[0])
            sizes.append(len(row[0]))
            adv.append(a)
            records.append(row)
    width = max(sizes)
    index = mx.array(
        np.stack([np.pad(a, (0, width - len(a))) for a in ids]), dtype=mx.int32
    )
    batch, positions, tokens = mx.array(batch), mx.array(positions), mx.array(tokens)

    def selected(m):
        hidden = m.model(tokens)[batch, positions]
        embedding = m.model.embed_tokens.weight[index]
        return hidden.astype(mx.float32), embedding.astype(mx.float32)

    modeled_tail = method in MODELED_TAIL_METHODS
    if modeled_tail:
        # The learner's distribution is a detached control variate.
        state = model.model(tokens)[batch, positions]
        logits = (
            model.model.embed_tokens.as_linear(state).astype(mx.float32) / temperature
        )
        probabilities = np.asarray(mx.softmax(logits, axis=-1, precise=True))
        directions = np.empty_like(probabilities)
        for i, ((all_ids, action_logp, head_q), p) in enumerate(
            zip(records, probabilities)
        ):
            p = p.astype(np.float64)
            p /= p.sum()
            head = all_ids[1:]
            head_q = head_q.astype(np.float64)
            if importance_cap is not None:
                # Use the original trainer probability, before filling the sampler tail.
                log_ratio = (
                    np.log(max(p[all_ids[0]], np.finfo(float).tiny)) - action_logp
                )
                adv[i] *= np.exp(min(np.log(importance_cap), log_ratio))
            p[head] = 0.0
            p *= max(0.0, 1.0 - head_q.sum()) / p.sum()
            p[head] = head_q
            directions[i] = -p
            directions[i, all_ids[0]] += 1.0
        token_advantages = mx.array(np.asarray(adv, dtype=np.float32))
        vocabulary = model.model.embed_tokens.weight.astype(mx.float32)
        exact_direction = mx.array(directions) @ vocabulary
        mx.eval(exact_direction)

    else:
        coefficients = np.zeros((len(records), width), dtype=np.float32)
        for i, ((_, _, masses), size) in enumerate(zip(records, sizes)):
            direction = -masses.copy()
            direction[0] += 1.0
            coefficients[i, :size] = -adv[i] * direction
        coefficients = mx.array(coefficients)

    def loss(m):
        if modeled_tail:
            state = m.model(tokens)[batch, positions].astype(mx.float32)
            centered = (state * exact_direction).sum(-1) / temperature
            return -(centered * token_advantages).sum()
        state, embedding = selected(m)
        scores = (state[:, None, :] * embedding).sum(-1) / temperature
        return (scores * coefficients).sum(axis=-1).sum()

    value, grad = nn.value_and_grad(model, loss)(model)
    mx.eval(value, grad)
    return value.item(), dict(tree_flatten(grad))


def save_checkpoint(path, history, optimizer, state):
    arrays = {
        f"policy.{i}.{key}": value
        for i, policy in enumerate(history)
        for key, value in tree_flatten(policy)
    }
    arrays.update(
        {
            f"optimizer.{key}": mx.array(value)
            for key, value in tree_flatten(optimizer.state)
        }
    )
    tmp = path.with_suffix(".tmp.safetensors")
    mx.save_safetensors(tmp, arrays, {"state": json.dumps(state)})
    tmp.replace(path)


def restore_checkpoint(path, optimizer, lag):
    arrays, meta = mx.load(path, return_metadata=True)
    history = deque(maxlen=lag + 1)
    policies, opt = {}, {}
    for key, value in arrays.items():
        if key.startswith("policy."):
            _, index, name = key.split(".", 2)
            policies.setdefault(int(index), {})[name] = value
        else:
            opt[key.removeprefix("optimizer.")] = value
    for index in sorted(policies):
        history.append(tree_unflatten(policies[index]))
    optimizer.state = tree_unflatten(opt)
    return history, json.loads(meta["state"])
