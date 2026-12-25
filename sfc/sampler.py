"""Vocabulary packets for SFC training."""

import numpy as np

FIXED_PACKED_HEADS = {"sfc-top4": 4, "sfc-top8": 8}
MODELED_TAIL_METHODS = ("sfc-top128", "sfc-top-adaptive", *FIXED_PACKED_HEADS)
METHODS = ("sfc-head", "sfc-iid128", *MODELED_TAIL_METHODS)


def top_ids(x, k):
    return np.argpartition(x, -k)[-k:]


def decode_blog(packet):
    """Keep duplicate IDs. Each appearance carries its own share of the mass."""
    h = packet[0]
    masses = np.frombuffer(packet, "<f4", h, offset=1).astype(float)
    ids = np.frombuffer(packet, "<u4", offset=1 + 4 * h)
    total = masses.sum()
    if total > 1:
        masses /= total
    tail = len(ids) - h
    return ids, np.r_[masses, np.full(tail, max(0.0, 1 - total) / tail)]


def shadow_packet(logp, token, rng, method, *, include_action_logp=False):
    if method == "sfc-iid128":
        cdf = np.exp(logp.astype(np.float64)).cumsum()
        points = rng.random(128) * cdf[-1]
        points = np.minimum(points, np.nextafter(cdf[-1], 0.0))
        ids = np.searchsorted(cdf, points, side="right")
        payload = ids.astype("<u4").tobytes()
        decoded = np.frombuffer(payload, dtype="<u4")
        # Repeated IDs are separate IID draws and retain their full weight.
        return (np.r_[token, decoded], None, np.r_[0.0, np.full(128, 1 / 128)]), len(
            payload
        )
    if method in MODELED_TAIL_METHODS:
        q = np.exp(logp.astype(np.float64))
        q /= q.sum()
        if method != "sfc-top128":
            ranked = top_ids(q, FIXED_PACKED_HEADS.get(method, 8))
            ranked = ranked[np.argsort(-q[ranked])]
            # Pick the smallest allowed head covering 99.9% of sampler mass.
            mass = np.cumsum(q[ranked])
            head_size = FIXED_PACKED_HEADS.get(method)
            if head_size is None:
                head_size = next((n for n in (2, 4) if mass[n - 1] >= 0.999), 8)
            head = ranked[:head_size]
            if len(q) > 1 << 24:
                raise ValueError("Adaptive head packet needs token IDs under 24 bits")
            payload = bytes([len(head)])
            payload += b"".join(int(i).to_bytes(3, "little") for i in head)
            payload += q[head].astype("<f4").tobytes()
            n = payload[0]
            ids = [
                int.from_bytes(payload[i : i + 3], "little")
                for i in range(1, 1 + 3 * n, 3)
            ]
            weights = np.frombuffer(payload, "<f4", offset=1 + 3 * n)
            action_logp = None
            if include_action_logp:
                action_logp = np.float32(logp[token])
            return (np.r_[token, ids], action_logp, weights), len(payload) + (
                action_logp.nbytes if action_logp is not None else 0
            )
        head = top_ids(q, 128)
        return (np.r_[token, head], None, q[head].astype(np.float32)), 8 * len(head)
    if method != "sfc-head":
        raise ValueError(f"Unknown sampler: {method}")

    # Five exact entries and five independent draws from the remaining mass.
    q = np.exp(logp.astype(np.float64))
    q /= q.sum()
    head = np.argpartition(-q, 4)[:5]
    masses = q[head].astype("<f4")
    q[head] = 0
    cdf = np.cumsum(q)
    if cdf[-1] == 0:
        sampled = np.full(5, head[0])
    else:
        points = np.minimum(rng.random(5) * cdf[-1], np.nextafter(cdf[-1], 0))
        sampled = np.searchsorted(cdf, points, side="right")
    tokens = np.concatenate([head, sampled]).astype("<u4")
    payload = bytes([len(head)]) + masses.tobytes() + tokens.tobytes()
    ids, weights = decode_blog(payload)
    return (np.r_[token, ids], None, np.r_[0.0, weights]), len(payload)
