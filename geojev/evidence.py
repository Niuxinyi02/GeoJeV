"""Evidence selection: which candidate nodes are shown to the answering model.

Two outlets are provided. ``merge_gate`` (the default) keeps every candidate whose
confidence does not lag the mean confidence of the pool; ``select_retained`` simply
keeps the ``cap`` most confident candidates. Both return the nodes in the order in
which they were discovered wherever the rules allow it.

Nodes are compared by object identity, never by value: two distinct nodes may carry
identical attributes and must still count as two candidates.
"""

import numpy as np


def sigmoid05(x):
    """Logistic function with slope 5: ``1 / (1 + exp(-5 * x))``.

    Accepts a scalar or a numpy array and returns the same shape.
    """
    return 1.0 / (1.0 + np.exp(-5.0 * x))


def discovery_order(leaves, deepest):
    """Stable union of ``leaves`` and ``deepest``.

    Every node of ``leaves`` in its given order, then every node of ``deepest`` in
    its given order that is not in the result yet. A node that appears in both
    sequences is kept once, at its first position. Identity is tracked through
    ``id`` so that nodes are never compared by value.
    """
    result = []
    seen = set()
    for node in list(leaves) + list(deepest):
        if id(node) not in seen:
            seen.add(id(node))
            result.append(node)
    return result


def merge_gate(cands, beta=5.0, eta=0.6, cap=6):
    """Default evidence outlet (Eqs. 16-17 of the paper).

    Every candidate whose gate value ``r_i = 1 / (1 + exp(-beta * (s_i - mu)))`` is
    strictly above ``eta`` is kept, where ``s_i`` is the confidence and ``mu`` the
    mean confidence of the pool. The gate is centred on the pool mean, so what
    counts is how far a candidate is above the average rather than its absolute
    confidence.

    Returns the kept nodes in list order (or in descending gate order when the
    keep set had to be truncated to ``cap``).
    """
    cands = list(cands)
    n = len(cands)
    if n == 0:
        return []
    if n == 1:
        return [cands[0]]

    scores = np.array([float(c.confidence) for c in cands], dtype=np.float64)
    mu = scores.mean()
    gate = 1.0 / (1.0 + np.exp(-beta * (scores - mu)))

    kept = [i for i in range(n) if gate[i] > eta]
    if not kept:
        # Nothing stands out above the mean: fall back to the single best node.
        # A strictly-greater comparison makes the earliest index win on ties.
        best = 0
        for i in range(1, n):
            if scores[i] > scores[best]:
                best = i
        return [cands[best]]

    if len(kept) > cap:
        # Largest gate value first; equal gate values keep list order.
        kept.sort(key=lambda i: (-gate[i], i))
        return [cands[i] for i in kept[:cap]]

    return [cands[i] for i in kept]


def select_retained(cands, cap=6):
    """Optional evidence outlet: keep the ``cap`` most confident candidates.

    With more than ``cap`` candidates the result is in descending order of
    confidence (equal confidences keep list order); otherwise it is a copy of the
    input in list order. An empty pool gives ``[]``.
    """
    cands = list(cands)
    if len(cands) > cap:
        # Python sorts are stable, so equal confidences keep their list order.
        return sorted(cands, key=lambda c: c.confidence, reverse=True)[:cap]
    return cands
