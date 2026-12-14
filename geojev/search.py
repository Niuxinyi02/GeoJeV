"""GeoJeV search loop (Algorithm 1 of the paper).

A greedy best-first search over a 3x3 region tree.  Every step takes the most
promising open region and asks the frozen JeV model — with ONE forward pass —
for a probability distribution over the nine cells of that region.  The same
distribution is used three times:

* Region Rank    – traversal priority of the nine children (Eq. 4),
* Sparse Branch  – how many children stay open: the sparsemax support (Eq. 6-11),
* Depth Gate     – whether a depth-2 region may stop without a forward pass
                   (Eq. 12-15).

Terminal regions are collected while the budget M of JeV evaluations lasts.
The evidence set is then chosen from them by one of two outlets and the
native-resolution crops are composed into the evidence canvas that the frozen
answering MLLM sees.  Nothing in this module is trained.
"""
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .canvas import compose_evidence_canvas
from .evidence import discovery_order, merge_gate, select_retained, sigmoid05
from .jev_policy import LETTERS, REGION_NAMES, JeVSpatialScorer, render_grid_only

EVIDENCE_OUTLETS = ("retained", "sigmoid")

# Sentence prepended to the question so that the answerer knows how to read
# the gray slots of the canvas.
POSITION_HINT = (
    "The input image has been padded with gray borders. When answering "
    "questions, the VLM should take these gray padding areas into account\n")


# --------------------------------------------------------------------------
# small numerical helpers
# --------------------------------------------------------------------------
def normalized_entropy(probs):
    """Shannon entropy of a distribution, divided by log(n): 0 for one-hot, 1 for uniform."""
    n = len(probs)
    if n <= 1:
        return 0.0
    denom = math.log(n)
    if denom <= 0:
        return 0.0
    h = -sum(p * math.log(p) for p in probs if p > 0.0)
    return h / denom


def sparsemax_support(probs, kmax=6, eps=1e-12):
    """Sparse Branch: number of regions retained by the sparsemax of log(p + eps).

    z = log(p + eps) is projected onto the probability simplex with the
    closed form of Duchi et al. / Martins et al.: with z sorted descending,
    k = max{ j : 1 + j * z_(j) > cumsum(j) }, tau = (cumsum(k) - 1) / k and the
    support is { z_i > tau }.  The support size is clamped to [1, kmax].
    """
    z = sorted((math.log(p + eps) for p in probs), reverse=True)
    cs = 0.0
    k = 1
    for j in range(1, len(z) + 1):
        cs += z[j - 1]
        if 1.0 + j * z[j - 1] > cs:
            k = j
    tau = (sum(z[:k]) - 1.0) / k
    return max(1, min(sum(1 for zi in z if zi > tau), kmax))


def jsd_base2(p, q):
    """Base-2 Jensen-Shannon divergence of two distributions (bounded in [0, 1])."""
    m = [(a + b) / 2.0 for a, b in zip(p, q)]

    def _kl(x, y):
        return sum(xi * math.log2(xi / yi)
                   for xi, yi in zip(x, y) if xi > 0 and yi > 0)

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def _uniform_9():
    return [1.0 / 9.0] * 9


def _onehot_9():
    return [1.0] + [0.0] * 8


def _cell_box(bbox, row, col, k=3):
    """Box of cell (row, col) of a k x k split of `bbox`.

    The last row and column absorb the pixels left over by the integer division.
    """
    x1, y1, x2, y2 = bbox
    cw, ch = (x2 - x1) // k, (y2 - y1) // k
    left, top = x1 + col * cw, y1 + row * ch
    right = x2 if col == k - 1 else left + cw
    bottom = y2 if row == k - 1 else top + ch
    return (left, top, right, bottom)


# --------------------------------------------------------------------------
# search tree
# --------------------------------------------------------------------------
@dataclass
class EvidenceNode:
    """A region of the image created by the search."""
    depth: int
    confidence: float
    bbox: tuple
    retrieval_score: float = -1.0        # g = 1 + alpha * p of the cell
    answer_score: float = -1.0
    parent: Optional["EvidenceNode"] = None
    select_idx: Optional[int] = None
    eroded_image: Optional[Image.Image] = None     # crop at native resolution
    position_info: Optional[dict] = None
    root_grid_position: Optional[str] = None       # 3x3 cell of the full image
    full_path: List[str] = field(default_factory=list)
    sf_prob: Optional[float] = None                # JeV probability of the cell
    birth_entropy: Optional[float] = None          # entropy of the sibling group
    birth_support: Optional[int] = None            # sparsemax width of that group
    birth_probs: Optional[List[float]] = None      # sorted-descending probabilities
    sub_native: bool = False

    @property
    def path_id(self) -> str:
        return "/".join(self.full_path) if self.full_path else "root"


class GeoJeVSearch:
    """Best-first evidence acquisition shared by all answering backbones.

    Parameters (defaults are the paper's values):
        jev_model       path or Hugging Face id of the frozen JeV decision model
        temperature     T applied to the 9-way softmax
        max_step        decision budget M: number of JeV evaluations per question
        depth_limit     L: regions at depth >= L are terminal
        branch_cap      K: cap on the Sparse Branch width and on the evidence count
        delta           minimum cell edge in pixels; smaller cells are not created
        alpha           scale of g = 1 + alpha * p
        evidence_outlet "retained" – the rule of the paper (Algorithm 1): the
                        leaves of the search tree ranked by priority, at most K
                        kept, ties broken by insertion order
                        "sigmoid"   – alternative rule: a sigmoid gate on the
                        priorities centred on their mean (not used in the paper)
        depth_gate       enable the Depth Gate of Eqs. 12-15
        add_position_hint  prepend the gray-canvas hint sentence to the question
        intermediate_dir  if set, every JeV input (grid overlay) is written there
        legacy_accounting  not part of the method: charge the budget on every
                           popped region and evaluate regions that have no
                           valid cell.  This is how the authors' research code
                           counted before 2026-10-08; it exists only so that
                           runs made with that code can be replayed.
    """

    def __init__(self, jev_model, temperature: float = 2.0, max_step: int = 10,
                 depth_limit: int = 3, branch_cap: int = 6, delta: int = 224,
                 alpha: float = 0.1222, evidence_outlet: str = "retained",
                 beta: float = 5.0, eta: float = 0.6,
                 depth_gate: bool = True, add_position_hint: bool = True,
                 intermediate_dir: Optional[str] = None,
                 legacy_accounting: bool = False):
        if evidence_outlet not in EVIDENCE_OUTLETS:
            raise ValueError(
                f"evidence_outlet must be one of {EVIDENCE_OUTLETS}, "
                f"got {evidence_outlet!r}")
        self.scorer = JeVSpatialScorer(jev_model, temperature=temperature)
        self.max_step = int(max_step)
        self.depth_limit = int(depth_limit)
        self.branch_cap = int(branch_cap)
        self.delta = int(delta)
        self.alpha = float(alpha)
        self.evidence_outlet = evidence_outlet
        self.beta = float(beta)
        self.eta = float(eta)
        self.depth_gate = bool(depth_gate)
        self.add_position_hint = add_position_hint
        self.legacy_accounting = bool(legacy_accounting)
        self.intermediate_dir = intermediate_dir
        if intermediate_dir:
            os.makedirs(intermediate_dir, exist_ok=True)

        # per-question state (reset in zoom_search)
        self.search_stats: Dict[str, Any] = {}
        self.trace: List[dict] = []
        self.last_canvas: Optional[Image.Image] = None
        self.last_evidence_candidates: List[EvidenceNode] = []
        self.last_evidence: List[EvidenceNode] = []
        self._current_image_name: Optional[str] = None
        self._current_query: Optional[str] = None
        self._current_category: Optional[str] = None
        self._last_canvas_seconds = 0.0

    # ------------------------------------------------------------------ API
    def zoom_search(self, message):
        """Run the search for one question and return the message to answer.

        `message` is a list of {"type": "image" | "text", "value": ...} items:
        the image value is a path or a PIL image, the text value the question.
        The returned message carries the evidence canvas in place of the image.
        """
        image, image_path = self._load_image(message)
        question = self._question(message)
        if image is None or question is None:
            return message
        self._current_query = question
        self._current_image_name = (
            os.path.splitext(os.path.basename(image_path))[0] if image_path
            else f"image_{int(time.time())}")
        self._last_canvas_seconds = 0.0
        self.trace = []
        self.search_stats = {
            "pops": 0, "leaf_pops": 0, "early_exit_mode": "e2f",
            "ee_exits": 0, "m0_terminals": 0, "sm_events": 0, "sm_k_sum": 0,
            "max_depth_reached": 0, "final_tiles": 0}

        w, h = image.size
        root = EvidenceNode(depth=1, confidence=0.0, bbox=(0, 0, w, h),
                            retrieval_score=0.0, answer_score=0.0)
        queue = [root]            # open regions O, best-first by confidence
        leaves: List[EvidenceNode] = []          # terminal regions F
        deepest: List[EvidenceNode] = []         # regions at the deepest level seen
        frontier = {id(root): root}              # leaves of the retained tree
        max_depth = 1

        def note_depth(node):
            nonlocal max_depth
            if node.depth > max_depth:
                max_depth = node.depth
                deepest.clear()
                deepest.append(node)
            elif node.depth == max_depth:
                deepest.append(node)

        def terminate(node, reason=None):
            leaves.append(node)
            self.search_stats["leaf_pops"] += 1
            if reason:
                self._stop_event(reason, node)

        budget = self.max_step
        while queue and budget > 0:
            node = queue.pop(int(np.argmax([n.confidence for n in queue])))
            self.search_stats["pops"] += 1
            if self.legacy_accounting:
                budget -= 1                  # every popped region is charged

            left, top, right, bottom = node.bbox
            width, height = right - left, bottom - top

            # Terminal by depth or by size: no evaluation, no budget.
            if max(width, height) <= self.delta or node.depth >= self.depth_limit:
                terminate(node, "depth_or_size_leaf")
                note_depth(node)
                continue

            # Depth Gate: a depth-2 region may stop before its forward pass.
            if self.depth_gate and node.depth == 2 and self._depth_gate(node):
                self.search_stats["ee_exits"] += 1
                terminate(node)
                note_depth(node)
                continue

            # m_v = 0: every child cell would be smaller than delta, so an
            # evaluation could not create anything.  Decided geometrically.
            if not self.legacy_accounting:
                last = _cell_box(node.bbox, 2, 2)
                if (last[2] - last[0] < self.delta
                        or last[3] - last[1] < self.delta):
                    self.search_stats["m0_terminals"] += 1
                    terminate(node, "m0_geometric_terminal")
                    note_depth(node)
                    continue

            if not self.legacy_accounting:
                budget -= 1                  # one JeV evaluation
            try:
                children, group_entropy = self.expand(image, node)
            except Exception as exc:        # noqa: BLE001 - keep the search alive
                warnings.warn(f"[GeoJeV] expansion failed at depth "
                              f"{node.depth}: {exc!r}")
                continue
            if not children:
                continue

            # Region Rank: sibling min-max normalisation of g (Eq. 4).
            g_values = [c["g"] for c in children]
            g_lo, g_hi = min(g_values), max(g_values)
            probs = [c["prob"] for c in children]
            support = sparsemax_support(probs, kmax=self.branch_cap)
            expanded = []
            for idx, c in enumerate(children):
                child = EvidenceNode(
                    depth=node.depth + 1,
                    confidence=(c["g"] - g_lo) / (g_hi - g_lo + 1e-6),
                    bbox=c["bbox"],
                    retrieval_score=c["g"],
                    answer_score=0.0,
                    parent=node,
                    select_idx=idx,
                    eroded_image=c["crop"],
                    sf_prob=c["prob"],
                    birth_entropy=group_entropy,
                    birth_support=support,
                    birth_probs=list(probs),
                    root_grid_position=(c["position"] if node.depth == 1
                                        else node.root_grid_position),
                    full_path=(node.full_path + [c["position"]]))
                expanded.append(child)
                note_depth(child)

            # Sparse Branch, on the children ranked by Region Rank.
            ranked = sorted(expanded, key=lambda n: n.confidence, reverse=True)
            selected, width_k = self._select_branch(ranked)
            self.search_stats["sm_events"] += 1
            self.search_stats["sm_k_sum"] += width_k
            queue.extend(selected)

            # The parent leaves the retained tree; only its selected children
            # are leaves of it now.
            frontier.pop(id(node), None)
            for s in selected:
                frontier[id(s)] = s

            self._expansion_event(node, expanded, selected, group_entropy, width_k)

        self._finish(message, image, root, leaves, deepest, frontier, max_depth,
                     budget)
        return message

    def _select_branch(self, ranked):
        """Sparse Branch (Eq. 6-11), given the children sorted by priority.

        Keeps the sparsemax support of the sibling distribution, i.e. every
        child whose log-probability survives the projection onto the simplex,
        capped at K.  Returns (kept children, width).
        """
        width_k = sparsemax_support([n.sf_prob for n in ranked],
                                    kmax=self.branch_cap)
        return ranked[:width_k], width_k

    def expand(self, image, node):
        """Evaluate `node`: ONE JeV forward on its 3x3 grid.

        Returns `(children, group_entropy)`.  `children` holds one dict per
        cell whose edges are at least `delta` pixels, in grid-scan order:
        bbox, g = 1 + alpha * p, prob, native crop, cell name, (row, col).
        """
        left, top, right, bottom = node.bbox
        parent_crop = image.crop((left, top, right, bottom))
        if self.intermediate_dir:
            self._dump(render_grid_only(parent_crop), node, "jev_input")
        scores = self.scorer.score(parent_crop, self._current_query or "")
        probs = [scores[letter]["prob"] for letter in LETTERS]
        g = [1.0 + self.alpha * p for p in probs]
        group_entropy = normalized_entropy(probs)
        children = []
        for idx, letter in enumerate(LETTERS):
            row, col = divmod(idx, 3)
            cell = _cell_box(node.bbox, row, col)
            if (cell[2] - cell[0] < self.delta
                    or cell[3] - cell[1] < self.delta):
                continue
            children.append({"bbox": cell, "g": g[idx], "prob": probs[idx],
                             "crop": image.crop(cell),
                             "position": REGION_NAMES[idx], "grid_index": (row, col)})
            self.trace.append({
                "type": "tile", "search_depth": node.depth + 1,
                "parent_patch": list(node.bbox), "grid_position": REGION_NAMES[idx],
                "cell": list(cell), "sf_letter": letter,
                "sf_logit": scores[letter]["logit"], "sf_prob": probs[idx],
                "tile_score": g[idx], "H": group_entropy})
        return children, group_entropy

    # --------------------------------------------------------------- internals
    def _depth_gate(self, node) -> bool:
        """Depth Gate for a depth-2 region (Eqs. 12-15).

        Fires when the sibling group the region was born into kept a single
        region (sparsemax support 1) AND its sorted distribution is closer to
        the one-hot anchor than to the uniform one in base-2 JSD.  Both
        signals come from the forward pass that created the region, so the
        gate never costs an evaluation.
        """
        probs = sorted(node.birth_probs or [], reverse=True)
        if len(probs) != 9:
            probs = None                 # some cells were below delta
        jsd_uniform = jsd_base2(probs, _uniform_9()) if probs else None
        jsd_onehot = jsd_base2(probs, _onehot_9()) if probs else None
        fires = bool(node.birth_support == 1 and probs is not None
                     and jsd_onehot is not None and jsd_onehot <= jsd_uniform)
        self.trace.append({
            "type": "early_exit", "mode": "e2f", "skipped_forward": fires,
            "image_id": self._current_image_name, "category": self._current_category,
            "question": self._current_query, "depth": node.depth,
            "node_id": node.path_id, "parent_bbox": [int(v) for v in node.bbox],
            "support_parent": node.birth_support,
            "jsd_parent_uniform": jsd_uniform, "jsd_parent_onehot": jsd_onehot})
        return fires

    def _expansion_event(self, parent, expanded, selected, group_entropy, width_k):
        """Record what one expansion saw and kept (observation only)."""
        confidences = np.array([n.confidence for n in expanded])
        offset = float(np.mean(confidences))
        gate = sigmoid05(confidences - offset)
        selected_ids = {id(n) for n in selected}
        self.trace.append({
            "type": "expansion",
            "image_id": self._current_image_name, "question": self._current_query,
            "parent_depth": parent.depth, "parent_node_id": parent.path_id,
            "parent_bbox": [int(v) for v in parent.bbox],
            "parent_confidence": float(parent.confidence),
            "children_depth": parent.depth + 1,
            "call_index": self.scorer.stats.get("expansions"),
            "sf_probs_valid_cells": [float(n.sf_prob) for n in expanded],
            "sigmoid_offset_mean_conf": offset,
            "num_children": len(expanded),
            "num_kept_after_Kmax": len(selected),
            "group_H": float(group_entropy), "width_k": int(width_k),
            "children": [{
                "depth": n.depth, "node_id": n.path_id,
                "bbox": [int(v) for v in n.bbox],
                "sf_prob": float(n.sf_prob),
                "g_retrieval_score": float(n.retrieval_score),
                "fused_confidence": float(n.confidence),
                "sigmoid_confidence": float(sv),
                "selected": id(n) in selected_ids}
                for n, sv in zip(expanded, gate)]})

    def _stop_event(self, reason, node=None, extra=None):
        rec = {"type": "stop", "reason": reason,
               "image_id": self._current_image_name, "question": self._current_query}
        if node is not None:
            rec.update({"depth": node.depth, "node_id": node.path_id,
                        "bbox": [int(v) for v in node.bbox],
                        "priority": float(node.confidence)})
        if extra:
            rec.update(extra)
        self.trace.append(rec)

    def _finish(self, message, image, root, leaves, deepest, frontier,
                max_depth, budget):
        """Choose the evidence set, compose the canvas and rewrite the message."""
        self.search_stats["max_depth_reached"] = max_depth
        self.search_stats["search_end_reason"] = (
            "budget_exhausted" if budget <= 0 else "queue_empty")

        if self.evidence_outlet == "retained":
            candidates = list(frontier.values())
            final = select_retained(candidates, cap=self.branch_cap)
            if not candidates:
                self.search_stats["evidence_root_fallback"] = 1
                final = [root]
        else:
            candidates = discovery_order(leaves, deepest)
            final = merge_gate(candidates, beta=self.beta, eta=self.eta,
                               cap=self.branch_cap)
            if not candidates:
                final = [root]
        self.search_stats["evidence_candidates"] = len(candidates)
        self.search_stats["final_tiles"] = len(final)
        self.last_evidence_candidates = list(candidates)
        self.last_evidence = list(final)

        final_ids = {id(n) for n in final}
        self.trace.append({
            "type": "final_selection", "image_id": self._current_image_name,
            "question": self._current_query, "max_depth_reached": max_depth,
            "candidates": [{
                "depth": n.depth,
                "bbox": list(n.bbox) if n.bbox is not None else None,
                "g": n.retrieval_score, "h": n.answer_score,
                "confidence": n.confidence, "selected": id(n) in final_ids}
                for n in candidates],
            "num_final_selected": len(final)})
        self._stop_event(self.search_stats["search_end_reason"], extra={
            "budget_left": int(max(0, budget)),
            "frontier_unexpanded": [n.path_id for n in frontier.values()],
            "leaf_pool_size": len(leaves)})

        t0 = time.time()
        canvas = compose_evidence_canvas(image, final)
        self._last_canvas_seconds = time.time() - t0
        self.last_canvas = canvas
        if self.intermediate_dir:
            self._dump(canvas, None, "canvas")

        hint = POSITION_HINT if self.add_position_hint else ""
        for item in message:
            if item.get("type") == "image":
                item["value"] = canvas
            elif item.get("type") == "text":
                item["value"] = f"{hint}Question:\n{item['value']}"

    @staticmethod
    def _load_image(message):
        """First image item of the message as (RGB image, path or None)."""
        for item in message:
            if item.get("type") == "image":
                value = item["value"]
                if isinstance(value, Image.Image):
                    return value, None
                with Image.open(value) as opened:
                    return opened.convert("RGB"), value
        return None, None

    @staticmethod
    def _question(message):
        text = None
        for item in message:
            if item.get("type") == "text":
                text = item["value"]
        return text

    def _dump(self, img, node, stage):
        sub = self._current_image_name or "image"
        out = os.path.join(self.intermediate_dir, sub)
        os.makedirs(out, exist_ok=True)
        name = f"{stage}_{node.depth}_{node.path_id.replace('/', '-')}" if node else stage
        img.save(os.path.join(out, f"{name}.png"))

    # Backbones implement this: message -> answer text.
    def answer(self, message):  # pragma: no cover
        raise NotImplementedError
