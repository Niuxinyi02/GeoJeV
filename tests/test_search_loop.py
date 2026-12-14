"""Search loop on synthetic 9-way distributions (no models, no GPU).

The decision model is replaced by a stub that returns a fixed distribution at
every depth.  Both evidence outlets are checked against the properties they
must satisfy.
"""
import math

from PIL import Image

from geojev.jev_policy import LETTERS, REGION_NAMES
from geojev.search import GeoJeVSearch

# Inputs of the stub scorer: the probabilities of the nine cells in each
# scenario, the scale of g = 1 + ALPHA * p (the default of GeoJeVSearch) and
# the side of the square test image (3 * 2016 px, so that the cells stay above
# delta = 224 px down to depth 3).
SCENARIOS = {
    "peaked": [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.04, 0.02],
    "uniform": [1 / 9.0] * 9,
    "onehot": [0.97] + [0.00375] * 8,
    "bimodal": [0.42, 0.38, 0.05, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02],
}
ALPHA = 0.1222
SIZE = 6048


class _CountingScorer:
    def __init__(self):
        self.stats = {"expansions": 0}


def make_model(scenario, max_step, outlet="retained", depth_gate=False, fixed_k=None,
               legacy_accounting=False):
    """A GeoJeVSearch whose region evaluation is a stub.

    `scenario(depth)` returns the probabilities of the nine cells of a region
    at that depth (fewer than nine: only that many cells exist).  `fixed_k`
    replaces the Sparse Branch by a fixed number of open children.
    """
    model = GeoJeVSearch("unused", max_step=max_step, depth_limit=3, branch_cap=6,
                         evidence_outlet=outlet, depth_gate=depth_gate,
                         add_position_hint=False, legacy_accounting=legacy_accounting)
    model.scorer = _CountingScorer()
    model.calls = []

    def expand(image, node):
        probs = scenario(node.depth)
        model.calls.append((node.depth, tuple(int(v) for v in node.bbox)))
        model.scorer.stats["expansions"] += 1
        bx, by, bw, bh = node.bbox
        children = []
        for i, p in enumerate(probs):
            cx, cy = bx + (i % 3) * bw // 3, by + (i // 3) * bh // 3
            cw, ch = bw // 3, bh // 3
            children.append({"bbox": (cx, cy, cx + cw, cy + ch),
                             "g": 1.0 + ALPHA * p, "prob": p,
                             "crop": Image.new("RGB", (64, 64), (i * 25, 100, 150)),
                             "position": REGION_NAMES[i],
                             "grid_index": (i // 3, i % 3)})
        n = max(len(probs), 1)
        entropy = 0.0 if n <= 1 else -sum(p * math.log(p + 1e-12) for p in probs if p > 0) / math.log(n)
        return children, entropy

    model.expand = expand
    if fixed_k is not None:
        model._select_branch = lambda ranked, k=fixed_k: (ranked[:k], k)
    return model


def run(model):
    message = [dict(type="image", value=Image.new("RGB", (SIZE, SIZE), (10, 20, 30))),
               dict(type="text", value="mock question")]
    model.zoom_search(message)
    return model


def at(name):
    probs = SCENARIOS[name]
    return lambda depth: list(probs)


def boxes(nodes):
    return sorted((n.depth, tuple(int(v) for v in n.bbox)) for n in nodes)


# ---------------------------------------------------------------- retained outlet
def test_pruned_siblings_are_not_candidates():
    m = run(make_model(at("peaked"), 10, fixed_k=1))
    assert len(m.last_evidence_candidates) == 1 and len(m.last_evidence) == 1


def test_two_open_children_per_expansion_give_four_leaves():
    m = run(make_model(at("peaked"), 10, fixed_k=2))
    assert len(m.last_evidence_candidates) == 4


def test_fixed_width_search_sizes():
    for k, calls, cand, final in [(1, 2, 1, 1), (2, 3, 4, 4), (3, 4, 9, 6)]:
        m = run(make_model(at("peaked"), 10, fixed_k=k))
        assert len(m.calls) == calls, k
        assert len(m.last_evidence_candidates) == cand, k
        assert len(m.last_evidence) == final, k


def test_leaves_of_different_depths_coexist():
    m = run(make_model(at("peaked"), 2))
    depths = sorted(n.depth for n in m.last_evidence_candidates)
    assert 2 in depths and 3 in depths


def test_depth_gate_stops_two_children_after_one_evaluation():
    m = run(make_model(at("onehot"), 10, depth_gate=True, fixed_k=2))
    assert len(m.calls) == 1
    assert sum(n.depth == 2 for n in m.last_evidence_candidates) == 2
    assert m.search_stats["ee_exits"] == 2


def test_budget_one_keeps_the_open_children_of_the_root():
    m = run(make_model(at("peaked"), 1))
    assert len(m.calls) == 1
    assert 1 <= len(m.last_evidence_candidates) <= 6
    assert all(n.depth == 2 for n in m.last_evidence_candidates)


def test_budget_two_never_loses_the_frontier():
    m = run(make_model(at("peaked"), 2))
    assert len(m.calls) <= 2 and len(m.last_evidence_candidates) >= 4


def test_root_without_valid_cells_remains_the_evidence():
    m = run(make_model(lambda depth: [] if depth == 1 else list(SCENARIOS["peaked"]), 10))
    assert len(m.last_evidence) == 1 and m.last_evidence[0].depth == 1


def test_uniform_distribution_opens_the_cap_and_spends_seven_evaluations():
    m = run(make_model(at("uniform"), 10))
    assert len(m.calls) == 7 and len(m.last_evidence) == 6


def test_single_peak_without_depth_gate_follows_one_chain():
    m = run(make_model(at("onehot"), 10))
    assert len(m.calls) == 2


def test_two_peaks_open_two_branches():
    m = run(make_model(at("bimodal"), 10))
    assert len(m.calls) == 3


def test_single_valid_cell_descends_without_failing():
    m = run(make_model(lambda depth: [0.6], 10))
    assert len(m.last_evidence) >= 1


def test_equal_scores_are_reproducible():
    a = run(make_model(at("uniform"), 10))
    b = run(make_model(at("uniform"), 10))
    assert boxes(a.last_evidence) == boxes(b.last_evidence)


def _invariants(name, fixed_k, max_step=10):
    m = run(make_model(at("peaked"), max_step, fixed_k=fixed_k))
    cand, fin = m.last_evidence_candidates, m.last_evidence
    assert all(any(f is c for c in cand) for f in fin), name
    assert len(fin) <= 6, name
    paths = [tuple(n.full_path) for n in cand]
    assert not any(p != q and q[:len(p)] == p for p in paths for q in paths), name


def test_dataflow_invariants():
    for name, k in (("top1", 1), ("top2", 2), ("top3", 3)):
        _invariants(name, k)
    _invariants("sparse", None)
    _invariants("sparse-M2", None, max_step=2)


# ---------------------------------------------------------------- merge-gate outlet
def test_merge_gate_is_deterministic_on_uniform_scores():
    """Every region scores alike: the fallback must pick the same one twice."""
    a = run(make_model(at("uniform"), 10, outlet="sigmoid"))
    b = run(make_model(at("uniform"), 10, outlet="sigmoid"))
    assert len(a.last_evidence) == 1 and boxes(a.last_evidence) == boxes(b.last_evidence)


def test_merge_gate_counts_evaluations_not_pops():
    """A stopped region costs nothing: pops exceed the budget, evaluations do not."""
    m = run(make_model(at("peaked"), 3, outlet="sigmoid"))
    assert m.search_stats["pops"] > 3 and len(m.calls) == 3


class _UniformScorer:
    """Decision-model stand-in for tests that keep the real region geometry."""

    def __init__(self):
        self.stats = {"expansions": 0}

    def score(self, crop, question):
        self.stats["expansions"] += 1
        return {letter: {"logit": 0.0, "prob": 1 / 9} for letter in LETTERS}


def _run_image(model, size):
    message = [dict(type="image", value=Image.new("RGB", size, (10, 20, 30))),
               dict(type="text", value="mock question")]
    model.zoom_search(message)
    return model


def _tiny_model(**kwargs):
    model = GeoJeVSearch("unused", max_step=10, depth_limit=3, branch_cap=6,
                         add_position_hint=False, **kwargs)
    model.scorer = _UniformScorer()
    return model


def test_default_outlet_is_the_paper_rule():
    """Algorithm 1 of the paper: leaves of the retained tree, top-K by priority."""
    model = GeoJeVSearch("unused")
    assert model.evidence_outlet == "retained"
    peaked = at("peaked")
    default = run(make_model(peaked, 2))
    retained = run(make_model(peaked, 2, outlet="retained"))
    assert boxes(default.last_evidence) == boxes(retained.last_evidence)


def test_capacity_limited_selection_keeps_top_k_by_priority():
    """Eq. 10: at most K regions, ranked by priority, equal priorities in insertion order."""
    m = run(make_model(at("peaked"), 10, fixed_k=3))       # up to 9 leaves per level
    assert len(m.last_evidence) <= 6
    priorities = [n.confidence for n in m.last_evidence]
    assert priorities == sorted(priorities, reverse=True)
    assert all(any(f is c for c in m.last_evidence_candidates) for f in m.last_evidence)


def test_legacy_accounting_charges_stopped_regions():
    """Replay-only bookkeeping: under the legacy accounting every popped region,
    stopped ones included, uses up the budget."""
    uniform = lambda depth: list(SCENARIOS["uniform"])   # noqa: E731
    new = run(make_model(uniform, 10))
    old = run(make_model(uniform, 10, legacy_accounting=True))
    assert (len(new.calls), new.search_stats["pops"]) == (7, 43)
    assert (len(old.calls), old.search_stats["pops"]) == (7, 10)


def test_legacy_accounting_evaluates_regions_without_cells():
    """A 600 px image: every cell of the root (200 px) is below delta."""
    new = _run_image(_tiny_model(), (600, 600))
    old = _run_image(_tiny_model(legacy_accounting=True), (600, 600))
    # paper accounting: decided geometrically, no evaluation
    assert new.scorer.stats["expansions"] == 0 and new.search_stats["m0_terminals"] == 1
    # legacy accounting: the region is evaluated and yields nothing
    assert old.scorer.stats["expansions"] == 1 and old.search_stats["m0_terminals"] == 0
    for m in (new, old):
        assert len(m.last_evidence) == 1 and m.last_evidence[0].depth == 1


TESTS = [
    test_pruned_siblings_are_not_candidates,
    test_two_open_children_per_expansion_give_four_leaves,
    test_fixed_width_search_sizes,
    test_leaves_of_different_depths_coexist,
    test_depth_gate_stops_two_children_after_one_evaluation,
    test_budget_one_keeps_the_open_children_of_the_root,
    test_budget_two_never_loses_the_frontier,
    test_root_without_valid_cells_remains_the_evidence,
    test_uniform_distribution_opens_the_cap_and_spends_seven_evaluations,
    test_single_peak_without_depth_gate_follows_one_chain,
    test_two_peaks_open_two_branches,
    test_single_valid_cell_descends_without_failing,
    test_equal_scores_are_reproducible,
    test_dataflow_invariants,
    test_merge_gate_is_deterministic_on_uniform_scores,
    test_merge_gate_counts_evaluations_not_pops,
    test_default_outlet_is_the_paper_rule,
    test_capacity_limited_selection_keeps_top_k_by_priority,
    test_legacy_accounting_charges_stopped_regions,
    test_legacy_accounting_evaluates_regions_without_cells,
]
