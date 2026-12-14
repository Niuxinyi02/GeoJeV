"""Evidence outlets: the merge gate (Eqs. 16-17), discovery order, retained leaves."""
import types

from geojev.evidence import discovery_order, merge_gate, select_retained, sigmoid05


def _nodes(scores):
    return [types.SimpleNamespace(confidence=s) for s in scores]


def test_gate_empty_and_single():
    assert merge_gate([]) == []
    only = _nodes([0.4])
    assert merge_gate(only) == only


def test_gate_keeps_regions_above_the_centred_threshold():
    # mu = 0.5; r = sigmoid(5 (c - 0.5)) > 0.6  <=>  c - 0.5 > 0.0408 -> only 0.9
    kept = merge_gate(_nodes([0.1, 0.5, 0.9]))
    assert [n.confidence for n in kept] == [0.9]


def test_gate_falls_back_to_the_best_region_in_list_order():
    # mu = 0.267; r(0.3) = 0.54 < 0.6: nothing passes, the best region is kept
    nodes = _nodes([0.2, 0.3, 0.3])
    kept = merge_gate(nodes)
    assert kept == [nodes[1]]
    assert merge_gate(_nodes([0.3, 0.3, 0.3])) == [_nodes([0.3, 0.3, 0.3])[0]]


def test_gate_truncates_to_k_in_descending_gate_order():
    scores = [0.10, 0.90, 0.55, 0.85, 0.60, 0.80, 0.50, 0.70]   # 0.9, 0.85, 0.8 pass
    kept = merge_gate(_nodes(scores), cap=2)
    assert [n.confidence for n in kept] == [0.9, 0.85]
    # without truncation the passing regions keep their list order
    kept = merge_gate(_nodes(scores), cap=3)
    assert [n.confidence for n in kept] == [0.9, 0.85, 0.8]


def test_gate_is_strictly_greater_than_eta():
    # r(0.5) = 0.5 < 0.6 and r(0.55) ~ 0.562 < 0.6: nothing passes, fallback to the max
    kept = merge_gate(_nodes([0.5, 0.55]))
    assert [n.confidence for n in kept] == [0.55]


def test_sigmoid05():
    assert sigmoid05(0.0) == 0.5
    assert abs(sigmoid05(1.0) - 1 / (1 + pow(2.718281828459045, -5))) < 1e-12


def test_discovery_order_keeps_first_positions_and_drops_duplicates():
    a, b, c = _nodes([0.1, 0.2, 0.3])
    assert discovery_order([a, b], [b, c, a]) == [a, b, c]
    assert discovery_order([], [c]) == [c] and discovery_order([], []) == []


def test_select_retained_copies_or_truncates_in_priority_order():
    nodes = _nodes([0.1, 0.9, 0.5, 0.7])
    assert select_retained(nodes, cap=6) == nodes and select_retained(nodes, 6) is not nodes
    assert [n.confidence for n in select_retained(nodes, cap=2)] == [0.9, 0.7]
    assert select_retained([], cap=2) == []


TESTS = [
    test_gate_empty_and_single,
    test_gate_keeps_regions_above_the_centred_threshold,
    test_gate_falls_back_to_the_best_region_in_list_order,
    test_gate_truncates_to_k_in_descending_gate_order,
    test_gate_is_strictly_greater_than_eta,
    test_sigmoid05,
    test_discovery_order_keeps_first_positions_and_drops_duplicates,
    test_select_retained_copies_or_truncates_in_priority_order,
]
