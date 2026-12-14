"""Evidence canvas: layout rules."""
import types

import numpy as np
from PIL import Image

from geojev.canvas import compose_evidence_canvas

GRAY = 128


def _image(seed, size):
    w, h = size
    return Image.fromarray(np.random.default_rng(seed).integers(
        0, 256, size=(h, w, 3), dtype=np.uint8))


def _node(image, spec):
    bbox = tuple(spec["bbox"])
    return types.SimpleNamespace(bbox=bbox, eroded_image=image.crop(bbox),
                                 root_grid_position=spec["root"],
                                 full_path=list(spec["path"]))


def _cell(pixels, row, col):
    """The pixels of one cell of a board made of nine equal cells."""
    cell_h, cell_w = pixels.shape[0] // 3, pixels.shape[1] // 3
    return pixels[row * cell_h:(row + 1) * cell_h, col * cell_w:(col + 1) * cell_w]


def _assert_gray(cell):
    assert np.all(cell == GRAY)


def test_no_evidence_returns_the_original_image():
    image = _image(1, (300, 300))
    assert compose_evidence_canvas(image, []) is image


def test_single_centre_tile_is_drawn_in_the_centre_slot():
    image = _image(2, (900, 900))
    node = _node(image, {"bbox": [300, 300, 600, 600], "root": "center", "path": ["center"]})
    out = np.asarray(compose_evidence_canvas(image, [node]).convert("RGB"))
    assert out.shape == (900, 900, 3)
    slot = out[300:600, 300:600]
    assert np.array_equal(slot, np.asarray(image.crop((300, 300, 600, 600))))
    gray = np.all(out == 128, axis=2)
    assert gray[:300].all() and gray[600:].all() and gray[:, :300].all() and gray[:, 600:].all()


def test_result_is_rgb_and_input_is_untouched():
    image = _image(3, (600, 600))
    before = np.asarray(image).copy()
    nodes = [_node(image, {"bbox": [0, 0, 200, 200], "root": "top-left", "path": ["top-left"]})]
    out = compose_evidence_canvas(image, nodes)
    assert out.mode == "RGB" and np.array_equal(np.asarray(image), before)


def test_tile_goes_to_the_board_cell_named_by_its_root_position():
    cells = {"top-left": (0, 0), "middle-right": (1, 2), "center": (1, 1),
             "middle-center": (1, 1), "bottom-right": (2, 2)}
    image = _image(4, (900, 900))
    tile = np.asarray(image.crop((600, 600, 900, 900)))
    for name, (row, col) in cells.items():
        node = _node(image, {"bbox": [600, 600, 900, 900], "root": name, "path": [name]})
        out = np.asarray(compose_evidence_canvas(image, [node]).convert("RGB"))
        assert out.shape == (900, 900, 3), name
        for r in range(3):
            for c in range(3):
                if (r, c) == (row, col):
                    assert np.array_equal(_cell(out, r, c), tile), name
                else:
                    _assert_gray(_cell(out, r, c))


def test_tile_without_a_usable_cell_name_goes_to_the_centre():
    image = _image(5, (900, 900))
    tile = np.asarray(image.crop((0, 0, 300, 300)))
    for root in (None, "somewhere-else"):
        node = _node(image, {"bbox": [0, 0, 300, 300], "root": root, "path": []})
        out = np.asarray(compose_evidence_canvas(image, [node]).convert("RGB"))
        assert np.array_equal(_cell(out, 1, 1), tile), root
        _assert_gray(_cell(out, 0, 0))


def test_tiles_of_different_sizes_fill_cells_of_the_largest():
    image = _image(6, (900, 900))
    wide = _node(image, {"bbox": [0, 0, 300, 100], "root": "top-left", "path": ["top-left"]})
    big = _node(image, {"bbox": [600, 600, 900, 900], "root": "bottom-right",
                        "path": ["bottom-right"]})
    out = compose_evidence_canvas(image, [wide, big])
    # every cell has the size of the largest tile; the aspect ratio is not kept
    assert out.size == (900, 900)
    pixels = np.asarray(out.convert("RGB"))
    assert np.array_equal(_cell(pixels, 2, 2), np.asarray(big.eroded_image))
    assert not np.all(_cell(pixels, 0, 0) == GRAY)
    _assert_gray(_cell(pixels, 1, 1))


def test_two_tiles_of_one_cell_in_neighbouring_cells_are_packed_side_by_side():
    image = _image(7, (900, 900))
    spec = [{"bbox": [0, 0, 100, 100], "root": "center", "path": ["center", "top-left"]},
            {"bbox": [500, 500, 600, 600], "root": "center", "path": ["center", "top-right"]}]
    out = compose_evidence_canvas(image, [_node(image, s) for s in spec])
    # the cell holds two 100 px tiles next to each other; the board is three cells wide
    assert out.size == (600, 300)


def test_two_tiles_of_one_inner_cell_are_stacked():
    image = _image(8, (900, 900))
    spec = [{"bbox": [0, 0, 100, 100], "root": "center", "path": ["center", "top-left"]},
            {"bbox": [500, 500, 600, 600], "root": "center", "path": ["center", "top-left"]}]
    out = compose_evidence_canvas(image, [_node(image, s) for s in spec])
    # the cell holds two 100 px tiles one above the other; the board is three cells tall
    assert out.size == (300, 600)


def test_inner_cell_of_a_short_path_comes_from_the_tile_centre():
    image = _image(9, (900, 900))
    spec = [{"bbox": [10, 10, 60, 60], "root": "top-left", "path": ["top-left"]},
            {"bbox": [250, 250, 290, 290], "root": "top-left", "path": ["top-left"]}]
    out = compose_evidence_canvas(image, [_node(image, s) for s in spec])
    # a 50 px tile in the upper-left ninth and a 40 px tile in the lower-right ninth of
    # the cell: 50 + 40 for each dimension of the cell, three cells for the board
    assert out.size == (270, 270)


TESTS = [
    test_no_evidence_returns_the_original_image,
    test_single_centre_tile_is_drawn_in_the_centre_slot,
    test_result_is_rgb_and_input_is_untouched,
    test_tile_goes_to_the_board_cell_named_by_its_root_position,
    test_tile_without_a_usable_cell_name_goes_to_the_centre,
    test_tiles_of_different_sizes_fill_cells_of_the_largest,
    test_two_tiles_of_one_cell_in_neighbouring_cells_are_packed_side_by_side,
    test_two_tiles_of_one_inner_cell_are_stacked,
    test_inner_cell_of_a_short_path_comes_from_the_tile_centre,
]
