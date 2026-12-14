"""Evidence canvas: the single image that the answering model sees.

Every selected evidence tile (a "node") is pasted into the cell of a gray 3x3 board
that corresponds to the tile's position in the full image, so the model can still
tell *where* the evidence came from. Several tiles that were selected inside the
same cell are first packed into a small inner grid of their own, which keeps their
relative positions recognisable at a finer scale.

The module is self-contained: it needs the standard library and Pillow only.
"""

from PIL import Image

#: Fill colour of the board and of the packing backgrounds.
GRAY = (128, 128, 128)

#: Resampling filter used for every scaling step.
_LANCZOS = Image.Resampling.LANCZOS

#: Side length of the grids. The cell names below describe the 3x3 case.
_K = 3

#: The cells of the 3x3 grid and their ``(row, col)``.
#: ``"middle-center"`` is an accepted alternative spelling of ``"center"``.
SLOT_POSITIONS = {
    "top-left": (0, 0),
    "top-center": (0, 1),
    "top-right": (0, 2),
    "middle-left": (1, 0),
    "center": (1, 1),
    "middle-center": (1, 1),
    "middle-right": (1, 2),
    "bottom-left": (2, 0),
    "bottom-center": (2, 1),
    "bottom-right": (2, 2),
}

#: Where a node without a usable cell name goes.
_CENTRE = (1, 1)


def crop(image, bbox):
    """Return the RGB crop of ``image`` at ``bbox = (x1, y1, x2, y2)``."""
    tile = image.crop(tuple(int(v) for v in bbox))
    if tile.mode != "RGB":
        tile = tile.convert("RGB")
    return tile


def compose_evidence_canvas(image, nodes, grid_k=3):
    """Compose the evidence canvas of ``nodes`` over the full ``image``.

    ``nodes`` is an ordered sequence of evidence regions. Each node exposes
    ``bbox`` (full-image pixel coordinates), ``eroded_image`` (the tile at native
    resolution, or ``None``), ``root_grid_position`` (name of its cell in the full
    image, or ``None`` for the centre) and ``full_path`` (one cell name per search
    level). ``grid_k`` is the side length of the outer board.

    Returns a PIL image in mode ``"RGB"``; with no node, ``image`` itself. The
    input image is never modified.
    """
    nodes = list(nodes)
    if not nodes:  # R1
        return image

    # R2: group by slot, keeping the given order inside each group. The tile of a
    # node is its eroded image when the search produced one, else a fresh crop.
    slots = {}
    for node in nodes:
        tile = node.eroded_image
        if tile is None:
            tile = crop(image, node.bbox)
        position = _slot_position(node.root_grid_position)
        slots.setdefault(position, []).append((node, tile))

    size = image.size
    slot_images = {}
    for position, entries in slots.items():
        if len(entries) == 1:  # R4
            slot_images[position] = entries[0][1]
        else:  # R5
            slot_images[position] = _pack_slot(entries, _cell_box(size, position, grid_k))

    # R6: all slot images are brought to the same (max_w, max_h) box. The aspect
    # ratio is deliberately not preserved, so that the board stays a regular grid.
    max_w = max(tile.size[0] for tile in slot_images.values())
    max_h = max(tile.size[1] for tile in slot_images.values())

    # R7: slots without tiles keep the gray fill.
    canvas = Image.new("RGB", (grid_k * max_w, grid_k * max_h), GRAY)
    for (row, col), tile in slot_images.items():
        if tile.size[0] != max_w or tile.size[1] != max_h:
            tile = tile.resize((max_w, max_h), _LANCZOS)
        canvas.paste(tile, (col * max_w, row * max_h))
    return canvas


def _slot_position(name):
    """The ``(row, col)`` of a cell name; ``None`` and unknown names mean the centre."""
    if name is None:
        return _CENTRE
    return SLOT_POSITIONS.get(name, _CENTRE)


def _cell_box(image_size, position, grid_k):
    """R3: the box of a board cell in the full image.

    The image is divided with integer arithmetic; the leftover pixels (the remainder
    of the division) go to the last row and column so that the cells cover the image
    exactly.
    """
    width, height = image_size
    row, col = position
    cell_w, cell_h = width // grid_k, height // grid_k
    x1 = col * cell_w
    x2 = width if col == grid_k - 1 else (col + 1) * cell_w
    y1 = row * cell_h
    y2 = height if row == grid_k - 1 else (row + 1) * cell_h
    return x1, y1, x2, y2


def _inner_cell(node, cell_box):
    """R5a: the ``(row, col)`` of a tile inside the inner 3x3 grid of its slot.

    The search path knows the cell when the tile comes from the second level or
    deeper. Otherwise the cell is derived from where the centre of the tile lies.
    """
    path = node.full_path or ()
    if len(path) >= 2:
        return _slot_position(path[1])

    x1, y1, x2, y2 = cell_box
    bx1, by1, bx2, by2 = node.bbox
    cx = (bx1 + bx2) / 2 - x1
    cy = (by1 + by2) / 2 - y1
    col = min(max(int(cx / ((x2 - x1) / _K)), 0), _K - 1)
    row = min(max(int(cy / ((y2 - y1) / _K)), 0), _K - 1)
    return row, col


def _stack(tiles):
    """R5c: stack ``tiles`` vertically, every tile scaled to the widest width.

    A tile that already has the target width is not resampled, so a lone tile is
    never altered by an unnecessary filtering pass.
    """
    max_w = max(tile.size[0] for tile in tiles)
    scaled = []
    for tile in tiles:
        w, h = tile.size
        if w != max_w:
            tile = tile.resize((max_w, int(h * max_w / w)), _LANCZOS)
        scaled.append(tile)

    stack = Image.new("RGB", (max_w, sum(tile.size[1] for tile in scaled)), GRAY)
    y = 0
    for tile in scaled:
        stack.paste(tile, (0, y))
        y += tile.size[1]
    return stack


def _pack_slot(entries, cell_box):
    """R5: pack the ``(node, tile)`` pairs of one slot into a dense inner grid.

    Only the inner rows and columns that hold a tile are kept, so that two tiles in
    neighbouring cells end up next to each other instead of being separated by an
    empty cell.
    """
    # R5a + R5b: assign the inner cells; tiles of one cell keep their node order.
    cells = {}
    for node, tile in entries:
        cells.setdefault(_inner_cell(node, cell_box), []).append(tile)
    rows = sorted({row for row, _ in cells})
    cols = sorted({col for _, col in cells})

    # R5c.
    packed = {cell: tiles[0] if len(tiles) == 1 else _stack(tiles) for cell, tiles in cells.items()}

    # R5d: a row is as tall as its tallest cell, a column as wide as its widest
    # cell. (Every kept row and column holds a cell, so the default never applies;
    # it only guards against an empty row or column.)
    row_heights = {
        row: max((img.size[1] for (r, _), img in packed.items() if r == row), default=100)
        for row in rows
    }
    col_widths = {
        col: max((img.size[0] for (_, c), img in packed.items() if c == col), default=100)
        for col in cols
    }

    # R5e: fit every cell into its row/column box. The resize is unconditional, so
    # that all cells of the grid get the same filtering even when a cell already
    # has the right size. Offsets advance over empty cells too, which stay gray.
    canvas = Image.new("RGB", (sum(col_widths.values()), sum(row_heights.values())), GRAY)
    y = 0
    for row in rows:
        x = 0
        for col in cols:
            img = packed.get((row, col))
            if img is not None:
                canvas.paste(img.resize((col_widths[col], row_heights[row]), _LANCZOS), (x, y))
            x += col_widths[col]
        y += row_heights[row]
    return canvas
