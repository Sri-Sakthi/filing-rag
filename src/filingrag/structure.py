"""Turn a table image and its words into a grid of cells.

Table Transformer (a DETR variant) predicts boxes for rows, columns, the column header,
projected row headers and spanning cells. The grid is the intersection of rows and
columns; words are then placed into cells by position.
"""

from .boxes import suppress
from .config import settings
from .detect import load_detr, run_detr
from .numbers import is_numeric
from .pdf import group_lines, line_text

ROW, COLUMN = "table row", "table column"
HEADER, SPAN = "table column header", "table spanning cell"
PROJECTED = "table projected row header"


class StructureRecognizer:
    def __init__(self, name=None, threshold=0.5):
        self.processor, self.model = load_detr(name or settings.structure_model)
        self.threshold = threshold

    def detect(self, image):
        size = {"shortest_edge": 1000, "longest_edge": 1000}
        return run_detr(self.processor, self.model, image, size, self.threshold)

    def __call__(self, image, words):
        """`words` must be in the pixel coordinates of `image`."""
        return build_grid(self.detect(image), words, image.size)


def build_grid(dets, words, size, refine=True):
    """Cells as dicts: row, col, rowspan, colspan, text, header.

    `refine` repairs rows that the model merged, using the positions of the numbers.
    """
    rows = _bands([d for d in dets if d["label"] == ROW], axis=1, limit=size[1])
    cols = _bands([d for d in dets if d["label"] == COLUMN], axis=0, limit=size[0])
    if not rows or not cols:
        return []
    if refine:
        rows = _split_merged_rows(rows, cols, words)
    placed = _place_words(rows, cols, words)

    # Drop bands that hold no text at all
    used_rows = [r for r in range(len(rows)) if any(k[0] == r for k in placed)]
    used_cols = [c for c in range(len(cols)) if any(k[1] == c for k in placed)]
    placed = {(used_rows.index(r), used_cols.index(c)): w for (r, c), w in placed.items()}
    rows, cols = [rows[r] for r in used_rows], [cols[c] for c in used_cols]

    header_boxes = [d["box"] for d in dets if d["label"] == HEADER]
    header_rows = {
        i
        for i, (top, bottom) in enumerate(rows)
        for box in header_boxes
        if _shared(top, bottom, box[1], box[3]) > 0.5
    }

    merged = {}
    for r0, r1, c0, c1 in _spans(dets, rows, cols):
        slots = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        if len(slots) > 1 and not any(s in merged for s in slots):
            merged.update({s: (r0, r1, c0, c1) for s in slots})

    cells = []
    for r in range(len(rows)):
        for c in range(len(cols)):
            r0, r1, c0, c1 = merged.get((r, c), (r, r, c, c))
            if (r, c) != (r0, c0):
                continue
            inside = [
                w
                for rr in range(r0, r1 + 1)
                for cc in range(c0, c1 + 1)
                for w in placed.get((rr, cc), [])
            ]
            cells.append(
                {
                    "row": r,
                    "col": c,
                    "rowspan": r1 - r0 + 1,
                    "colspan": c1 - c0 + 1,
                    "text": " ".join(line_text(line) for line in group_lines(inside)),
                    "header": r in header_rows,
                }
            )
    return cells


def _shared(a0, a1, b0, b1):
    """Share of the interval a that lies in b."""
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(a1 - a0, 1e-6)


def _bands(dets, axis, limit):
    """Non-overlapping intervals that together cover the whole table."""
    dets = sorted(suppress(dets), key=lambda d: d["box"][axis] + d["box"][axis + 2])
    if not dets:
        return []
    edges = [0.0]
    for a, b in zip(dets, dets[1:]):
        edges.append((a["box"][axis + 2] + b["box"][axis]) / 2)
    edges.append(float(limit))
    return [(lo, hi) for lo, hi in zip(edges, edges[1:]) if hi > lo]


def _index(value, bands):
    for i, (_, hi) in enumerate(bands):
        if value < hi:
            return i
    return len(bands) - 1


def _place_words(rows, cols, words):
    placed = {}
    for word in words:
        x0, y0, x1, y1 = word["box"]
        key = _index((y0 + y1) / 2, rows), _index((x0 + x1) / 2, cols)
        placed.setdefault(key, []).append(word)
    return placed


def _split_merged_rows(rows, cols, words):
    """Split a predicted row that holds two or more lines of amounts.

    In long statements the model sometimes merges neighbouring rows. Two lines are separate
    rows when both have a complete number in most of the numeric columns. Wrapped labels,
    dates and prose do not meet that test and stay in one row.
    """
    lines = group_lines(words)
    filled = [_numeric_columns(line, cols) for line in lines]
    counts = {c: sum(c in f for f in filled) for c in range(1, len(cols))}
    numeric = {c for c, n in counts.items() if n >= 0.5 * len(rows)}
    if not numeric:
        return rows

    out = []
    for top, bottom in rows:
        amounts = [
            line
            for line, columns in zip(lines, filled)
            if top <= _middle(line) < bottom and len(columns & numeric) >= 0.5 * len(numeric)
        ]
        start = top
        for above, below in zip(amounts, amounts[1:]):
            cut = (max(w["box"][3] for w in above) + min(w["box"][1] for w in below)) / 2
            out.append((start, cut))
            start = cut
        out.append((start, bottom))
    return out


def _middle(line):
    return sum(w["box"][1] + w["box"][3] for w in line) / (2 * len(line))


def _numeric_columns(line, cols):
    by_column = {}
    for word in line:
        column = _index((word["box"][0] + word["box"][2]) / 2, cols)
        by_column.setdefault(column, []).append(word["text"])
    return {c for c, texts in by_column.items() if is_numeric(" ".join(texts).strip(". "))}


def _spans(dets, rows, cols):
    """Row and column ranges covered by spanning cells and projected row headers."""
    for det in sorted(dets, key=lambda d: -d["score"]):
        x0, y0, x1, y1 = det["box"]
        covered_rows = [i for i, (lo, hi) in enumerate(rows) if _shared(lo, hi, y0, y1) > 0.5]
        if not covered_rows:
            continue
        if det["label"] == PROJECTED:
            yield covered_rows[0], covered_rows[0], 0, len(cols) - 1
        elif det["label"] == SPAN:
            covered_cols = [i for i, (lo, hi) in enumerate(cols) if _shared(lo, hi, x0, x1) > 0.5]
            if covered_cols:
                yield covered_rows[0], covered_rows[-1], covered_cols[0], covered_cols[-1]
