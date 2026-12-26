"""GriTS: grid table similarity (Smock et al., 2022, arXiv:2203.12555).

Both tables are matrices of cells. The score is the F-score of the most similar pair of
substructures, found with the paper's factored alignment: rows and columns are aligned
independently with dynamic programming.
"""

from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np


def to_matrices(cells):
    """Text matrix and relative-span matrix; a spanning cell fills all of its slots."""
    if not cells:
        return [], []
    height = max(c["row"] + c["rowspan"] for c in cells)
    width = max(c["col"] + c["colspan"] for c in cells)
    text = [["" for _ in range(width)] for _ in range(height)]
    span = [[(0, 0, 1, 1) for _ in range(width)] for _ in range(height)]
    for c in cells:
        for r in range(c["row"], c["row"] + c["rowspan"]):
            for k in range(c["col"], c["col"] + c["colspan"]):
                text[r][k] = c["text"]
                span[r][k] = (
                    c["col"] - k,
                    c["row"] - r,
                    c["col"] - k + c["colspan"],
                    c["row"] - r + c["rowspan"],
                )
    return text, span


@lru_cache(maxsize=200_000)
def text_similarity(a, b):
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


@lru_cache(maxsize=200_000)
def span_similarity(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, width) * max(0, height)
    size = lambda s: (s[2] - s[0]) * (s[3] - s[1])  # noqa: E731
    return inter / (size(a) + size(b) - inter)


def _align(reward):
    """Best monotone alignment. Works on the last two axes; leading axes are batched."""
    *batch, n, m = reward.shape
    best = np.zeros((*batch, n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best[..., i, j] = np.maximum(
                np.maximum(best[..., i - 1, j], best[..., i, j - 1]),
                best[..., i - 1, j - 1] + reward[..., i - 1, j - 1],
            )
    return best


def _pairs(reward):
    best = _align(reward)
    i, j = reward.shape
    pairs = []
    while i and j:
        if best[i, j] == best[i - 1, j]:
            i -= 1
        elif best[i, j] == best[i, j - 1]:
            j -= 1
        else:
            i, j = i - 1, j - 1
            pairs.append((i, j))
    return pairs


def grits(true, pred, similarity):
    if not true or not pred:
        return 0.0
    # reward[row_true, row_pred, col_true, col_pred]
    reward = np.array([[[[similarity(a, b) for b in q] for a in p] for q in pred] for p in true])
    rows = _pairs(_align(reward)[..., -1, -1])
    cols = _pairs(_align(reward.transpose(2, 3, 0, 1))[..., -1, -1])
    total = sum(reward[r, s, c, d] for r, s in rows for c, d in cols)
    return 2 * total / (len(true) * len(true[0]) + len(pred) * len(pred[0]))


def grits_con(true_cells, pred_cells):
    """Similarity of cell text."""
    return grits(to_matrices(true_cells)[0], to_matrices(pred_cells)[0], text_similarity)


def grits_top(true_cells, pred_cells):
    """Similarity of cell topology: which rows and columns each cell spans."""
    return grits(to_matrices(true_cells)[1], to_matrices(pred_cells)[1], span_similarity)
