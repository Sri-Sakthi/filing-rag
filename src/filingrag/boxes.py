"""Small helpers for [x0, y0, x1, y1] boxes."""


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def iou(a, b):
    inter = intersection(a, b)
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def coverage(inner, outer):
    """Share of `inner` that lies inside `outer`."""
    return intersection(inner, outer) / area(inner) if area(inner) else 0.0


def suppress(dets, threshold=0.5):
    """Greedy suppression: drop a box that mostly overlaps a higher-scoring one."""
    kept = []
    for det in sorted(dets, key=lambda d: -d["score"]):
        if all(
            max(coverage(det["box"], k["box"]), coverage(k["box"], det["box"])) < threshold
            for k in kept
        ):
            kept.append(det)
    return kept
