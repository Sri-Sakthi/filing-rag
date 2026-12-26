"""Benchmark table and figure detection on the financial reports in the DocLayNet test set.

Download data/test-00000-of-00006.parquet from
https://huggingface.co/datasets/docling-project/DocLayNet-v1.2, then:

    python scripts/benchmark_detection.py --data test-00000-of-00006.parquet --limit 300

Needs pyarrow.
"""

import argparse
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from filingrag.boxes import iou
from filingrag.detect import LayoutDetector

TRUE_KINDS = {9: "table", 7: "figure"}


def match(true, pred, threshold=0.5):
    """Number of one-to-one matches, taking predictions from most to least confident."""
    left, hits = list(true), 0
    for det in sorted(pred, key=lambda d: -d["score"]):
        best = max(left, key=lambda box: iou(box, det["box"]), default=None)
        if best is not None and iou(best, det["box"]) >= threshold:
            left.remove(best)
            hits += 1
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    file = pq.ParquetFile(args.data)
    kinds = file.read(columns=["metadata.doc_category"]).to_pylist()
    ids = [i for i, m in enumerate(kinds) if m["metadata"]["doc_category"] == "financial_reports"]
    if args.limit < len(ids):
        ids = random.Random(args.seed).sample(ids, args.limit)
    wanted = set(ids)

    detector = LayoutDetector()
    counts = {kind: [0, 0, 0] for kind in TRUE_KINDS.values()}
    row, done = 0, 0
    for group in range(file.num_row_groups):
        for item in file.read_row_group(group, ["image", "bboxes", "category_id"]).to_pylist():
            row += 1
            if row - 1 not in wanted:
                continue
            pred = detector(Image.open(io.BytesIO(item["image"]["bytes"])).convert("RGB"))
            for category, kind in TRUE_KINDS.items():
                true = [
                    [x, y, x + w, y + h]
                    for (x, y, w, h), c in zip(item["bboxes"], item["category_id"])
                    if c == category
                ]
                found = [d for d in pred if d["kind"] == kind]
                hits = match(true, found)
                for i, n in enumerate((hits, len(found), len(true))):
                    counts[kind][i] += n
            done += 1
            if done % 50 == 0:
                print(f"{done}/{len(ids)}", counts, flush=True)

    result = {"dataset": "DocLayNet v1.2 test, financial reports", "pages": done, "iou": 0.5}
    for kind, (hits, found, true) in counts.items():
        precision, recall = hits / max(found, 1), hits / max(true, 1)
        result[kind] = {
            "instances": true,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
        }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
