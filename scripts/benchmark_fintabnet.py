"""Benchmark table structure extraction on FinTabNet.c.

Download FinTabNet.c-Structure.tar.gz from https://huggingface.co/datasets/bsmock/FinTabNet.c
and unpack it, then:

    python scripts/benchmark_fintabnet.py --data FinTabNet.c-Structure --limit 1000
"""

import argparse
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from filingrag.grits import grits_con, grits_top
from filingrag.numbers import is_numeric, parse_number
from filingrag.structure import StructureRecognizer, build_grid


def read_annotation(path):
    dets = []
    for obj in ET.parse(path).getroot().iter("object"):
        box = [float(obj.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
        dets.append({"label": obj.find("name").text, "score": 1.0, "box": box})
    return dets


def number_scores(true, pred):
    """Correct, predicted and true counts of (row label, value) pairs."""

    def facts(cells):
        labels = {c["row"]: c["text"] for c in cells if c["col"] == 0}
        found = [
            (labels.get(c["row"], ""), c["col"], parse_number(c["text"]))
            for c in cells
            if c["col"] and is_numeric(c["text"])
        ]
        return set(found)

    a, b = facts(true), facts(pred)
    return len(a & b), len(b), len(a)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=1000, help="random sample size, 0 for all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    files = sorted((args.data / args.split).glob("*.xml"))
    if args.limit and args.limit < len(files):
        files = random.Random(args.seed).sample(files, args.limit)
    recognizer = StructureRecognizer(args.model)

    con, top, exact, totals = [], [], 0, [0, 0, 0]
    for n, path in enumerate(files, 1):
        image = Image.open(args.data / "images" / f"{path.stem}.jpg").convert("RGB")
        raw = json.loads((args.data / "words" / f"{path.stem}_words.json").read_text())
        words = [{"text": w["text"], "box": w["bbox"]} for w in raw]
        true = build_grid(read_annotation(path), words, image.size, refine=False)
        pred = build_grid(recognizer.detect(image), words, image.size, not args.no_refine)
        con.append(grits_con(true, pred))
        top.append(grits_top(true, pred))
        exact += con[-1] > 0.99999 and top[-1] > 0.99999
        totals = [a + b for a, b in zip(totals, number_scores(true, pred))]
        if n % 100 == 0:
            print(f"{n}/{len(files)}  GriTS-Con {sum(con) / n:.4f}", flush=True)

    hit, predicted, actual = totals
    result = {
        "dataset": "FinTabNet.c",
        "split": args.split,
        "tables": len(files),
        "seed": args.seed,
        "refine": not args.no_refine,
        "grits_con": round(sum(con) / len(con), 4),
        "grits_top": round(sum(top) / len(top), 4),
        "exact_tables": round(exact / len(files), 4),
        "number_precision": round(hit / predicted, 4),
        "number_recall": round(hit / actual, 4),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
