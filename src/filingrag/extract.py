"""PDF in, structured tables, charts and text out."""

import json
import re
from pathlib import Path

from .boxes import coverage
from .config import settings
from .detect import LayoutDetector
from .numbers import is_numeric
from .pdf import Filing, detect_fiscal_year, group_lines, line_text, ocr_words
from .structure import StructureRecognizer
from .tables import facts, infer_header, write_csv

TABLE_MARGIN = 3  # points added around a detected table
MIN_CHART_NUMBERS = 4
CONTEXT_LINES = 4  # text lines above a table kept as its title


class Extractor:
    def __init__(self, layout=None, structure=None):
        self.layout = layout or LayoutDetector()
        self.structure = structure or StructureRecognizer()

    def run(self, pdf, out_dir, company=None, fiscal_year=None, pages=None, progress=None):
        """Extract `pages` (1-based, default all) and write the results to `out_dir`."""
        out = Path(out_dir)
        for name in ("tables", "figures"):
            (out / name).mkdir(parents=True, exist_ok=True)
            for old in (out / name).iterdir():
                old.unlink()

        with Filing(pdf) as filing:
            numbers = [p for p in (pages or range(1, len(filing) + 1)) if 1 <= p <= len(filing)]
            result = {
                "source": Path(pdf).name,
                "company": company or Path(pdf).stem.split("_")[0],
                "fiscal_year": fiscal_year or detect_fiscal_year(filing),
                "pages": [],
                "tables": [],
                "figures": [],
            }
            for done, number in enumerate(numbers, 1):
                page = self.page(filing, number, out)
                for key in ("tables", "figures"):
                    result[key].extend(page.pop(key))
                result["pages"].append(page)
                if progress:
                    progress(done, len(numbers))

        for table in result["tables"]:
            write_csv(table["cells"], out / table["csv"])
            table["facts"] = facts(table)
        (out / "extraction.json").write_text(
            json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        return result

    def page(self, filing, number, out):
        image = filing.image(number - 1, settings.dpi)
        words = filing.words(number - 1)
        scale = settings.dpi / 72
        found = {"table": [], "figure": []}
        for det in self.layout(image):
            det["box"] = [round(v / scale, 1) for v in det["box"]]
            found[det["kind"]].append(det)

        tables, used = [], []
        for det in sorted(found["table"], key=lambda d: d["box"][1]):
            box = _fit(det["box"], words, TABLE_MARGIN)
            inside = [w for w in words if coverage(w["box"], box) > 0.5]
            crop = image.crop([round(v * scale) for v in box])
            local = [
                {
                    "text": w["text"],
                    "box": [(v - box[i % 2]) * scale for i, v in enumerate(w["box"])],
                }
                for w in inside
            ]
            cells = infer_header(self.structure(crop, local))
            # A table needs at least two columns and a number to be worth keeping
            if not cells or max(c["col"] for c in cells) < 1:
                continue
            if not any(is_numeric(c["text"]) for c in cells):
                continue
            name = f"p{number:03d}_t{len(tables) + 1}"
            tables.append(
                {
                    "id": name,
                    "page": number,
                    "box": [round(v, 1) for v in box],
                    "score": round(det["score"], 3),
                    "context": _context(box, words),
                    "csv": f"tables/{name}.csv",
                    "cells": cells,
                }
            )
            used.extend(id(w) for w in inside)

        figures = []
        for det in sorted(found["figure"], key=lambda d: d["box"][1]):
            x0, y0, x1, y1 = det["box"]
            if x1 - x0 < 100 or y1 - y0 < 60:  # logos and icons
                continue
            name = f"p{number:03d}_f{len(figures) + 1}"
            crop = image.crop([round(v * scale) for v in det["box"]])
            crop.save(out / "figures" / f"{name}.png")
            figures.append({"id": name, "page": number, **describe_figure(det, crop, words)})
            used.extend(id(w) for w in words if coverage(w["box"], det["box"]) > 0.5)

        skip = set(used)
        text = "\n".join(
            line_text(line) for line in group_lines([w for w in words if id(w) not in skip])
        )
        return {"page": number, "text": text, "tables": tables, "figures": figures}


def describe_figure(det, crop, words):
    """Title, printed text and numbers of a figure. Values are not read off the axes."""
    inside = [w for w in words if coverage(w["box"], det["box"]) > 0.5]
    numbers = [w["text"] for w in inside if is_numeric(w["text"])]
    if len(numbers) < MIN_CHART_NUMBERS:  # the plot may be a bitmap, so read it with OCR
        read = ocr_words(crop.resize((crop.width * 2, crop.height * 2)))
        if len(read) > len(inside):
            inside = read
            numbers = [w["text"] for w in inside if is_numeric(w["text"])]
    text = "\n".join(line_text(line) for line in group_lines(inside))
    return {
        "box": det["box"],
        "score": round(det["score"], 3),
        "context": _context(det["box"], words),
        "text": text,
        "numbers": numbers,
        # Axis ticks and data labels: a chart prints several numbers, a photo or logo does not
        "chart": len(numbers) >= MIN_CHART_NUMBERS,
    }


def _fit(box, words, margin):
    """Grow the box so that no word on its edge is cut in half."""
    x0, y0, x1, y1 = box
    for w in words:
        if coverage(w["box"], box) > 0.3:
            x0, y0 = min(x0, w["box"][0]), min(y0, w["box"][1])
            x1, y1 = max(x1, w["box"][2]), max(y1, w["box"][3])
    return [max(0, x0 - margin), max(0, y0 - margin), x1 + margin, y1 + margin]


def _context(box, words):
    above = [
        w
        for w in words
        if (w["box"][1] + w["box"][3]) / 2 <= box[1] + 2 and coverage(w["box"], box) <= 0.5
    ]
    lines = [line_text(line) for line in group_lines(above)]
    lines = [t for t in lines if not re.fullmatch(r"(PART [IV]+|Item \d+\w?|\d+)", t.strip())]
    return "\n".join(lines[-CONTEXT_LINES:])


def load(out_dir):
    return json.loads((Path(out_dir) / "extraction.json").read_text(encoding="utf-8"))
