"""Work with extracted tables: headers, CSV, Markdown and numeric facts."""

import csv
import re

from .numbers import is_numeric, parse_number

YEAR = re.compile(r"\b(20\d\d)\b")
SCALES = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}


def to_matrix(cells, fill_spans=False):
    """Rows of text. A spanning cell sits in its first slot, or in all with `fill_spans`."""
    if not cells:
        return []
    height = max(c["row"] + c["rowspan"] for c in cells)
    width = max(c["col"] + c["colspan"] for c in cells)
    grid = [[""] * width for _ in range(height)]
    for c in cells:
        grid[c["row"]][c["col"]] = c["text"]
        if fill_spans:
            for r in range(c["row"], c["row"] + c["rowspan"]):
                for k in range(c["col"], c["col"] + c["colspan"]):
                    grid[r][k] = c["text"]
    return grid


def infer_header(cells):
    """Mark the leading rows as header when the model predicted none.

    They are the rows above the first amount, provided they name at least one year.
    """
    if not cells or any(c["header"] for c in cells):
        return cells
    leading = []
    for r, row in enumerate(to_matrix(cells)):
        values = [v for v in row[1:] if v]
        if any(is_numeric(v) and not YEAR.fullmatch(v) for v in values):
            break
        leading.append((r, any(YEAR.search(v) for v in values)))
    last = max((r for r, has_year in leading if has_year), default=-1)
    return [{**c, "header": c["row"] <= last} for c in cells]


def split_header(cells):
    """Column names (multi-row headers joined) and the body rows."""
    grid = to_matrix(cells, fill_spans=True)
    header_rows = sorted({c["row"] for c in cells if c["header"]})
    width = len(grid[0]) if grid else 0
    names = []
    for col in range(width):
        parts = []
        for r in header_rows:
            if grid[r][col] and grid[r][col] not in parts:
                parts.append(grid[r][col])
        names.append(" ".join(parts))
    body = [row for r, row in enumerate(to_matrix(cells)) if r not in header_rows]
    return names, body


def write_csv(cells, path):
    names, body = split_header(cells)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if any(names):
            writer.writerow(names)
        writer.writerows(body)


def to_markdown(names, rows):
    def line(values):
        return "| " + " | ".join(v.replace("|", "/") for v in values) + " |"

    return "\n".join([line(names), "|" + "---|" * len(names), *(line(r) for r in rows)])


def scale_of(text):
    match = re.search(r"\bin\s+(thousands|millions|billions)\b", text, re.I)
    return SCALES[match.group(1).lower()] if match else 1.0


def facts(table):
    """Numeric cells under a year heading: label, section, year, value, scale, text.

    Values are kept as printed. `scale` says what to multiply amounts by.
    """
    names, body = split_header(table["cells"])
    years = {}
    for col, name in enumerate(names):
        found = set(YEAR.findall(name))
        if col and len(found) == 1:
            years[col] = int(found.pop())
    if not years:
        return []
    scale = scale_of(" ".join([table.get("context", ""), *names]))
    out, section = [], ""
    for row in body:
        label = row[0].strip()
        values = {c: row[c] for c in years if c < len(row) and is_numeric(row[c])}
        if not values:
            section = label.rstrip(":") or section
            continue
        for col, text in values.items():
            out.append(
                {
                    "label": label,
                    "section": section,
                    "year": years[col],
                    "value": parse_number(text),
                    "percent": "%" in text,
                    "scale": scale,
                    "text": text,
                    "page": table["page"],
                    "table": table["id"],
                }
            )
        if label.lower().startswith("total"):  # a total closes its section
            section = ""
    return out
