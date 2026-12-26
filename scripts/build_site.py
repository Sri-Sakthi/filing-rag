"""Write docs/data.js, the data behind the static dashboard in docs/index.html.

    python scripts/build_site.py

Needs data/extracted, data/index and the files in results/.
"""

import json
from pathlib import Path

from filingrag.extract import load
from filingrag.index import Index
from filingrag.tables import split_header
from filingrag.trend import trend

ITEMS = [
    "Total revenue",
    "Total cost of revenue",
    "Gross margin",
    "Research and development",
    "Sales and marketing",
    "General and administrative",
    "Operating income",
    "Net income",
    "Diluted",
    "Net cash from operations",
    "Additions to property and equipment",
    "Total assets",
]
NAMES = {"Diluted": "Diluted earnings per share"}
SEGMENTS = [
    "Productivity and Business Processes",
    "Intelligent Cloud",
    "More Personal Computing",
]
MEASURES = ["Revenue", "Operating income"]


def segment(filings, name, measure):
    """The value each report shows for each year: {year: {report: {value, page, table}}}."""
    years = {}
    for filing in filings:
        for row in trend([filing], measure, name):
            years.setdefault(row["year"], {})[filing["fiscal_year"]] = {
                key: row[key] for key in ("value", "page", "table")
            }
    return years


def tables():
    out = []
    for path in sorted(Path("data/extracted").glob("*/extraction.json"), reverse=True):
        filing = load(path.parent)
        for table in filing["tables"]:
            if not table["facts"]:
                continue
            names, body = split_header(table["cells"])
            lines = [line for line in table["context"].splitlines() if line.strip()]
            out.append(
                {
                    "year": filing["fiscal_year"],
                    "id": table["id"],
                    "page": table["page"],
                    "title": lines[-1].rstrip(":") if lines else "Table",
                    "names": names,
                    "rows": body,
                }
            )
    return out


def main():
    index = Index.load("data/index")
    results = {p.stem: json.loads(p.read_text()) for p in Path("results").glob("*.json")}
    questions = results.pop("rag_replies")
    for item in questions:
        item["sources"] = [
            [c["fiscal_year"], c["page"], c["kind"], c["ref"]]
            for c in index.search(item["question"], results["rag"]["k"])
        ]
    data = {
        "items": [
            {"name": NAMES.get(item, item), "rows": trend(index.filings, item)} for item in ITEMS
        ],
        "segments": {
            name: {m: segment(index.filings, name, m) for m in MEASURES} for name in SEGMENTS
        },
        "questions": questions,
        "tables": tables(),
        "results": results,
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    Path("docs/data.js").write_text(f"window.DATA = {text};\n", encoding="utf-8")
    Path("docs/.nojekyll").touch()
    print(f"docs/data.js: {len(text) // 1024} KB, {len(data['tables'])} tables")


if __name__ == "__main__":
    main()
