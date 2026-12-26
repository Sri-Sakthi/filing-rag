"""Check extracted tables against the tables in the original Word file of a filing.

    python scripts/check_coverage.py report.docx data/extracted/MSFT_FY2025_10K

A table counts as found when one extracted table holds at least 80% of its numbers.
Needs python-docx.
"""

import argparse
import re
from collections import Counter

import docx

from filingrag.extract import load

NUMBER = re.compile(r"\d[\d,]*\.?\d*")
NUMERIC_CELL = re.compile(r"\s*[$(]*\s*[\d,.]+\s*[)%]*\s*")


def word_tables(path):
    """Numbers of every table with at least four numeric cells."""
    for table in docx.Document(path).tables:
        cells = {c._tc: c.text for row in table.rows for c in row.cells}  # merged cells once
        found = Counter(
            n
            for text in cells.values()
            if NUMERIC_CELL.fullmatch(text)
            for n in NUMBER.findall(text)
        )
        if sum(found.values()) >= 4:
            yield found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("docx")
    parser.add_argument("extracted")
    args = parser.parse_args()

    extracted = [
        Counter(n for c in t["cells"] for n in NUMBER.findall(c["text"]))
        for t in load(args.extracted)["tables"]
    ]
    shares = []
    for numbers in word_tables(args.docx):
        best = max(sum((numbers & other).values()) for other in extracted)
        shares.append(best / sum(numbers.values()))
    found = sum(s >= 0.8 for s in shares)
    print(f"{found} of {len(shares)} tables found ({found / len(shares):.1%})")


if __name__ == "__main__":
    main()
