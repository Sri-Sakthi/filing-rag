import json

import numpy as np
import pytest

from filingrag.boxes import iou, suppress
from filingrag.cli import parse_pages
from filingrag.grits import grits_con, grits_top
from filingrag.index import Index, chunk_filing, years_in
from filingrag.numbers import is_numeric, parse_number
from filingrag.pdf import group_lines
from filingrag.qa import unsupported_numbers
from filingrag.structure import COLUMN, HEADER, PROJECTED, ROW, build_grid
from filingrag.tables import facts, infer_header, split_header, to_markdown, write_csv
from filingrag.trend import basis_change, growth, trend


def cell(row, col, text, header=False, colspan=1):
    return {
        "row": row,
        "col": col,
        "rowspan": 1,
        "colspan": colspan,
        "text": text,
        "header": header,
    }


def table(rows, header_rows=1, **extra):
    cells = [
        cell(r, c, t, r < header_rows) for r, row in enumerate(rows) for c, t in enumerate(row)
    ]
    return {"id": "p001_t1", "page": 1, "context": "", "cells": cells, **extra}


def word(text, x, y, width=20, height=10):
    return {"text": text, "box": [x, y, x + width, y + height]}


def det(label, *box, score=0.9):
    return {"label": label, "score": score, "box": list(box)}


@pytest.mark.parametrize(
    "text, value",
    [
        ("$ 281,724", 281724),
        ("(1,646)", -1646),
        ("$ (4,901)", -4901),
        ("(9)%", -9),
        ("15%", 15),
        ("13.64", 13.64),
        ("—", 0),
        ("Revenue", None),
        ("June 30, 2025", None),
        ("", None),
    ],
)
def test_parse_number(text, value):
    assert parse_number(text) == value


def test_is_numeric_rejects_dash():
    assert is_numeric("12") and not is_numeric("—")


def test_boxes():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert iou([0, 0, 10, 10], [20, 0, 30, 10]) == 0
    kept = suppress([det("t", 0, 0, 10, 10, score=0.6), det("t", 1, 0, 10, 10, score=0.8)])
    assert [d["score"] for d in kept] == [0.8]


def test_group_lines_orders_words():
    lines = group_lines([word("b", 50, 1), word("a", 0, 0), word("c", 0, 30)])
    assert [[w["text"] for w in line] for line in lines] == [["a", "b"], ["c"]]


def grid_dets(rows):
    dets = [det(COLUMN, 0, 0, 100, 200), det(COLUMN, 100, 0, 200, 200)]
    return dets + [det(ROW, 0, top, 200, bottom) for top, bottom in rows]


def test_build_grid_places_words_and_header():
    words = [word("2025", 120, 5), word("Net", 0, 25), word("income", 30, 25), word("101", 120, 25)]
    dets = grid_dets([(0, 20), (20, 40)]) + [det(HEADER, 0, 0, 200, 20)]
    cells = build_grid(dets, words, (200, 40))
    assert [c["text"] for c in cells] == ["", "2025", "Net income", "101"]
    assert [c["header"] for c in cells] == [True, True, False, False]


def test_build_grid_splits_merged_amount_rows():
    words = []
    for i, amount in enumerate(["10", "20", "30", "40"]):
        words += [word(f"row{i}", 0, 5 + 20 * i), word(amount, 120, 5 + 20 * i)]
    cells = build_grid(grid_dets([(0, 20), (20, 60), (60, 80)]), words, (200, 80))
    assert [c["text"] for c in cells if c["col"] == 1] == ["10", "20", "30", "40"]


def test_build_grid_keeps_wrapped_label_in_one_row():
    words = [
        word("Total", 0, 5),
        word("5", 120, 5),
        word("Long", 0, 25),
        word("label", 0, 40),
        word("7", 120, 40),
    ]
    cells = build_grid(grid_dets([(0, 20), (20, 55)]), words, (200, 55))
    assert [c["text"] for c in cells] == ["Total", "5", "Long label", "7"]


def test_projected_row_header_spans_all_columns():
    words = [word("Assets", 0, 5), word("Cash", 0, 25), word("5", 120, 25)]
    dets = grid_dets([(0, 20), (20, 40)]) + [det(PROJECTED, 0, 0, 200, 20)]
    first = build_grid(dets, words, (200, 40))[0]
    assert (first["text"], first["colspan"]) == ("Assets", 2)


def test_grits():
    a = table([["", "2025"], ["Revenue", "10"]])["cells"]
    b = table([["", "2025"], ["Revenue", "10"], ["Cost", "4"]])["cells"]
    assert grits_con(a, a) == grits_top(a, a) == pytest.approx(1)
    assert grits_con(a, b) == pytest.approx(2 * 4 / (4 + 6))
    assert grits_con(a, []) == 0


def test_multi_row_header_is_joined(tmp_path):
    cells = [cell(0, 0, "", True), cell(0, 1, "Year", True, colspan=2)]
    cells += [cell(1, 0, "", True), cell(1, 1, "2025", True), cell(1, 2, "2024", True)]
    cells += [cell(2, 0, "Revenue"), cell(2, 1, "2"), cell(2, 2, "1")]
    names, body = split_header(cells)
    assert names == ["", "Year 2025", "Year 2024"] and body == [["Revenue", "2", "1"]]
    assert to_markdown(names, body).splitlines()[1] == "|---|---|---|"
    write_csv(cells, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().splitlines()[1] == "Revenue,2,1"


def test_infer_header_uses_year_row():
    rows = [["(In millions)", ""], ["June 30,", "2025"], ["Cash", "30"]]
    cells = infer_header(table(rows, header_rows=0)["cells"])
    assert {c["row"] for c in cells if c["header"]} == {0, 1}
    plain = infer_header(table([["Cash", "30"]], header_rows=0)["cells"])
    assert not any(c["header"] for c in plain)


def test_facts_track_section_year_and_scale():
    t = table(
        [["(In millions)", "2025", "2024"], ["Cloud", "", ""], ["Revenue", "$ 9", "(4)"]],
    )
    found = facts(t)
    assert [(f["section"], f["year"], f["value"], f["scale"]) for f in found] == [
        ("Cloud", 2025, 9, 1e6),
        ("Cloud", 2024, -4, 1e6),
    ]


def filing(year, rows):
    t = table(rows, context="INCOME STATEMENTS")
    t["facts"] = facts(t)
    return {
        "company": "Acme",
        "fiscal_year": year,
        "source": f"{year}.pdf",
        "pages": [{"page": 1, "text": "Acme sells anvils to customers. " * 10}],
        "tables": [t],
        "figures": [],
        "facts": t["facts"],
    }


FILINGS = [
    filing(2024, [["", "2024", "2023"], ["Total revenue", "120", "100"]]),
    filing(2025, [["", "2025", "2024"], ["Total revenue", "150", "125"]]),
]


def test_trend_prefers_latest_filing_and_reports_restatement():
    rows = trend(FILINGS, "total revenue")
    assert [r["value"] for r in rows] == [100, 125, 150]
    # 2024 was restated from 120 to 125, so its growth comes from the 2024 report alone
    assert rows[1]["growth"] == pytest.approx(0.2) and rows[1]["growth_filing"] == 2024
    assert rows[2]["growth"] == pytest.approx(0.2) and rows[2]["growth_filing"] == 2025
    assert rows[1]["restated"] == [(2024, "120")]
    assert basis_change(rows) == 2024
    assert trend(FILINGS, "goodwill") == []


@pytest.mark.parametrize(
    "question, years",
    [
        ("Revenue in 2024?", {2024}),
        ("FY24 and FY2025 profit", {2024, 2025}),
        ("growth from 2023 to 2025", {2023, 2024, 2025}),
        ("2023-2025 trend", {2023, 2024, 2025}),
        ("total revenue", set()),
    ],
)
def test_years_in(question, years):
    assert years_in(question) == years


class FakeEmbedder:
    def __call__(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)


def make_index():
    chunks = [c for f in FILINGS for c in chunk_filing(f)]
    return Index(chunks, FakeEmbedder()([""] * len(chunks)), FILINGS, FakeEmbedder())


def test_search_covers_every_year_asked_about(tmp_path):
    index = make_index()
    both = index.search("total revenue in 2024 and 2025", k=2)
    assert {c["fiscal_year"] for c in both} == {2024, 2025}
    # 2023 has no filing of its own, the 2024 report covers it
    assert {c["fiscal_year"] for c in index.search("revenue in 2023", k=2)} == {2024}
    index.save(tmp_path)
    again = Index.load(tmp_path, FakeEmbedder())
    assert again.search("total revenue", 1) == index.search("total revenue", 1)
    assert json.loads((tmp_path / "index.json").read_text())["filings"]


def test_unsupported_numbers():
    chunks = [{"text": "Revenue | $ 281,724 | 15%"}]
    answer = "Revenue was $281,724 million in 2025 [1], up 15% [12], or $36,602 million."
    assert unsupported_numbers(answer, chunks) == ["36,602"]


def test_parse_pages():
    assert parse_pages("1-3,7") == [1, 2, 3, 7] and parse_pages(None) is None


def test_trend_matches_segment_tables_in_either_layout():
    filings = [
        filing(2024, [["", "2024"], ["Revenue", ""], ["Cloud", "105"], ["Total", "245"]]),
        filing(2025, [["", "2025", "2024"], ["Cloud", "", ""], ["Revenue", "106", "87"]]),
    ]
    rows = trend(filings, "revenue", section="cloud")
    assert [(r["year"], r["value"]) for r in rows] == [(2024, 87), (2025, 106)]
    assert rows[0]["restated"] == [(2024, "105")]


def test_growth():
    assert growth(100, 125) == pytest.approx(0.25)
    assert growth(-28, -56) == pytest.approx(1)
    assert growth(-5, 5) is None and growth(0, 5) is None


def test_total_row_closes_section():
    t = table([["", "2025"], ["Cost", ""], ["Product", "1"], ["Total cost", "1"], ["R&D", "2"]])
    assert [f["section"] for f in facts(t)] == ["Cost", "Cost", ""]
