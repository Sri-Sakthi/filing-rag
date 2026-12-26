"""Streamlit app: streamlit run app.py"""

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import ImageDraw

from filingrag import llm
from filingrag.extract import Extractor, load
from filingrag.index import Index, heading
from filingrag.pdf import Filing
from filingrag.qa import ask
from filingrag.tables import split_header
from filingrag.trend import basis_change, trend

PDFS, EXTRACTED, INDEX = Path("data/pdf"), Path("data/extracted"), Path("data/index")
COLORS = {"tables": "#1f77b4", "figures": "#d95f02"}

st.set_page_config(page_title="Filing RAG", layout="wide")


@st.cache_resource(show_spinner="Loading detection models")
def extractor():
    return Extractor()


@st.cache_resource(show_spinner="Loading search index")
def open_index(_modified):
    return Index.load(INDEX)


@st.cache_data
def open_extraction(folder, _modified):
    return load(folder)


@st.cache_data
def page_image(pdf, number, boxes):
    with Filing(pdf) as filing:
        image = filing.image(number - 1, 110)
    draw = ImageDraw.Draw(image)
    for color, box in boxes:
        draw.rectangle([v * 110 / 72 for v in box], outline=color, width=3)
    return image


def frame(cells):
    names, body = split_header(cells)
    seen, columns = {}, []
    for name in names:  # a data frame needs distinct column names
        seen[name] = seen.get(name, 0) + 1
        columns.append(name + " " * (seen[name] - 1) if name else " " * seen[name])
    return pd.DataFrame(body, columns=columns)


def show_sources(chunks):
    for n, chunk in enumerate(chunks, 1):
        with st.expander(f"[{n}] {heading(chunk)}, page {chunk['page']} ({chunk['kind']})"):
            st.markdown(chunk["text"].replace("$", r"\$"))


def ask_tab(index):
    left, right = st.columns([3, 1])
    question = left.text_input("Question", placeholder="How did revenue grow from 2023 to 2025?")
    choice = right.selectbox(
        "Answer with",
        ["ollama", "openai", "search only"],
        index=["ollama", "openai"].index(llm.backend()),
    )
    if not question:
        return
    if choice == "search only":
        show_sources(index.search(question))
        return
    try:
        with st.spinner(f"Asking {llm.model_name(choice)}"):
            result = ask(index, question, choice=choice)
    except llm.LLMError as error:
        st.error(str(error))
        show_sources(index.search(question))
        return
    st.markdown(result["answer"].replace("$", r"\$"))
    if result["unsupported"]:
        st.warning(
            "Not printed in the sources, so calculated or wrong: "
            + ", ".join(result["unsupported"])
        )
    show_sources(result["sources"])


def trend_tab(index):
    left, right = st.columns(2)
    item = left.text_input("Line item", "Total revenue")
    section = right.text_input("Under heading (optional)", placeholder="Intelligent Cloud")
    rows = trend(index.filings, item, section or None) if item else []
    if not rows:
        st.info("No matching line item.")
        return
    title = " / ".join(t for t in (rows[0]["section"], rows[0]["label"]) if t)
    st.subheader(title)
    data = pd.DataFrame(rows)
    st.bar_chart(data.assign(year=data["year"].astype(str)), x="year", y="value", height=260)
    if basis_change(rows):
        st.warning(
            f"The company restated this item. Values from {basis_change(rows)} on are not "
            "comparable with the years before. Each growth rate is computed within one report."
        )
    data["growth"] = data["growth"].map(lambda g: "" if pd.isna(g) else f"{g:+.1%}")
    data["source"] = [f"FY{r['filing']} report, page {r['page']}" for r in rows]
    data["other reported values"] = [
        ", ".join(f"{text} (FY{filing} report)" for filing, text in r["restated"]) for r in rows
    ]
    shown = ["year", "text", "unit", "growth", "source", "other reported values"]
    st.dataframe(data[shown].rename(columns={"text": "value"}), hide_index=True)


def browse_tab(folders):
    left, right = st.columns([1, 1])
    folder = left.selectbox("Filing", folders, format_func=lambda p: p.name)
    data = open_extraction(folder, (folder / "extraction.json").stat().st_mtime)
    items = {(kind, x["id"]): x for kind in COLORS for x in data[kind]}
    if not items:
        st.info("No tables or figures found in this filing.")
        return
    pages = sorted({x["page"] for x in items.values()})
    page = right.selectbox("Page", pages)
    here = [(kind, x) for (kind, _), x in items.items() if x["page"] == page]
    pdf = PDFS / data["source"]
    if pdf.exists():
        boxes = tuple((COLORS[kind], tuple(x["box"])) for kind, x in here)
        left.image(page_image(str(pdf), page, boxes))
    for kind, x in here:
        right.caption(f"{x['id']}, detection score {x['score']:.2f}")
        if kind == "tables":
            right.dataframe(frame(x["cells"]), hide_index=True)
            csv = (folder / x["csv"]).read_bytes()
            right.download_button("Download CSV", csv, f"{folder.name}_{x['id']}.csv", key=x["id"])
        else:
            right.image(str(folder / "figures" / f"{x['id']}.png"))
            right.text(x["text"] or "No text found in this figure.")


def upload_tab():
    file = st.file_uploader("10-K as PDF", type="pdf")
    left, right = st.columns(2)
    company = left.text_input("Company")
    year = right.number_input("Fiscal year (0 reads it from the cover page)", 0, 2100, 0)
    if not st.button("Extract and index", disabled=not (file and company)):
        return
    name = Path(file.name).name
    PDFS.mkdir(parents=True, exist_ok=True)
    (PDFS / name).write_bytes(file.getbuffer())
    bar = st.progress(0.0, "Extracting. On a CPU this takes several seconds per page.")
    extractor().run(
        PDFS / name,
        EXTRACTED / Path(name).stem,
        company=company,
        fiscal_year=year or None,
        progress=lambda done, total: bar.progress(done / total, f"Page {done} of {total}"),
    )
    with st.spinner("Building the search index"):
        Index.build([p.parent for p in sorted(EXTRACTED.glob("*/extraction.json"))]).save(INDEX)
    st.rerun()


st.title("Filing RAG")
st.caption("Tables, charts and answers from 10-K filings")
folders = [p.parent for p in sorted(EXTRACTED.glob("*/extraction.json"))]
index_file = INDEX / "index.json"
tabs = st.tabs(["Ask", "Trends", "Tables and charts", "Add a filing"])
if index_file.exists():
    index = open_index(index_file.stat().st_mtime)
    with tabs[0]:
        ask_tab(index)
    with tabs[1]:
        trend_tab(index)
else:
    tabs[0].info("Add a filing first, or run the extract and index commands.")
if folders:
    with tabs[2]:
        browse_tab(folders)
with tabs[3]:
    upload_tab()
