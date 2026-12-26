"""Answer a question from retrieved chunks, with page citations and a number check."""

import re

from . import llm
from .index import heading

SYSTEM = """You answer questions about company annual reports (10-K filings).

Rules:
- Use only the numbered sources. If they do not contain the answer, say so.
- Cite the source of every figure like [1] or [2].
- Give the unit printed in the source, for example "$281,724 million".
- Read the column heading carefully so that each figure goes with the right fiscal year.
- A later report can restate earlier years. If two sources give different values for the
  same item and year, use the later report and say that the figure was restated.
- For growth, use the percentage printed in a source if there is one. Otherwise compute it
  and show the calculation.
- Be brief."""


def format_sources(chunks):
    return "\n\n".join(
        f"[{n}] {heading(c)}, page {c['page']} ({c['kind']})\n{c['text']}"
        for n, c in enumerate(chunks, 1)
    )


def unsupported_numbers(answer, chunks):
    """Numbers in the answer that appear in no source: calculated, or made up.

    Citations, years and single digits are ignored.
    """
    pattern = r"\d[\d,]*(?:\.\d+)?"
    normal = lambda n: n.replace(",", "").rstrip(".")  # noqa: E731
    known = {normal(n) for c in chunks for n in re.findall(pattern, c["text"])}
    clean = re.sub(r"\[[\d,\s]+\]", " ", answer)
    out = []
    for number in re.findall(pattern, clean):
        number = number.rstrip(",")
        value = normal(number)
        if re.fullmatch(r"20\d\d|\d", value) or value in known or number in out:
            continue
        out.append(number)
    return out


def ask(index, question, k=8, choice=None):
    chunks = index.search(question, k)
    answer = llm.chat(
        SYSTEM, f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question}", choice
    )
    return {
        "question": question,
        "answer": answer,
        "sources": chunks,
        "unsupported": unsupported_numbers(answer, chunks),
        "model": llm.model_name(choice),
    }
