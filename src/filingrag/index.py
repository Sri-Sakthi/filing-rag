"""Hybrid search over tables, chart text and page text from one or more filings."""

import json
import re
from itertools import zip_longest
from pathlib import Path

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoTokenizer

from .config import settings
from .extract import load
from .tables import split_header, to_markdown

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
TEXT_WORDS, TEXT_OVERLAP, TABLE_ROWS = 180, 40, 20


class Embedder:
    def __init__(self, name=None):
        name = name or settings.embed_model
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, texts, batch=32):
        order = np.argsort([len(t) for t in texts])  # similar lengths together, less padding
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for i in range(0, len(texts), batch):
            ids = order[i : i + batch]
            tokens = self.tokenizer(
                [texts[j] for j in ids],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            vectors = self.model(**tokens).last_hidden_state[:, 0]
            out[ids] = torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
        return out


def chunk_filing(filing):
    """Chunks as dicts: text, kind, page, ref, company, fiscal_year, source."""
    base = {k: filing[k] for k in ("company", "fiscal_year", "source")}
    chunks = []

    for table in filing["tables"]:
        names, body = split_header(table["cells"])
        body = [row for row in body if any(row)]
        # Long tables are split, repeating the title and header in every part
        for i in range(0, max(len(body), 1), TABLE_ROWS):
            markdown = to_markdown(names, body[i : i + TABLE_ROWS])
            text = f"{table['context']}\n{markdown}".strip()
            chunks.append(
                {**base, "kind": "table", "page": table["page"], "ref": table["id"], "text": text}
            )

    for figure in filing["figures"]:
        if figure["text"]:
            text = f"Figure. {figure['context']}\n{figure['text']}".strip()
            chunks.append(
                {
                    **base,
                    "kind": "figure",
                    "page": figure["page"],
                    "ref": figure["id"],
                    "text": text,
                }
            )

    for page in filing["pages"]:
        words = page["text"].split(" ")
        step = TEXT_WORDS - TEXT_OVERLAP
        for i in range(0, max(len(words) - TEXT_OVERLAP, 1), step):
            text = " ".join(words[i : i + TEXT_WORDS]).strip()
            if len(text) > 80:
                chunks.append(
                    {**base, "kind": "text", "page": page["page"], "ref": "", "text": text}
                )
    return chunks


def heading(chunk):
    return f"{chunk['company']} fiscal year {chunk['fiscal_year']} annual report"


def tokenize(text):
    return re.findall(r"[a-z0-9]+(?:[.,]\d+)*", text.lower())


def years_in(question):
    """Years named in a question: '2024', 'FY24', '2023-2025', '2023 to 2025'."""
    years = {int(y) for y in re.findall(r"\b(?:FY\s?)?(20\d\d)\b", question, re.I)}
    years |= {2000 + int(y) for y in re.findall(r"\bFY\s?'?(\d\d)\b", question, re.I)}
    for a, b in re.findall(r"(20\d\d)\s*(?:-|–|to|through)\s*(?:FY\s?)?(20\d\d)", question, re.I):
        if int(a) < int(b) <= int(a) + 10:
            years |= set(range(int(a), int(b) + 1))
    return years


class Index:
    def __init__(self, chunks, vectors, filings, embedder=None):
        self.chunks, self.vectors, self.filings = chunks, vectors, filings
        self.embedder = embedder
        self.bm25 = BM25Okapi([tokenize(f"{heading(c)} {c['text']}") for c in chunks])

    @classmethod
    def build(cls, extraction_dirs, embedder=None):
        embedder = embedder or Embedder()
        filings = [load(d) for d in extraction_dirs]
        chunks = [c for f in filings for c in chunk_filing(f)]
        vectors = embedder([f"{heading(c)}\n{c['text']}" for c in chunks])
        meta = [
            {
                **{k: f[k] for k in ("company", "fiscal_year", "source")},
                "facts": [fact for t in f["tables"] for fact in t["facts"]],
            }
            for f in filings
        ]
        return cls(chunks, vectors, meta, embedder)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        data = {"embed_model": settings.embed_model, "chunks": self.chunks, "filings": self.filings}
        (folder / "index.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder, embedder=None):
        folder = Path(folder)
        data = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        embedder = embedder or Embedder(data["embed_model"])
        return cls(data["chunks"], np.load(folder / "vectors.npy"), data["filings"], embedder)

    def search(self, question, k=8, mode="hybrid", by_year=True):
        """Best chunks. With `by_year`, only filings the question asks about are searched.

        The newest of them gets half of the places: it restates the earlier years on one
        comparable basis. The other filings share the rest.
        """
        ranking = self._rank(question, mode)
        wanted = self._filings_for(question) if by_year else []
        if not wanted:
            return self._take(ranking, k)
        newest, *others = [
            [i for i in ranking if self.chunks[i]["fiscal_year"] == year] for year in wanted
        ]
        if not others:
            return self._take(newest, k)
        rest = [i for row in zip_longest(*others) for i in row if i is not None]
        return self._take([i for pair in zip(newest, rest) for i in pair], k)

    def _take(self, ids, k):
        return [self.chunks[i] for i in ids[:k]]

    def _rank(self, question, mode):
        orders = []
        if mode in ("hybrid", "dense"):
            query = self.embedder([QUERY_PREFIX + question])[0]
            orders.append(np.argsort(-(self.vectors @ query)))
        if mode in ("hybrid", "bm25"):
            orders.append(np.argsort(-self.bm25.get_scores(tokenize(question)), kind="stable"))
        # Reciprocal rank fusion
        score = np.zeros(len(self.chunks))
        for order in orders:
            score[order] += 1.0 / (60 + np.arange(len(order)))
        return np.argsort(-score, kind="stable").tolist()

    def _filings_for(self, question):
        """Fiscal years of the filings to search, newest first.

        A year without its own filing is looked up in the next later one, because a 10-K
        also reports the two years before it.
        """
        have = sorted({f["fiscal_year"] for f in self.filings if f["fiscal_year"]})
        wanted = set()
        for year in years_in(question):
            later = [y for y in have if year <= y <= year + 2]
            if later:
                wanted.add(later[0])
        return sorted(wanted, reverse=True)
